"""D2Q9 Kármán flow, cache I/O and differentiable NED current queries."""
from dataclasses import fields
from functools import partial
import pickle

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

F = jnp.float32
I = jnp.int32


@struct.dataclass
class FlowField:
    """Frame layout (time, y, x). Ranges are half widths, dt_frame is in seconds.

    LBM nodes cover [-range, range) with exact lattice cylinder coordinates.
    Imported endpoint-inclusive grids use lattice_nodes=False.
    """
    u_frames: jax.Array
    v_frames: jax.Array
    range_x: float = 26.
    range_y: float = 18.
    range_z: float = 20.
    cyl_x: float = -13.
    cyl_y: float = 0.
    cyl_r: float = 4.
    dt_frame: float = .1
    lattice_nodes: bool = False


def sample_current(flow, position, step_idx, time_varying=False, current_scale=1.):
    """Bilinear spatial interpolation and periodic temporal blend, 0.1 s per step."""
    count, ny, nx = flow.u_frames.shape

    def axis(value, half, n):
        last = n - 1
        span = last + F(flow.lattice_nodes)
        coord = jnp.clip(.5 * (F(value)/jnp.maximum(F(half), 1e-8)+1) * span, 0, last)
        lo = jnp.floor(coord).astype(I)
        return lo, jnp.minimum(lo+1, last), coord-lo.astype(F)

    x0, x1, a = axis(position[0], flow.range_x, nx)
    y0, y1, b = axis(position[1], flow.range_y, ny)
    phase = jnp.where(time_varying, F(step_idx)*.1/jnp.maximum(F(flow.dt_frame), 1e-8), F(0))
    t = jnp.floor(phase)
    t0, w = t.astype(I) % count, phase - t

    def interpolate(frames):
        def spatial(i):
            bottom = (1-a)*frames[i, y0, x0] + a*frames[i, y0, x1]
            top = (1-a)*frames[i, y1, x0] + a*frames[i, y1, x1]
            return (1-b)*bottom + b*top

        return (1-w)*spatial(t0) + w*spatial((t0+1) % count)

    return F(current_scale)*jnp.array([interpolate(flow.u_frames),
                                       interpolate(flow.v_frames), 0], F)


def _hermite(samples, fraction):
    """Cardinal cubic along the last axis, with centred tangents at shared knots."""
    a, b, c, d = (samples[..., i] for i in range(4))
    u = fraction
    return b + u*u*(3-2*u)*(c-b) + .5*u*(1-u)*((1-u)*(c-a) - u*(d-b))


def sample_current_3d(flow, position, time_sec, time_varying=False,
                      current_scale=1., current_3d=False):
    """C1 NED velocity in SI units. Periodic time and constant spatial extension.

    Interpolate the same grid nodes as v1. Reflected end tangents give zero
    normal derivative at the clamped boundaries. Only the horizontal field
    uses the frame clock. The internal wave has its own continuous phase.
    """
    nt, ny, nx = flow.u_frames.shape
    x, y, z = jnp.asarray(position, F)
    t = F(time_sec)
    offsets = jnp.arange(-1, 3, dtype=I)

    def axis(value, half, n):
        last = n-1
        grid = .5*(value/jnp.maximum(F(half), 1e-8)+1)*(last+F(flow.lattice_nodes))
        grid = jnp.clip(grid, 0, last)
        base = jnp.floor(grid).astype(I)
        indices = base + offsets
        indices = jnp.clip(jnp.minimum(jnp.abs(indices), 2*last-indices), 0, last)
        return indices, grid-base.astype(F)

    ix, fx = axis(x, flow.range_x, nx)
    iy, fy = axis(y, flow.range_y, ny)
    phase = t / jnp.maximum(F(flow.dt_frame), 1e-8)
    base = jnp.floor(phase)
    it = (base.astype(I) + offsets) % nt

    def spatial(i):
        def sample(frames):
            tile = frames[i, iy[:, None], ix[None, :]]
            return _hermite(_hermite(tile, fx), fy)
        return jnp.stack((sample(flow.u_frames), sample(flow.v_frames)))

    uv = jax.lax.cond(time_varying,
                      lambda: _hermite(jax.vmap(spatial)(it).T, phase-base),
                      lambda: spatial(0))
    # C1 continuation of |z| inside a 0.1 mm band, exact outside and at z=0.
    depth = jnp.abs(z)
    s = jnp.minimum(depth / 1e-4, 1.)
    smooth_depth = depth*s*(2-s)
    uv = uv*jnp.where(current_3d, jnp.exp(-.025*smooth_depth), 1.)
    wave = .06*jnp.sin(.18*x-.12*t)*jnp.cos(.15*y)
    return F(current_scale)*jnp.array([uv[0], uv[1], jnp.where(current_3d, wave, 0.)], F)


def sample_current_and_derivs(flow, position, time_sec, time_varying=False,
                              current_scale=1., current_3d=False):
    """Return v_c^n, J[i,j] = d v_i / d p_j, and partial_t v_c^n."""
    def query(pos, t):
        v = sample_current_3d(flow, pos, t, time_varying, current_scale, current_3d)
        return v, v

    (jac, partial_t), current = jax.jacfwd(query, argnums=(0, 1), has_aux=True)(
        jnp.asarray(position, F), F(time_sec))
    return current, jac, partial_t


def compute_vorticity(u, v, dx, dy):
    """Vertical curl dv/dx - du/dy, on (..., y, x) grids."""
    return (jnp.gradient(v, axis=-1) / jnp.maximum(F(dx), 1e-8)
            - jnp.gradient(u, axis=-2) / jnp.maximum(F(dy), 1e-8)).astype(F)


# Rest, E, N, W, S, NE, NW, SW, SE. The y index increases along positive NED y.
_C = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
      (1, 1), (-1, 1), (-1, -1), (1, -1))
_OPP = (0, 3, 4, 1, 2, 7, 8, 5, 6)


def _equilibrium(rho, u, v):
    c = jnp.asarray(_C, F)
    weights = jnp.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], F)
    cu = c[:, 0, None, None]*u + c[:, 1, None, None]*v
    return weights[:, None, None]*rho*(1 + 3*cu + 4.5*cu**2 - 1.5*(u**2 + v**2))


def _macro(f):
    rho = f.sum(axis=0)
    inv = 1 / jnp.maximum(rho, 1e-8)
    u = (f[1]-f[3] + f[5]-f[7] + f[8]-f[6])*inv
    v = (f[2]-f[4] + f[5]-f[7] + f[6]-f[8])*inv
    return rho, u, v


def _inlet(f, ux):
    # Zou-He velocity boundary at x=0 with zero transverse momentum.
    a, _, n, w, s, _, nw, sw, _ = f[:, :, 0]
    ru = ux * (a+n+s + 2*(w+nw+sw)) / (1-ux)
    f = f.at[1, :, 0].set(w + (2/3)*ru)
    f = f.at[5, :, 0].set(sw + .5*(s-n) + ru/6)
    return f.at[8, :, 0].set(nw + .5*(n-s) + ru/6)


@partial(jax.jit, static_argnames=('nx', 'ny', 'num_frames', 'warmup_steps',
                                   'sample_interval', 're', 'u_inlet'))
def generate_karman_flow_lbm(nx=520, ny=360, num_frames=64, warmup_steps=None,
                             sample_interval=None, re=200., u_inlet=.04,
                             current_speed=.55):
    """Two-relaxation-time LBM with periodic y walls and link bounce-back.

    Default warmup spans eight nominal shedding periods (St ≈ .2). Estimate
    the period from successive positive crossings of a cross-wake probe,
    then sample two cycles. Override counts for reproducible short runs.
    Geometry and scan lengths are static. current_speed is in m/s.
    """
    if min(nx, ny) < 18 or num_frames < 1 or re <= 0 or not 0 < u_inlet < .15:
        raise ValueError("Invalid lattice size, Reynolds number or inlet speed")
    r = ny / 9
    period = round(2*r / (.2*u_inlet))
    warmup = 8*period if warmup_steps is None else warmup_steps
    if warmup < 1 or (sample_interval is not None and sample_interval < 1):
        raise ValueError("Warmup and sampling interval must be positive")
    nu = u_inlet * 2*r / re
    # TRT's even relaxation controls viscosity, odd relaxation stabilizes walls.
    even = F(1 / (.5+3*nu))
    odd = F(1 / (.5+(3/16)/(3*nu)))
    y, x = jnp.indices((ny, nx), dtype=F)
    radius2 = ((x-nx/4)**2 + (y-ny/2)**2)/r**2
    solid = radius2 <= 1
    ux = F(u_inlet)
    u = jnp.where(solid, F(0), ux)
    v = jnp.where(solid, F(0), .05*ux*jnp.exp(-.5*radius2))
    initial = _equilibrium(F(1), u, v)
    opposite = jnp.asarray(_OPP, I)
    upstream_solid = jnp.stack([jnp.roll(solid, (dy, dx), (0, 1)) for dx, dy in _C])
    inlet = ux * (1 + .001*jnp.sin(2*jnp.pi*y[:, 0]/ny))

    def advance(f):
        rho, u, v = _macro(f)
        d = f - _equilibrium(rho, u, v)
        post = f - .5*(even+odd)*d - .5*(even-odd)*d[opposite]
        streamed = jnp.stack([jnp.roll(post[i], (dy, dx), (0, 1))
                              for i, (dx, dy) in enumerate(_C)])
        # Reflect distributions at the fluid side of each solid link.
        f = jnp.where(upstream_solid, post[opposite], streamed)
        f = jnp.where(solid, initial, f)
        f = f.at[:, :, -1].set(f[:, :, -2])
        return _inlet(f, inlet)

    probe_x = min(nx-2, round(nx/4 + 4*r))

    def develop(f, _):
        f = advance(f)
        probe = f[:, ny//2, probe_x]
        return f, probe[2]-probe[4]+probe[5]-probe[7]+probe[6]-probe[8]

    developed, probe = jax.lax.scan(develop, initial, None, length=warmup)
    if sample_interval is None:
        crossing = (probe[1:] > 0) & (probe[:-1] <= 0)
        ids = jnp.arange(1, warmup, dtype=I)
        last = jnp.max(jnp.where(crossing, ids, 0), initial=0)
        prev = jnp.max(jnp.where(crossing & (ids < last), ids, 0), initial=0)
        observed = last - prev
        valid = (prev > 0) & (observed > period*.55) & (observed < 1.5*period)
        measured = jnp.where(valid, observed, I(period))
        stride = jnp.maximum(1, jnp.rint(2*F(measured)/num_frames).astype(I))
    else:
        stride = I(sample_interval)

    def capture(f, _):
        f = jax.lax.fori_loop(0, stride, lambda _, a: advance(a), f)
        _, u, v = _macro(f)
        scale = F(current_speed) / ux
        return f, (jnp.where(solid, 0., u*scale), jnp.where(solid, 0., v*scale))

    _, (u, v) = jax.lax.scan(capture, developed, None, length=num_frames)
    frame_time = F(stride)*ux*(52/nx) / jnp.maximum(F(current_speed), 1e-8)
    return FlowField(u, v, dt_frame=frame_time, lattice_nodes=True)


def save_flow_npz(flow, path):
    """Host boundary. Store all metadata, without object arrays."""
    np.savez_compressed(path, **{f.name: np.asarray(getattr(flow, f.name))
                                 for f in fields(FlowField)})


def load_flow_npz(path):
    with np.load(path, allow_pickle=False) as data:
        kw = {f.name: jnp.asarray(data[f.name], jnp.bool_ if f.name == "lattice_nodes" else F)
              for f in fields(FlowField) if f.name in data}
    flow = FlowField(**kw)
    if (flow.u_frames.shape != flow.v_frames.shape or flow.u_frames.ndim != 3
            or min(flow.u_frames.shape) < 1):
        raise ValueError("Expected matching nonempty (time, ny, nx) grids")
    return flow


def load_legacy_karmen_pkl(path, scale=10., dt_frame=.1):
    """Trusted files only. Original Us[t, component, x, y] is in lattice units."""
    with open(path, 'rb') as fp:
        data = np.asarray(pickle.load(fp), np.float32)
    if data.ndim == 3:
        data = data[None]
    if data.ndim != 4 or data.shape[1] != 2:
        raise ValueError("Expected (T, 2, nx, ny) or (2, nx, ny)")
    u, v = jnp.asarray(data.transpose(1, 0, 3, 2), F) * F(scale)
    return FlowField(u, v, dt_frame=F(dt_frame))


def flow_to_json(flow, stride=5):
    """Host export. Differentiate on the original grid before spatial decimation."""
    if stride < 1:
        raise ValueError('stride must be positive')
    t, ny, nx = flow.u_frames.shape
    offset = 0 if bool(flow.lattice_nodes) else 1
    rx, ry = float(flow.range_x), float(flow.range_y)
    dx, dy = 2*rx/(nx-offset), 2*ry/(ny-offset)
    curl = compute_vorticity(flow.u_frames, flow.v_frames, dx, dy)

    def grid(field):
        return np.asarray(field[:, ::stride, ::stride], dtype=float).round(5).tolist()

    return dict(x=(np.arange(0, nx, stride)*dx-rx).tolist(),
                y=(np.arange(0, ny, stride)*dy-ry).tolist(),
                extent=[-rx, rx, -ry, ry], frames=t, dt_frame=float(flow.dt_frame),
                cylinder=[float(flow.cyl_x), float(flow.cyl_y), float(flow.cyl_r)],
                u=grid(flow.u_frames), v=grid(flow.v_frames), vorticity=grid(curl))
