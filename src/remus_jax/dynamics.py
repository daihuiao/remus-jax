"""REMUS 100 dynamics, Fossen (2021) §8.4.2. All angles in radians."""
from flax import struct
import jax
import jax.numpy as jnp

from .flow import sample_current_3d, sample_current_and_derivs
from .gnc import (F, RHO, Hmtrx, J_matrix, Rzyx, attitude_euler, cross_flow_drag, cross_flow_drag_3d,
                  force_lift_drag, gvect, hoerner, m2c_6dof, safe_atan2, safe_norm, ssa)


@struct.dataclass
class RemusPhysParams:
    MRB: jax.Array
    MA: jax.Array
    M: jax.Array
    Minv: jax.Array
    r_bg: jax.Array
    r_bb: jax.Array
    W: jax.Array
    B: jax.Array
    CD_0: jax.Array
    CD_cross: jax.Array
    w_roll: jax.Array
    w_pitch: jax.Array
    damping: jax.Array
    CL_delta_r: jax.Array
    CL_delta_s: jax.Array
    limits: jax.Array
    time_constants: jax.Array
    L: jax.Array
    diam: jax.Array
    S: jax.Array
    A_r: jax.Array
    A_s: jax.Array
    x_r: jax.Array
    x_s: jax.Array
    # Compile only the requested physical model, including inside vmap/scan.
    relative_advance: bool = struct.field(pytree_node=False, default=False)
    right_hand_pitch: bool = struct.field(pytree_node=False, default=False)
    crossflow_3d: bool = struct.field(pytree_node=False, default=False)
    use_rk4: bool = struct.field(pytree_node=False, default=False)
    full_current_accel: bool = struct.field(pytree_node=False, default=False)


def default_remus_params(cl_delta_r=3.0, cl_delta_s=4.0):
    """Build once outside the step loop. Use (.5, .7) for original fin lifts."""
    L, d = F(1.6), F(.19)
    a, b, S = L / 2, d / 2, .7 * L * d
    rg, rb = jnp.array([0, 0, .02], F), jnp.zeros(3, F)
    m = 4 / 3 * jnp.pi * RHO * a * b**2
    ix, iy = .4 * m * b**2, .2 * m * (a**2 + b**2)
    H = Hmtrx(rg)
    mrb = H.T @ jnp.diag(jnp.array([m, m, m, ix, iy, iy], F)) @ H
    e = jnp.sqrt(1 - (b/a)**2)
    log_ratio = jnp.log((1+e)/(1-e))
    alpha = 2*(1-e**2) / e**3 * (.5*log_ratio-e)
    beta = 1/e**2 - (1-e**2)/(2*e**3) * log_ratio
    k1, k2 = alpha/(2-alpha), beta/(2-beta)
    kp = e**4 * (beta-alpha) / ((2-e**2)*(2*e**2-(2-e**2)*(beta-alpha)))
    ma = jnp.diag(jnp.array([m*k1, m*k2, m*k2, .3*ix, kp*iy, kp*iy], F))
    M, W = mrb + ma, m * 9.81
    wr, wp = jnp.sqrt(W * (rg[2]-rb[2]) / jnp.diag(M)[3:5])
    damping = jnp.diag(M) * jnp.array([.05, .05, .05, .6*wr, 1.6*wp, .2], F)
    return RemusPhysParams(
        mrb, ma, M, jnp.linalg.inv(M), rg, rb, W, W, .42*jnp.pi*b**2/S, hoerner(d, d),
        wr, wp, damping, F(cl_delta_r), F(cl_delta_s),
        jnp.array([jnp.pi/6, jnp.pi/6, 1525], F), jnp.ones(3, F),
        L, d, S, F(.01), F(.01), -a, -a)


def default_remus_params_v2(cl_delta_r=.5, cl_delta_s=.7):
    return default_remus_params(cl_delta_r, cl_delta_s).replace(
        relative_advance=True, right_hand_pitch=True, crossflow_3d=True,
        use_rk4=True, full_current_accel=True)


def _propeller(n, speed):
    """Wageningen open-water thrust and torque, including reverse rotation."""
    rps, dia = n / 60, .14
    base = jnp.array([.4566, .0700], F)
    slope = (jnp.array([.1798, .0312], F) - base) / .6632
    advance = jnp.where(rps > 0, .944 * speed / dia, F(0))
    return RHO * jnp.array([dia**4, dia**5], F) * jnp.abs(rps) * (
        base * rps + slope * advance)


def body_current_acceleration(rotation, nu, current_body, jac, partial_t):
    """Differentiate R.T @ v_c along the vehicle's ground track in NED."""
    material = partial_t + jac @ (rotation @ nu[:3])
    return jnp.clip(rotation.T @ material - jnp.cross(nu[3:], current_body[:3]), -15., 15.)


def _rates(p, eta, nu, u_actual, u_control, nu_c, current_accel):
    vel = jnp.clip(jnp.asarray(nu, F), -20., 20.)
    current = jnp.clip(jnp.asarray(nu_c[:3], F), -10., 10.)
    rel = vel.at[:3].add(-current)
    if p.full_current_accel:
        if current_accel is None:  # Uniform, steady NED current.
            current_accel = -jnp.cross(vel[3:], current)
        dc = jnp.concatenate((jnp.clip(current_accel[:3], -15., 15.), jnp.zeros(3, F)))
    else:
        dc = jnp.array([vel[5]*current[1], -vel[5]*current[0], 0, 0, 0, 0], F)
    speed = safe_norm(rel[:3])
    actual = jnp.clip(jnp.asarray(u_actual, F), -p.limits, p.limits)
    cmd = jnp.clip(jnp.asarray(u_control, F), -p.limits, p.limits)
    dr, ds, n = actual
    # _propeller applies the wake factor 0.944 exactly once.
    inflow = jnp.maximum(rel[0], 0.) if p.relative_advance else safe_norm(vel[:3])
    thrust, torque = _propeller(n, inflow)
    ca = m2c_6dof(p.MA, rel)
    # Match the reference suppression of nonlinear pitch and yaw Munk moments.
    ca = ca.at[4, 0].set(0).at[4, 3].set(0).at[5, :2].set(0)
    coriolis = m2c_6dof(p.MRB, rel) + ca
    decay = jnp.exp(-3*speed)
    D = p.damping * jnp.array([decay, decay, 1, 1, 1, decay], F)
    lift = force_lift_drag(p.diam, p.S, p.CD_0, safe_atan2(rel[2], rel[0]), speed)
    if p.crossflow_3d:
        cross = cross_flow_drag_3d(p.L, p.diam, p.diam, rel,
                                   coefficients=(p.CD_cross, p.CD_cross))
    else:
        cross = cross_flow_drag(p.L, p.diam, p.diam, rel, coefficient=p.CD_cross)
    g = gvect(p.W, p.B, eta[4], eta[3], p.r_bg, p.r_bb)
    yr = -.5*RHO * (rel[0]**2+rel[1]**2) * p.A_r * p.CL_delta_r * dr
    zs = -.5*RHO * (rel[0]**2+rel[2]**2) * p.A_s * p.CL_delta_s * ds
    tau = jnp.array([.9*thrust+yr*dr+zs*ds, yr, zs, torque/10,
                     (-p.x_s if p.right_hand_pitch else p.x_s)*zs, p.x_r*yr], F)
    acc = dc + p.Minv @ (tau + lift + cross - coriolis @ rel - D*rel - g)
    return acc, (cmd-actual) / jnp.maximum(p.time_constants, 1e-6)


def step_dynamics(phys, eta, nu, u_actual, u_control, nu_c, dt, *, current_accel=None):
    """One Euler substep. Optional current_accel is the body-frame derivative."""
    acc, _ = _rates(phys, eta, nu, u_actual, u_control, nu_c, current_accel)
    vel = jnp.clip(jnp.asarray(nu, F), -20., 20.)
    actual = jnp.clip(jnp.asarray(u_actual, F), -phys.limits, phys.limits)
    cmd = jnp.clip(jnp.asarray(u_control, F), -phys.limits, phys.limits)
    # Preserve the reference multiply/divide order.
    act = actual + F(dt)*(cmd-actual) / jnp.maximum(phys.time_constants, 1e-6)
    return jnp.clip(vel + F(dt)*acc, -20., 20.), jnp.clip(act, -phys.limits, phys.limits), acc


def remus_solver(phys, u_control, eta, nu, nu_c, u_actual, n_substeps=5, dt=.02, *,
                 flow=None, time_sec=0., time_varying=False, current_scale=1., current_3d=False):
    """Advance pose, body velocity and actuators by n_substeps * dt seconds.

    v1 holds the measured body current. With v2 and no field the initial
    measurement defines a uniform inertial current for the whole interval.
    """
    dt, time_sec = F(dt), F(time_sec)
    eta = jnp.clip(jnp.asarray(eta, F), -1e6, 1e6)
    nu, u_actual = jnp.asarray(nu, F), jnp.asarray(u_actual, F)

    def measure(pose, vel, t):
        if not (phys.use_rk4 or phys.full_current_accel):
            return nu_c, None
        rotation = Rzyx(*pose[3:])
        if flow is None:
            return rotation.T @ (Rzyx(*eta[3:]) @ nu_c[:3]), None
        if phys.full_current_accel:
            current, jac, partial_t = sample_current_and_derivs(
                flow, pose[:3], t, time_varying, current_scale, current_3d)
            body = rotation.T @ current
            return body, body_current_acceleration(rotation, vel, body, jac, partial_t)
        current = sample_current_3d(flow, pose[:3], t, time_varying, current_scale, current_3d)
        return rotation.T @ current, None

    def wrap(pose):
        return jnp.concatenate((jnp.clip(pose[:3], -1e6, 1e6), ssa(pose[3:])))

    if phys.use_rk4:
        def rhs(y, t):
            pose, vel, act = y[:6], y[6:12], y[12:]
            body, dc = measure(pose, vel, t)
            acc, actuator_rate = _rates(phys, pose, vel, act, u_control, body, dc)
            return jnp.concatenate((J_matrix(pose) @ vel, acc, actuator_rate))

        def integrate(i, y):
            t = time_sec + F(i)*dt

            def stage(previous, c):
                k = rhs(y + (c*dt)*previous, t + c*dt)
                return k, k

            _, (k1, k2, k3, k4) = jax.lax.scan(
                stage, jnp.zeros_like(y), jnp.array([0, .5, .5, 1], F))
            end = y + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
            return jnp.concatenate((wrap(end[:6]), jnp.clip(end[6:12], -20., 20.),
                                    jnp.clip(end[12:], -phys.limits, phys.limits)))

        initial = jnp.concatenate((eta, jnp.clip(nu, -20., 20.),
                                   jnp.clip(u_actual, -phys.limits, phys.limits)))
        y = jax.lax.fori_loop(0, n_substeps, integrate, initial)
        # Report the true endpoint derivative, not the provisional fourth stage.
        return y[:6], y[6:12], y[12:], rhs(y, time_sec + F(n_substeps)*dt)[:12]

    def substep(i, carry):
        pose, vel, act, _ = carry
        body, dc = measure(pose, vel, time_sec + F(i)*dt)
        vel, act, acc = step_dynamics(phys, pose, vel, act, u_control, body, dt,
                                       current_accel=dc)
        return wrap(attitude_euler(pose, vel, dt)), vel, act, acc

    initial = (eta, nu, u_actual, jnp.zeros(6, F))
    pose, vel, act, acc = jax.lax.fori_loop(0, n_substeps, substep, initial)
    return pose, vel, act, jnp.concatenate((J_matrix(pose) @ vel, acc))
