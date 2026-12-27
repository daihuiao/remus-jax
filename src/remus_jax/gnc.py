"""Fossen (2021) kinematics and hydrodynamic loads. NED, body x forward, SI."""
import jax.numpy as jnp

F = jnp.float32
RHO = 1026.0


def safe_norm(x):
    """Euclidean norm with zero value and finite derivative at rest."""
    s = jnp.dot(x, x)
    return jnp.where(s > 0, jnp.sqrt(jnp.maximum(s, 1e-20)), F(0))


def safe_atan2(y, x):
    small = x*x + y*y < 1e-20
    return jnp.arctan2(jnp.where(small, F(0), y), jnp.where(small, F(1), x))


def ssa(angle):
    """Wrap angles into [-pi, pi), preserving small angles exactly."""
    x = jnp.asarray(angle, F)
    return jnp.where((x >= -jnp.pi) & (x < jnp.pi), x,
                     (x + jnp.pi) % (2 * jnp.pi) - jnp.pi)


def Rzyx(phi, theta, psi):
    """Body to NED rotation."""
    c, s = jnp.cos(phi), jnp.sin(phi)
    a, b = jnp.cos(theta), jnp.sin(theta)
    u, v = jnp.cos(psi), jnp.sin(psi)
    return jnp.array([[u*a, u*b*s-v*c, u*b*c+v*s],
                      [v*a, v*b*s+u*c, v*b*c-u*s],
                      [-b, a*s, a*c]], F)


def Tzyx(phi, theta):
    """Body rates to Euler rates with a signed cosine floor near gimbal lock."""
    c, s = jnp.cos(phi), jnp.sin(phi)
    a, b = jnp.cos(theta), jnp.sin(theta)
    den = jnp.copysign(jnp.maximum(jnp.abs(a), 1e-4), a)
    return jnp.array([[1, s*b/den, c*b/den], [0, c, -s], [0, s/den, c/den]], F)


def J_matrix(eta):
    z = jnp.zeros((3, 3), F)
    return jnp.block([[Rzyx(*eta[3:6]), z], [z, Tzyx(*eta[3:5])]])


def Smtrx(a):
    x, y, z = a
    return jnp.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], F)


def Hmtrx(r):
    return jnp.eye(6, dtype=F).at[:3, 3:].set(-Smtrx(r))


def m2c_6dof(M, nu):
    p = (0.5 * (M + M.T)) @ nu
    S = -Smtrx(p[:3])
    return jnp.block([[jnp.zeros_like(S), S], [S, -Smtrx(p[3:])]])


def hoerner(B, T):
    """Digitized Hoerner cross-flow coefficient versus beam / twice draft."""
    x = jnp.array([.0109, .1766, .3530, .4519, .4728, .4929, .4933, .5585,
                   .6464, .8336, .9880, 1.3081, 1.6392, 1.8600, 2.3129,
                   2.6000, 3.0088, 3.4508, 3.7379, 4.0031], F)
    y = jnp.array([1.9661, 1.9657, 1.8976, 1.7872, 1.5837, 1.2786, 1.2108,
                   1.0836, .9986, .8796, .8284, .7599, .6914, .6571, .6307,
                   .5962, .5868, .5859, .5599, .5593], F)
    return jnp.interp(F(B) / jnp.maximum(2 * F(T), 1e-8), x, y)


def cross_flow_drag(L, B, T, nu_r, *, coefficient=None):
    """21 stations, including both endpoints as in the reference strip rule."""
    x = jnp.linspace(-L / 2, L / 2, 21, dtype=F)
    v = nu_r[1] + x * nu_r[5]
    cd = hoerner(B, T) if coefficient is None else coefficient
    scale = -0.5 * RHO * T * cd * (L / 20)
    f = jnp.abs(v) * v
    return jnp.array([0, scale*f.sum(), 0, 0, 0, scale*(x*f).sum()], F)


def cross_flow_drag_3d(L, B, T, nu_r, *, coefficients=None):
    """Integrate 20 equal strips. Each strip does work dY*v_s + dZ*w_s <= 0."""
    dx = L / 20
    x = jnp.linspace(-L/2 + dx/2, L/2 - dx/2, 20, dtype=F)
    cd_h, cd_v = (hoerner(B, T), hoerner(T, B)) if coefficients is None else coefficients
    v_s = nu_r[1] + x*nu_r[5]
    w_s = nu_r[2] - x*nu_r[4]
    dy = -.5*RHO*T*cd_h*jnp.abs(v_s)*v_s*dx
    dz = -.5*RHO*B*cd_v*jnp.abs(w_s)*w_s*dx
    return jnp.array([0, dy.sum(), dz.sum(), 0, (-x*dz).sum(), (x*dy).sum()], F)


def force_lift_drag(b, S, CD_0, alpha, U_r):
    ar = jnp.maximum(b**2 / jnp.maximum(S, 1e-8), 1e-8)
    cl = jnp.pi * ar * alpha / (1 + jnp.sqrt(1 + (ar / 2)**2))
    cd = CD_0 + cl**2 / (jnp.pi * .7 * ar)
    k = .5 * RHO * S * U_r**2
    c, s = jnp.cos(alpha), jnp.sin(alpha)
    return jnp.array([k*(s*cl-c*cd), 0, -k*(s*cd+c*cl), 0, 0, 0], F)


def gvect(W, B, theta, phi, r_bg, r_bb):
    """Restoring force and moment about the center of origin."""
    a = jnp.cos(theta)
    up = jnp.array([jnp.sin(theta), -a*jnp.sin(phi), -a*jnp.cos(phi)], F)
    return jnp.concatenate(((W-B)*up, jnp.cross(W*r_bg-B*r_bb, up))).astype(F)


def attitude_euler(eta, nu, dt):
    return (eta + dt * (J_matrix(eta) @ nu)).astype(F)


def attitude_rk4(eta, nu, dt):
    """Verification integrator for kinematics with frozen body velocity."""
    def rate(x):
        return J_matrix(x) @ nu

    k1 = rate(eta)
    k2 = rate(eta + .5*dt*k1)
    k3 = rate(eta + .5*dt*k2)
    k4 = rate(eta + dt*k3)
    return (eta + dt/6 * (k1 + 2*k2 + 2*k3 + k4)).astype(F)
