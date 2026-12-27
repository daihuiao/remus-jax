import jax
import jax.numpy as jnp
import numpy as np
import pytest

from remus_jax import default_remus_params, remus_solver, step_dynamics
from remus_jax.benchmark import verify_dynamics
from remus_jax.gnc import (Hmtrx, J_matrix, Rzyx, Smtrx, Tzyx, attitude_euler,
                           attitude_rk4, cross_flow_drag, gvect, hoerner, m2c_6dof, ssa)
from remus_jax.radar import (check_capsule_collision, check_cylinder_collision,
                             check_sphere_collision, raycast_cylinder)

F = jnp.float32


def test_rotations_transforms_and_coriolis():
    angles = jnp.array([[0, 0, 0], [.7, -.2, 1.3], [-2., .8, -.9]], F)
    rotations = jax.jit(jax.vmap(lambda a: Rzyx(*a)))(angles)
    for R in rotations:
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=3e-7)
        np.testing.assert_allclose(jnp.linalg.det(R), 1., atol=3e-7)
    a, b = angles[1:]
    np.testing.assert_allclose(Smtrx(a) @ b, jnp.cross(a, b), atol=1e-6)
    np.testing.assert_allclose(Hmtrx(a) @ Hmtrx(-a), np.eye(6), atol=1e-7)
    p = default_remus_params()
    assert np.linalg.eigvalsh(p.M).min() > 0.
    np.testing.assert_allclose(p.Minv @ p.M, np.eye(6), atol=2e-6)
    v = jnp.concatenate((a, b))
    c = m2c_6dof(p.M, v)
    np.testing.assert_allclose(c+c.T, np.zeros((6, 6)), atol=1e-6)
    assert float(gvect(p.W, p.B, .1, .2, p.r_bg, p.r_bb)[4]) > 0
    np.testing.assert_allclose(ssa(jnp.array([0, jnp.pi, -jnp.pi])), [0, -np.pi, -np.pi],
                               atol=5e-7)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_gimbal_lock_and_integration(sign):
    theta = F(sign*jnp.pi/2)
    eta = jnp.array([0, 0, 0, .4, theta, .3], F)
    vel = jnp.ones(6, F)
    for arr in [Tzyx(.4, theta), J_matrix(eta), attitude_euler(eta, vel, .02),
                attitude_rk4(eta, vel, .02), jax.jacrev(Tzyx, argnums=1)(.4, theta)]:
        assert np.isfinite(arr).all()
    out = remus_solver(default_remus_params(), jnp.zeros(3, F), eta, vel,
                       jnp.zeros(6, F), jnp.zeros(3, F))
    assert all(np.isfinite(a).all() for a in out)
    assert np.max(np.abs(out[0][3:])) <= np.pi + 1e-6


@pytest.mark.parametrize('v,r', [(.12, -.2), (-.35, .41), (0., .3), (.5, 0.)])
def test_vectorized_strips(v, r):
    vel = jnp.array([1, v, 0, 0, 0, r], F)
    ref = np.zeros(6)
    cd = np.interp(.5, [.4933, .5585], [1.2108, 1.0836])
    np.testing.assert_allclose(hoerner(.19, .19), cd, atol=1e-6)
    for i in range(21):
        x = -.8 + .08*i
        force = -513*.19*cd*abs(v+x*r)*(v+x*r)*.08
        ref[1] += force
        ref[5] += x*force
    actual = jax.jit(cross_flow_drag)(1.6, .19, .19, vel)
    assert np.max(np.abs(np.asarray(actual)-ref)) < 1e-5


def test_numpy_oracle_forward_reverse_and_zero():
    assert verify_dynamics()['max_abs_error'] < 1e-4


def test_batched_solver_actuators_and_gradients():
    p = default_remus_params()
    origin, off = jnp.zeros(6, F), jnp.zeros(3, F)
    commands = jnp.array([[.3, -.3, 600], [0., 0., 0.], [-.5, .5, -500]], F)

    def solve(cmd):
        return remus_solver(p, cmd, origin, origin, origin, off)

    batch = jax.jit(jax.vmap(solve))(commands)
    for i, cmd in enumerate(commands):
        for expected, actual in zip(solve(cmd), batch):
            np.testing.assert_allclose(actual[i], expected, atol=2e-5)
            assert actual.dtype == F
    np.testing.assert_allclose(batch[2], commands*(1-.98**5), atol=1e-5, rtol=2e-6)
    assert batch[3].shape == (3, 12)
    assert np.isfinite(jax.jacrev(lambda c: solve(c)[1])(off)).all()
    for n in [-300., 300.]:
        act = off.at[2].set(n)
        _, _, acc = step_dynamics(p, origin, origin, act, act, origin, .02)
        assert float(acc[0])*n > 0


def test_sonar_and_obstacles():
    origin = jnp.array([-20., 0., 1.], F)
    rays = jnp.array([[2, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, 0], [1, 0, 1]], F)
    d = jax.jit(raycast_cylinder)(origin, rays)
    np.testing.assert_allclose(d, [3, 100, 100, 100, 3*np.sqrt(2)], atol=1e-5)
    assert check_cylinder_collision(origin, -13., 0., 4., 3.)
    assert not check_cylinder_collision(origin, -13., 0., 4., 2.9)
    center = jnp.array([-13., 0., 0.], F)
    assert np.all(raycast_cylinder(center, rays) == 0)
    assert check_sphere_collision(origin, origin, .1)
    assert check_capsule_collision(origin, origin, origin, .1)
    assert check_capsule_collision(center, center-1, center+1, .1)


def test_closed_loop_scan_tracing_and_finite_state():
    p = default_remus_params()
    cmd = jnp.array([.1, -.05, 450.], F)
    current = jnp.array([.15, .08, 0, 0, 0, 0], F)

    def body(carry, _):
        x, v, a = carry
        x, v, a, dot = remus_solver(p, cmd, x, v, current, a)
        return (x, v, a), dot

    start = (jnp.zeros(6, F), jnp.zeros(6, F), jnp.zeros(3, F))
    with jax.checking_leaks():
        end, history = jax.jit(lambda s: jax.lax.scan(body, s, None, length=256))(start)
    assert history.shape == (256, 12)
    assert np.isfinite(history).all()
    assert all(np.isfinite(x).all() for x in end)
