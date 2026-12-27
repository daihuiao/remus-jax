"""Independent numerical checks and small compiled training runs for v2."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from remus_jax import (
    FlowField, PPOConfig, ReplayBatch, ReplayBuffer, SACConfig, SONAR_RAYS,
    body_current_acceleration, check_multi_cylinder_collision, cross_flow_drag_3d,
    default_remus_params, default_remus_params_v2, default_sonar_directions,
    evaluate_gru_policy, evaluate_policy, evaluate_sac_policy, evaluation_json,
    get_obs, init_gru_runner, init_pid, init_runner, init_sac_runner,
    make_no_current_params, make_physics_v2_fossen_params, make_physics_v2_matched_params,
    make_pomdp_blind_current_params, make_sonar_docking_3d_params, make_steady_karman_params,
    obs_dim, pid_action, remus_solver, reset, sac_train_chunk, sample_current_3d,
    sample_current_and_derivs, sonar_scan, step, step_auto_reset, step_dynamics,
    train_chunk, train_gru_chunk,
)
from remus_jax.gnc import RHO, Rzyx, hoerner
from remus_jax.ppo import _gru_sequence, _rollout, _sequence_batch
from remus_jax.sac import sac_target

F = jnp.float32


@pytest.fixture(scope='module')
def flow():
    t, y, x = jnp.indices((5, 9, 13), dtype=F)
    u = .17 + .013*x - .007*y + .03*jnp.sin(t)
    v = -.09 + .019*y + .006*x + .018*jnp.cos(t)
    return FlowField(u, v, range_x=6., range_y=12., dt_frame=.4)


def finite(tree):
    for x in jax.tree.leaves(tree):
        assert np.isfinite(np.asarray(x)).all()


def changed(before, after):
    return any(not np.array_equal(x, y)
               for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after)))


@pytest.mark.parametrize('axis', [1, 2, 4, 5])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_midpoint_strip_length_moment_and_power(axis, sign):
    L, B, T = 1.6, .23, .17
    nu = np.zeros(6)
    nu[axis] = sign*.61
    force = np.asarray(jax.jit(cross_flow_drag_3d)(L, B, T, jnp.asarray(nu, F)))
    assert force @ nu < 0
    x = (np.arange(20)+.5)*L/20 - L/2
    v, w = nu[1]+x*nu[5], nu[2]-x*nu[4]
    kh, kv = .5*RHO*T*float(hoerner(B, T)), .5*RHO*B*float(hoerner(T, B))
    dy, dz = -kh*abs(v)*v*L/20, -kv*abs(w)*w*L/20
    np.testing.assert_allclose(force, [0, dy.sum(), dz.sum(), 0, -x@dz, x@dy],
                               atol=1e-5, rtol=2e-6)
    if axis in (1, 2):
        effective_length = abs(force[axis])/((kh if axis == 1 else kv)*nu[axis]**2)
        np.testing.assert_allclose(effective_length/L, 1., atol=3e-7)


@pytest.mark.parametrize('xyz,time', [([.37, -1.25, 2.3], .53), ([0., 0., 0.], 2.),
                                      ([7., 15., -1.], .8)])
def test_flow_derivatives_jacfwd_vs_centered_differences(flow, xyz, time):
    p, t = jnp.array(xyz, F), F(time)
    sample = jax.jit(lambda x, t: sample_current_3d(flow, x, t, True, .8, True))
    v, jac, partial = jax.jit(sample_current_and_derivs)(flow, p, t, True, .8, True)
    eps = .001
    fd = np.stack([(sample(p+d, t)-sample(p-d, t))/(2*eps)
                   for d in jnp.eye(3, dtype=F)*eps], axis=1)
    td = (sample(p, t+eps)-sample(p, t-eps))/(2*eps)
    finite((jac, partial))
    np.testing.assert_allclose(v, sample(p, t), atol=1e-6)
    np.testing.assert_allclose(jac, fd, atol=7e-5)
    np.testing.assert_allclose(partial, td, atol=3e-4)
    assert jac.shape == (3, 3) and partial.shape == (3,)
    if p[0] > flow.range_x:
        np.testing.assert_array_equal(jac[:2, :2], 0.)


def test_flow_3d_wave_scaling_and_periodic_frames(flow):
    p = jnp.array([1.3, 2.1, -3.], F)
    uv = sample_current_3d(flow, p, .22, True)
    np.testing.assert_allclose(uv, sample_current_3d(flow, p, 2.22, True), atol=1e-6)
    mod = sample_current_3d(flow, p, .22, True, .7, True)
    np.testing.assert_allclose(mod[:2], .7*uv[:2]*np.exp(-.075), atol=1e-6)
    np.testing.assert_allclose(mod[2], .7*.06*np.sin(.18*1.3-.12*.22)*np.cos(.15*2.1),
                               atol=1e-7)
    for v in sample_current_and_derivs(flow, p, .22, True, 0., True):
        np.testing.assert_array_equal(v, 0.)
    np.testing.assert_array_equal(sample_current_and_derivs(flow, p, .22)[2], 0.)


def test_material_acceleration_rotation_transport_and_clamp():
    R = Rzyx(.1, -.2, .31)
    nu = jnp.array([.8, -.32, .05, .2, -.13, .4], F)
    vc = jnp.array([.11, -.37, .13], F)
    jac = jnp.arange(9, dtype=F).reshape(3, 3)/9
    partial = jnp.array([.3, .1, -.6], F)
    expected = R.T @ (partial + jac @ (R @ nu[:3])) - np.cross(nu[3:], vc)
    np.testing.assert_allclose(body_current_acceleration(R, nu, vc, jac, partial), expected,
                               atol=2e-7)
    yaw = nu.at[3:5].set(0)
    dc = body_current_acceleration(R, yaw, vc, jac*0, partial*0)
    np.testing.assert_allclose(dc, [yaw[5]*vc[1], -yaw[5]*vc[0], 0.], atol=1e-7)
    saturated = body_current_acceleration(jnp.eye(3), nu*0, vc, jac*0, 1000*partial)
    np.testing.assert_array_equal(saturated, [15., 15., -15.])


def test_v2_presets_and_legacy_switches():
    p1, p2 = default_remus_params(), default_remus_params_v2()
    for attr in ('relative_advance', 'right_hand_pitch', 'crossflow_3d', 'use_rk4',
                 'full_current_accel'):
        assert not getattr(p1, attr) and getattr(p2, attr)
    matched = make_physics_v2_matched_params()
    np.testing.assert_array_equal(matched.bounds, make_steady_karman_params().bounds)
    np.testing.assert_allclose([matched.phys.CL_delta_r, matched.phys.CL_delta_s], [3., 4.])
    p = make_physics_v2_fossen_params()
    np.testing.assert_allclose([p.phys.CL_delta_r, p.phys.CL_delta_s], [.5, .7])
    np.testing.assert_array_equal(p.bounds, [32, 24, 20])
    assert p.current_3d and p.max_steps == 1200 and obs_dim(p) == 22


def test_relative_advance_and_stern_moment():
    p = default_remus_params_v2()
    eta = jnp.zeros(6, F)
    act = jnp.array([0., .1, 450.], F)
    nu = jnp.array([1., .2, .04, 0., 0., 0.], F)
    current = jnp.array([.25, -.15, .02], F)

    def load(phys, actuator=act, vc=current):
        return phys.M @ step_dynamics(phys, eta, nu, actuator, actuator, vc, .02)[2]

    baseline = load(p, act.at[1].set(0))
    zs = -.5*RHO*(.75**2+.02**2)*p.A_s*p.CL_delta_s*.1
    np.testing.assert_allclose((load(p)-baseline)[4], -p.x_s*zs, atol=2e-6)
    np.testing.assert_allclose((load(p.replace(right_hand_pitch=False))-baseline)[4],
                               p.x_s*zs, atol=2e-6)
    for surge in (.25, 1.3):
        vc = current.at[0].set(surge)
        delta = load(p, vc=vc)-load(p.replace(relative_advance=False), vc=vc)
        va_diff = .944*(max(1.-surge, 0.)-np.linalg.norm(nu[:3]))
        expected = .9*RHO*.14**3*(450/60)*(.1798-.4566)/.6632*va_diff
        np.testing.assert_allclose(delta[0], expected, atol=1e-5)


def test_rk4_order_and_coupled_state(flow):
    p = default_remus_params_v2()
    eta = jnp.array([.12, .24, .4, .05, -.08, .29], F)
    nu = jnp.array([.72, -.12, .06, .14, -.1, .08], F)
    act, cmd = jnp.array([.04, .03, 180.], F), jnp.array([.1, -.1, 550.], F)

    @jax.jit
    def solve(phys, n):
        return remus_solver(phys, cmd, eta, nu, jnp.zeros(6), act, n, .2/n, flow=flow,
                            time_sec=.08, time_varying=True, current_3d=True)

    ref = solve(p, 128)
    def error(phys, n):
        solution = solve(phys, n)
        finite(solution)
        return np.linalg.norm(np.concatenate(solution[:2])-np.concatenate(ref[:2]))

    eu = p.replace(use_rk4=False)
    coarse, fine = error(p, 2), error(p, 4)
    e1, e2 = error(eu, 2), error(eu, 4)
    assert fine < e2*.02 and coarse > 6*fine
    assert 1.4 < e1/e2 < 3.
    exact = np.asarray(cmd)+(np.asarray(act)-np.asarray(cmd))*np.exp(-.2)
    solution = solve(p, 10)
    np.testing.assert_allclose(solution[2], exact, atol=4e-5)
    # Independent float64 force balance, analytical spatial plane, centred
    # material derivative (1e-5 s), 10 classical RK4 steps of 0.02 s.
    oracle = [.2641995349, .2573179921, .4216818896, .0390725409, -.0956758399,
              .3037602142, .7232261554, -.1324960555, .0420417850, -.1793026708,
              -.0533742392, .0646080134]
    np.testing.assert_allclose(np.concatenate(solution[:2]), oracle, atol=4e-6)
    # The default physical step must also sample the absolute stage time.
    def run(t):
        return remus_solver(p, cmd, eta, nu, jnp.zeros(6), act, flow=flow,
                            time_sec=t, time_varying=True, current_3d=True)
    assert not np.allclose(run(.08)[1], run(.52)[1])


@pytest.mark.parametrize('v2', [False, True])
def test_pid_depth_and_heading_closed_loop(flow, v2):
    phys = default_remus_params_v2(3., 4.) if v2 else default_remus_params()
    p = make_no_current_params(phys=phys, initial_yaw=1.35, goal=[0., 10., -.8])
    kr, ke = jax.random.split(jax.random.key(47))
    _, s = reset(kr, p, flow)
    a, _ = pid_action(s, init_pid(), p)
    assert a[0] > 0 and (a[1] < 0 if v2 else a[1] > 0)
    _, trace = evaluate_policy(ke, p, flow, rpm=550., num_episodes=1, horizon=160)
    eta = np.asarray(trace['steps']['eta'])
    finite(eta)
    assert abs(eta[-1, 2]+.8) < .5
    assert abs(eta[-1, 5]-np.pi/2) < .18


def test_sonar_nearest_hit_rotation_elevation_and_inactive_slots():
    rays = default_sonar_directions()
    assert rays.shape == (SONAR_RAYS, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1., atol=2e-7)
    np.testing.assert_allclose(np.degrees(np.arctan2(rays[:12, 1], rays[:12, 0])),
                               np.linspace(-75, 75, 12), atol=1e-5)
    np.testing.assert_allclose(rays[12:, 2], np.sin(np.deg2rad([-15, -15, 15, 15])), atol=1e-6)
    eta = jnp.array([1., .5, 2., .3, -.2, 1.3], F)
    scan = jax.jit(sonar_scan)
    for i in (0, 7, 12, 15):
        direction = np.asarray(Rzyx(*eta[3:]) @ rays[i])[:2]
        u = direction/np.linalg.norm(direction)
        xy = np.asarray(eta[:2])
        obstacles = jnp.array([[*(xy+9*u), 2.], [*(xy+5*u), 1.], [*xy, -3.], [*xy, 0.]], F)
        distances = scan(eta, obstacles)
        assert distances.shape == (16,) and np.all((distances >= 0) & (distances <= 1))
        np.testing.assert_allclose(distances[i], 4/(15*np.linalg.norm(direction)), atol=2e-6)
        assert not check_multi_cylinder_collision(eta[:3], obstacles, .2)
        points = jnp.stack((eta[:3], eta[:3].at[:2].set(obstacles[1, :2])))
        np.testing.assert_array_equal(check_multi_cylinder_collision(points, obstacles, .1),
                                      [False, True])
        np.testing.assert_array_equal(scan(eta, obstacles.at[:, 2].set(-1.)), 1.)
        np.testing.assert_array_equal(scan(eta.at[:2].set(obstacles[1, :2]), obstacles), 0.)


@pytest.mark.parametrize('speed,offset,ok', [(.1, .1, True), (.1, 2*np.pi-.1, True),
                                               (1.1, .1, False), (.1, .8, False)])
def test_docking_requires_speed_and_wrapped_heading(flow, speed, offset, ok):
    p = make_sonar_docking_3d_params(current_on=False, start=[0., 9.5, 0.],
                                     initial_yaw=np.pi/2+offset, max_steps=1)
    kr, ks = jax.random.split(jax.random.key(20))
    obs, s = reset(kr, p, flow)
    assert obs.shape == (obs_dim(p),) == (38,)
    s = s.replace(nu=s.nu.at[0].set(speed))
    obs, _, reward, done, info = jax.jit(step)(ks, s, jnp.array([0., 0., -1.]), p, flow)
    assert done and bool(info['goal_reached']) == ok and bool(info['truncated']) != ok
    assert bool(info['dock_speed_ok']) == (speed < .7)
    assert bool(info['dock_heading_ok']) == (offset != .8)
    np.testing.assert_array_equal(info['sonar_dists'], obs[22:])
    np.testing.assert_allclose(reward, sum(info['reward_terms'].values()), atol=1e-4)
    if not ok:
        assert info['reward_terms']['dock_align'] < 0


def test_sonar_clearance_collision_and_replay(flow):
    p = make_sonar_docking_3d_params(current_on=False, start=[1.8, -4., 0.], max_steps=2)
    kr, ks, ke = jax.random.split(jax.random.key(30), 3)
    _, s = reset(kr, p, flow)
    _, _, _, done, info = jax.jit(step)(ks, s, jnp.zeros(3), p, flow)
    assert not done and info['reward_terms']['sonar'] < 0
    crash = p.replace(start=jnp.array([1.8, -2.2, 10.], F))
    data = evaluation_json(evaluate_policy(ke, crash, flow, num_episodes=2))
    assert data['trajectory']['reason'] == [3]
    assert len(data['obstacles']) == 3 and np.shape(data['trajectory']['sonar_dists']) == (1, 16)
    assert len(data['sonar_directions']) == 16
    json.dumps(data, allow_nan=False)


def test_pomdp_mask_and_independent_reset_step_autoreset_keys(flow):
    p = make_pomdp_blind_current_params(max_steps=1, random_flow_phase=True)
    with jax.debug_key_reuse(True):
        k1, k2, k3, k4 = jax.random.split(jax.random.key(7), 4)
        obs, s = jax.jit(reset)(k1, p, flow)
        a = jnp.zeros(3, F)
        first, _, _, _, _ = jax.jit(step)(k2, s, a, p, flow)
        second, _, _, _, _ = jax.jit(step)(k3, s, a, p, flow)
        new_obs, new_s, _, done, info = jax.jit(step_auto_reset)(k4, s, a, p, flow)
    assert done and new_s.step_idx == 0 and new_s.flow_phase != s.flow_phase
    assert np.linalg.norm(s.nu_c) > 0. and not np.array_equal(first[3:13], second[3:13])
    assert not np.array_equal(obs[3:13], get_obs(s, p)[3:13])
    for x in [obs, first, second, new_obs, info['terminal_obs']]:
        np.testing.assert_array_equal(x[13:16], 0.)
        np.testing.assert_array_equal(x[19:22], get_obs(s, p)[19:22])
        assert np.max(abs(x)) <= 1.


def _small_config():
    return PPOConfig(num_envs=2, num_rollout_steps=8, num_minibatches=2, num_epochs=1,
                     chunk_size=1, total_updates=2, hidden_sizes=(8,), gru_hidden_size=8,
                     sequence_length=4)


def test_sonar_ppo_adapts_to_38_channels(flow):
    p, cfg = make_sonar_docking_3d_params(max_steps=2), _small_config()
    ki, ke = jax.random.split(jax.random.key(81))
    runner = init_runner(ki, p, flow, cfg)
    assert runner.obs.shape == (2, 38) and runner.train_state.rms.mean.shape == (38,)
    runner, metrics = train_chunk(runner, p, flow, cfg)
    finite((metrics, runner.train_state))
    result = evaluate_policy(ke, p, flow, runner.train_state, num_episodes=2)
    assert np.shape(evaluation_json(result)['trajectory']['sonar_dists']) == (2, 16)


def test_gru_rollout_timeout_and_sequence_sgd_boundaries(flow):
    p = make_pomdp_blind_current_params(random_flow_phase=True, max_steps=2)
    cfg = _small_config()
    ki, kr, ke = jax.random.split(jax.random.key(11), 3)
    initial = init_gru_runner(ki, p, flow, cfg)
    ts = initial.train_state
    runner, tr, _, _ = jax.jit(_rollout, static_argnums=3)(initial.replace(key=kr), p, flow, cfg)
    np.testing.assert_array_equal(tr.h[::2], 0.)
    np.testing.assert_array_equal(runner.h, 0.)
    assert np.linalg.norm(tr.h[1]) > 0 and np.all(tr.truncated[1::2])
    batch, mask, h0 = _sequence_batch((ts.rms.normalize(tr.obs),), tr, cfg)
    _, outputs = _gru_sequence(ts.apply_fn, ts.params, batch.swapaxes(0, 1),
                               h0, mask.swapaxes(0, 1))
    expected = ts.apply_fn({'params': ts.params}, batch[:, 2], jnp.zeros_like(h0))
    for actual, target in zip(outputs, expected[:3]):
        np.testing.assert_allclose(actual[2], target, atol=2e-6)
    trained, metrics = train_gru_chunk(initial, p, flow, cfg)
    assert trained.train_state.step == 2 and metrics['completed'][0] == 8
    assert changed(ts.params['memory'], trained.train_state.params['memory'])
    finite((metrics, trained.train_state, trained.h))
    np.testing.assert_array_equal(trained.h, 0.)
    data = evaluation_json(evaluate_gru_policy(ke, p, flow, trained, num_episodes=2))
    assert data['trajectory']['step'] == [1, 2]


def test_ring_wrap_oversize_and_soft_bootstrap():
    def make(start, stop):
        x = jnp.arange(start, stop, dtype=F)
        return ReplayBatch(x[:, None], jnp.repeat(x[:, None], 3, axis=1), x, x[:, None]+1,
                           x == 1, x == 2)

    add = jax.jit(ReplayBuffer.add)
    b = add(ReplayBuffer.create(5, 1), make(0, 3))
    b = add(b, make(3, 7))
    assert b.size == 5 and b.ptr == 2
    np.testing.assert_array_equal(b.data.reward, [5, 6, 2, 3, 4])
    b = add(b, make(7, 14))
    assert b.size == 5 and b.ptr == 4
    np.testing.assert_array_equal(b.data.reward, [10, 11, 12, 13, 9])
    sample = b.sample(jax.random.key(1), 32)
    np.testing.assert_array_equal(sample.next_obs[:, 0], sample.reward+1)
    cfg = SACConfig(gamma=.9, reward_scale=.5)
    target = sac_target(make(0, 3), jnp.full(3, 4.), jnp.full(3, -2.), .25, cfg)
    np.testing.assert_allclose(target, [.9*4.5, .5, 1+.9*4.5], atol=1e-6)


def test_sac_warmup_updates_polyak_and_terminal_obs(flow):
    p = make_sonar_docking_3d_params(max_steps=1)
    cfg = SACConfig(num_envs=2, batch_size=4, capacity=5, warmup_steps=4,
                    updates_per_step=1, chunk_size=1, hidden_sizes=(8, 8))
    ki, ke = jax.random.split(jax.random.key(25))
    initial = init_sac_runner(ki, p, flow, cfg)
    warm, _ = sac_train_chunk(initial, p, flow, cfg)
    assert warm.train_state.actor.step == 0 and warm.buffer.size == 2
    b = warm.buffer.data
    assert np.all(b.truncated[:2]) and not np.any(b.terminated[:2])
    assert not np.allclose(b.next_obs[:2], warm.obs)
    trained, stats = sac_train_chunk(warm, p, flow, cfg)
    ts, old = trained.train_state, warm.train_state
    finite((ts, stats, trained.buffer))
    assert ts.actor.step == ts.critic.step == ts.temperature.step == 1
    assert changed(ts.actor.params, old.actor.params) and changed(ts.critic.params, old.critic.params)
    assert ts.alpha != old.alpha and ts.alpha > 0
    expected = jax.tree.map(lambda a, b: a+cfg.tau*(b-a), old.target_params, ts.critic.params)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(ts.target_params)):
        np.testing.assert_allclose(a, b, atol=2e-7)
    data = evaluation_json(evaluate_sac_policy(ke, p, flow, ts, num_episodes=2))
    assert data['metrics']['termination']['timeout'] == 1
    assert data['trajectory']['step'] == [1] and len(data['trajectory']['sonar_dists'][0]) == 16
    json.dumps(data, allow_nan=False)


def test_gru_nonzero_chunk_initial_state_and_true_terminal(flow):
    cfg = _small_config()
    # Boundaries do not coincide with the length-4 chunk boundaries.
    p = make_no_current_params(max_steps=5)
    runner = init_gru_runner(jax.random.key(71), p, flow, cfg)
    _, tr, _, _ = jax.jit(_rollout, static_argnums=3)(runner, p, flow, cfg)
    _, done, h0 = _sequence_batch((tr.obs,), tr, cfg)
    np.testing.assert_array_equal(h0[1::2], tr.h[4])
    assert np.linalg.norm(h0[1::2]) > 0 and np.all(done[1::2, 0])
    np.testing.assert_array_equal(tr.h[5], 0.)
    finished = make_no_current_params(tol=40., max_steps=5)
    runner = init_gru_runner(jax.random.key(72), finished, flow, cfg)
    final, tr, _, _ = jax.jit(_rollout, static_argnums=3)(runner, finished, flow, cfg)
    assert np.all(tr.terminated) and not np.any(tr.truncated)
    np.testing.assert_array_equal(tr.h, 0.)
    np.testing.assert_array_equal(final.h, 0.)


def test_sac_base_dimension_true_terminal_and_warmup(flow):
    p = make_no_current_params(tol=40., max_steps=1)
    cfg = SACConfig(num_envs=2, capacity=8, batch_size=2, warmup_steps=16, updates_per_step=1,
                    chunk_size=1, hidden_sizes=(8,))
    initial = init_sac_runner(jax.random.key(91), p, flow, cfg)
    runner, stats = sac_train_chunk(initial, p, flow, cfg)
    batch = runner.buffer.data
    assert batch.obs.shape == (8, 22) and runner.train_state.actor.step == 0
    assert np.all(batch.terminated[:2]) and not np.any(batch.truncated[:2])
    assert stats['success_rate'][0] == 1.
    assert not np.allclose(batch.next_obs[:2], runner.obs)
    assert np.max(np.abs(batch.action[:2])) <= 1.


def test_full_material_derivative_used_at_solver_endpoint(flow):
    p = make_physics_v2_fossen_params(time_varying_current=True, random_flow_phase=True)
    kr, ks = jax.random.split(jax.random.key(234))
    _, start = reset(kr, p, flow)
    _, end, _, _, _ = jax.jit(step)(ks, start, jnp.array([.12, .2, .8]), p, flow)
    rotation = Rzyx(*end.eta[3:])
    t = (end.step_idx+end.flow_phase)*.1
    vc, jac, partial = sample_current_and_derivs(flow, end.eta[:3], t, True, 1., True)
    body = rotation.T @ vc
    dc = rotation.T @ (partial + jac @ (rotation @ end.nu[:3])) - jnp.cross(end.nu[3:], body)
    np.testing.assert_allclose(end.nu_c[:3], body, atol=2e-6)
    _, _, still = step_dynamics(p.phys, end.eta, end.nu, end.u_actual, end.u_actual,
                                body, .02, current_accel=jnp.zeros(3, F))
    np.testing.assert_allclose(end.state_dot[6:9]-still[:3], dc, atol=3e-6)
