import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from remus_jax import (
    FlowField, PPOConfig, RunningMeanStd, action_to_control, compute_gae, evaluate_policy,
    evaluation_json, init_pid, init_runner, load_checkpoint, make_domain_rand_params,
    make_no_current_params, make_steady_karman_params, make_unsteady_karman_params,
    pid_action, reset, sample_current, save_checkpoint, step, step_auto_reset, train_chunk,
)
from remus_jax.gnc import Rzyx
from remus_jax.ppo import squashed_log_prob

F = jnp.float32


@pytest.fixture(scope='module')
def flow():
    grid = jnp.linspace(.1, .4, 32, dtype=F).reshape(4, 8)
    frames = jnp.stack([grid, grid+.15])
    return FlowField(frames, -.25*frames, dt_frame=.2)


def assert_finite(tree):
    for x in jax.tree.leaves(tree):
        assert np.isfinite(np.asarray(x)).all()


def signature(tree):
    return jax.tree.map(lambda x: (x.shape, x.dtype), tree)


def test_action_mapping_and_observation(flow):
    p = make_steady_karman_params()
    for val, rpm in [(-1., 0.), (0., 300.), (1., 600.)]:
        cmd = action_to_control(jnp.full(3, val), p)
        np.testing.assert_allclose(cmd, [val*np.pi/6, val*np.pi/6, rpm], atol=1e-6)
    key, ks = jax.random.split(jax.random.key(0))
    obs, s = reset(key, p, flow)
    assert obs.shape == (22,) and obs.dtype == F
    np.testing.assert_allclose(obs[0], 1.)
    np.testing.assert_allclose(obs[19:], p.goal/p.bounds)
    np.testing.assert_allclose(obs[13:16], s.nu_c[:3]/2)
    assert np.linalg.norm(s.nu_c) > 0.
    goal = p.replace(goal=p.start)
    obs, s = reset(ks, goal, flow)
    assert np.isfinite(obs).all() and obs[0] == 0.


def test_autoreset_terminal_observation_and_dtype(flow):
    p = make_unsteady_karman_params(max_steps=1)
    a = jnp.array([.1, .3, 1.], F)
    with jax.debug_key_reuse(True):
        kr, ks, ka = jax.random.split(jax.random.key(4), 3)
        obs, state = jax.jit(reset)(kr, p, flow)
        terminal, s, r, done, info = jax.jit(step)(ks, state, a, p, flow)
        obs2, s2, r2, done2, info2 = jax.jit(step_auto_reset)(ka, state, a, p, flow)
    assert done and done2 and info['truncated'] and not info['terminated']
    assert s.step_idx == 1 and s2.step_idx == 0
    assert signature(state) == signature(s) == signature(s2)
    assert state.step_idx.dtype == jnp.int32
    assert all(x.dtype in (F, jnp.int32) for x in jax.tree.leaves(state))
    np.testing.assert_allclose(obs, obs2, atol=1e-6)
    np.testing.assert_allclose(info2['terminal_obs'], terminal, atol=1e-5)
    np.testing.assert_allclose(r, sum(info['reward_terms'].values()), atol=1e-5)
    np.testing.assert_allclose(r, r2, atol=1e-5)
    current = sample_current(flow, s.eta[:3], s.step_idx, True, 1.)
    np.testing.assert_allclose(s.nu_c[:3], Rzyx(*s.eta[3:]).T @ current, atol=1e-6)
    np.testing.assert_allclose(info['current_assist'], s.state_dot[:3] @ current, atol=1e-6)
    assert info['thruster_rpm'] > 0.
    assert_finite((s, info))


@pytest.mark.parametrize('case', ['goal', 'collision', 'bounds', 'attitude'])
def test_terminal_precedence_and_switches(case, flow):
    p = make_no_current_params(max_steps=1)
    if case == 'goal':
        p = p.replace(goal=p.start)
    if case == 'collision':
        p = p.replace(start=jnp.array([-13., 0., 1.], F))
    if case == 'bounds':
        p = p.replace(bounds=jnp.ones(3, F))
    kr, ks, k2 = jax.random.split(jax.random.key(5), 3)
    _, s = reset(kr, p, flow)
    if case == 'attitude':
        s = s.replace(eta=s.eta.at[3].set(1.35))
    _, _, _, done, info = step(ks, s, jnp.zeros(3, F), p, flow)
    assert done and info['terminated'] and not info['timeout']
    assert info['reason'] == {'goal': 1, 'bounds': 2, 'collision': 3, 'attitude': 4}[case]
    if case in ('collision', 'attitude'):
        p = p.replace(terminate_collision=False, terminate_attitude=False)
        assert step(k2, s, jnp.zeros(3, F), p, flow)[4]['truncated']


def test_randomized_parallel_rollout(flow):
    p = make_domain_rand_params(max_steps=7)
    rng, kr = jax.random.split(jax.random.key(123))
    obs, s = jax.jit(jax.vmap(reset, (0, None, None)))(jax.random.split(kr, 64), p, flow)
    assert obs.shape == (64, 22)
    assert np.unique(np.asarray(s.goal), axis=0).shape[0] == 64
    assert not np.allclose(s.eta[:, :3]-p.start, s.goal-p.goal)
    assert np.linalg.norm(s.goal-p.goal, axis=-1).max() <= p.goal_radius+1e-6

    def body(carry, _):
        key, state = carry
        key, ks, ka = jax.random.split(key, 3)
        actions = jax.random.uniform(ka, (64, 3), dtype=F, minval=-1., maxval=1.)
        obs, s, reward, done, info = jax.vmap(step_auto_reset, (0, 0, 0, None, None))(
            jax.random.split(ks, 64), state, actions, p, flow)
        return (key, s), (obs, reward, done, info)

    (_, last), outputs = jax.jit(lambda k, st: jax.lax.scan(body, (k, st), None, length=16))(rng, s)
    assert_finite((last, outputs))
    assert np.all(outputs[2][6])
    assert np.all(last.step_idx == 2)


def test_pid_and_evaluation(flow):
    p = make_no_current_params(max_steps=12)
    kr, ke = jax.random.split(jax.random.key(9))
    _, s = reset(kr, p, flow)
    action, pid = jax.jit(pid_action)(s, init_pid(), p, 450.)
    assert_finite((action, pid))
    np.testing.assert_allclose(action_to_control(action, p)[2], 450.)
    metrics, trace = evaluate_policy(ke, p, flow, rpm=300., num_episodes=8, trajectory_index=5)
    assert metrics['termination']['timeout'] == 1.
    assert metrics['mean_length'] == 12 and metrics['mean_distance'] > 0.
    assert trace['steps']['eta'].shape == (12, 6)
    assert_finite((metrics, trace))
    json.dumps(evaluation_json((metrics, trace)), allow_nan=False)


def test_gae_bootstraps_only_time_limits_and_cuts_episode_trace():
    # One ordinary transition, a timeout and then an unrelated true terminal.
    rewards = jnp.array([1., 2., 30.], F)
    values = jnp.array([.1, .2, .3], F)
    term = jnp.array([False, False, True])
    trunc = jnp.array([False, True, False])
    terminal = jnp.array([99., 4., 999.], F)
    adv, target = jax.jit(compute_gae)(rewards, values, F(55.), term, trunc, terminal, .9, .8)
    a1 = 2+.9*4-.2
    np.testing.assert_allclose(adv, [1+.9*.2-.1+.9*.8*a1, a1, 29.7], atol=1e-5)
    np.testing.assert_allclose(target[1:], [5.6, 30.], atol=1e-5)


def test_running_statistics_and_saturated_density():
    x = jnp.arange(64, dtype=F).reshape(8, 8)
    rms = jax.jit(lambda r: r.update(x[:3]).update(x[3:]))(RunningMeanStd.create(8))
    np.testing.assert_allclose(rms.mean, x.mean(0), atol=.001)
    np.testing.assert_allclose(rms.var, x.var(0), atol=.02)
    z = jnp.array([100., -100., 0.], F)
    fun = lambda latent: squashed_log_prob(jnp.zeros(3, F), jnp.zeros(3, F), latent)
    assert_finite(jax.value_and_grad(fun)(z))


def test_compiled_ppo_and_checkpoint(flow, tmp_path):
    p = make_domain_rand_params(max_steps=3)
    cfg = PPOConfig(num_envs=4, num_rollout_steps=6, num_epochs=2, num_minibatches=2,
                    total_updates=2, chunk_size=2, hidden_sizes=[16, 16], activation='silu')
    kr, ke = jax.random.split(jax.random.key(17))
    runner = init_runner(kr, p, flow, cfg)
    previous = runner.train_state.params
    trained, metrics = train_chunk(runner, p, flow, cfg)
    ts = trained.train_state
    assert ts.step == 8 and trained.update_idx == 2 and ts.rms.count >= 48.
    assert metrics['loss'].shape == (2,) and np.all(metrics['completed'] == 8)
    assert np.all(np.diff(metrics['learning_rate']) < 0)
    assert_finite((ts.params, ts.opt_state, ts.rms, metrics))
    assert any(np.any(x != y) for x, y in zip(jax.tree.leaves(previous), jax.tree.leaves(ts.params)))
    assert not np.array_equal(jax.random.key_data(runner.key), jax.random.key_data(trained.key))
    path = tmp_path / 'policy.msgpack'
    save_checkpoint(path, ts)
    restored = load_checkpoint(path, runner.train_state)
    for x, y in zip(jax.tree.leaves(ts), jax.tree.leaves(restored)):
        np.testing.assert_array_equal(x, y)
    stats, trace = evaluate_policy(ke, p, flow, restored, num_episodes=4, trajectory_index=1)
    assert_finite((stats, trace))
    assert stats['termination']['timeout'] == 1.


def test_first_terminal_masks_replay_and_uses_paired_initial_conditions(flow):
    from remus_jax import make_evaluation_batch

    p = make_domain_rand_params(max_steps=8, tol=50.)
    kb, k1, k2 = jax.random.split(jax.random.key(88), 3)
    batch = make_evaluation_batch(kb, p, flow, 4)
    replays = []
    for key, rpm in [(k1, 300.), (k2, 450.)]:
        result = evaluate_policy(key, p, flow, rpm=rpm, initial_batch=batch,
                                 num_episodes=4, trajectory_index=2)
        data = evaluation_json(result)
        assert data['metrics']['mean_length'] == 1
        assert data['metrics']['success_rate'] == 1
        assert data['trajectory']['step'] == [1]
        assert data['trajectory']['done'] == [True]
        replays.append(data['initial'])
    assert replays[0] == replays[1]


def test_cpu_benchmark_json(flow):
    from remus_jax.benchmark import benchmark_json

    p = make_no_current_params(max_steps=2)
    cfg = PPOConfig(num_envs=2, num_rollout_steps=2, num_epochs=1, num_minibatches=1,
                    total_updates=2, chunk_size=1, hidden_sizes=(8,))
    result = json.loads(benchmark_json(p, flow, jax.random.key(7), sizes=(1,),
                                       steps=2, repeats=1, config=cfg, backends=('cpu',)))
    assert result['numpy_cpu_physics']['sps'] > 0
    backend = result['jax']['cpu']
    for row in (backend['physics'][0], backend['rollout'][0], backend['ppo']):
        assert row['compile_seconds'] >= 0
        assert row['sps'] > 0
