"""Synchronized, warmed benchmarks. A step always means five physical substeps."""
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from threadpoolctl import threadpool_limits

from ._numpy_reference import numpy_remus_solver, reference_params
from .dynamics import default_remus_params, remus_solver
from .env import reset, step_auto_reset
from .ppo import PPOConfig, init_runner, train_chunk

PARALLELISM = (1, 16, 64, 256, 512, 1024, 2048, 4096)


def _case(rpm=420.):
    return tuple(np.asarray(x, np.float32) for x in (
        [.12, -.06, rpm], [1., -2., .3, .1, -.15, .25],
        [.85, -.12, .05, .03, -.04, .09], [.22, -.07, .01, 0, 0, 0],
        [.05, -.03, rpm*.75]))


def verify_dynamics(tolerance=1e-4):
    solver = jax.jit(remus_solver)
    errors = {}
    for label, coeffs in [('maneuverable', (3., 4.)), ('fossen', (.5, .7))]:
        p, ref = default_remus_params(*coeffs), reference_params(*coeffs)
        for rpm in (420., 0., -300.):
            args = _case(rpm)
            expected = numpy_remus_solver(ref, *args)
            actual = jax.device_get(solver(p, *args))
            error = max(float(np.max(np.abs(a-b))) for a, b in zip(actual, expected))
            if not all(np.all(np.isfinite(a)) for a in actual) or not error < tolerance:
                raise AssertionError(f'{label} {rpm} rpm: error {error}, limit {tolerance}')
            errors[f'{label}_{rpm:g}'] = error
    return dict(max_abs_error=max(errors.values()), cases=errors)


def _numpy_sps(steps):
    p = reference_params()
    command, pose, vel, current, act = _case()
    with threadpool_limits(limits=1):
        numpy_remus_solver(p, command, pose, vel, current, act)
        start = perf_counter()
        for _ in range(steps):
            pose, vel, act, _ = numpy_remus_solver(p, command, pose, vel, current, act)
        elapsed = perf_counter()-start
    return dict(envs=1, steps=steps, sps=steps/elapsed, seconds=elapsed)


def _time(fn, fixed, carry, transitions, repeats):
    """Measure lowering + XLA compilation separately from warm and timed execution."""
    jax.block_until_ready((fixed, carry))
    start = perf_counter()
    executable = jax.jit(fn).lower(*fixed, *carry).compile()
    compile_s = perf_counter()-start
    # Carry only evolving state. Never copy the flow cache into timed outputs.
    def advance(values):
        return jax.block_until_ready(executable(*fixed, *values))

    carry = advance(carry)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        carry = advance(carry)
        times.append(perf_counter()-start)
    seconds = float(np.median(times))
    return dict(compile_seconds=compile_s, seconds=seconds, sps=transitions/seconds,
                transitions=transitions, repeats=repeats)


def _bench_device(device, params, flow, key, sizes, steps, repeats, cfg, ppo_sizes=None):
    p, field, key = jax.device_put((params, flow, key), device)
    results = dict(device=device.device_kind, physics=[], rollout=[], ppo_scaling=[])
    for n in sizes:
        key, ks, kr = jax.random.split(key, 3)
        command, pose, vel, current, act = (jnp.broadcast_to(jnp.asarray(x), (n, len(x)))
                                           for x in _case())

        def physics(phys, cmd, cur, pose, vel, act):
            def body(carry, _):
                x, v, a = carry
                x, v, a, _ = jax.vmap(remus_solver, (None, 0, 0, 0, 0, 0))(
                    phys, cmd, x, v, cur, a)
                return (x, v, a), None
            (x, v, a), _ = jax.lax.scan(body, (pose, vel, act), None, length=steps)
            return x, v, a

        def rollout(p, field, rng, states, score):
            def body(carry, _):
                rng, state, score = carry
                rng, env_key, act_key = jax.random.split(rng, 3)
                actions = jax.random.uniform(act_key, (n, 3), jnp.float32, -1., 1.)
                obs, s, reward, _, _ = jax.vmap(step_auto_reset, (0, 0, 0, None, None))(
                    jax.random.split(env_key, n), state, actions, p, field)
                return (rng, s, score+reward+obs.sum(axis=-1)), None
            (rng, s, score), _ = jax.lax.scan(body, (rng, states, score), None, length=steps)
            return rng, s, score

        results['physics'].append(dict(envs=n, **_time(
            physics, (p.phys, command, current), (pose, vel, act), n*steps, repeats)))
        _, states = jax.jit(jax.vmap(reset, (0, None, None)))(jax.random.split(ks, n), p, field)
        carry = (kr, states, jnp.zeros(n, jnp.float32))
        results['rollout'].append(dict(envs=n, **_time(rollout, (p, field), carry, n*steps, repeats)))

    def _bench_ppo(run_cfg, rng):
        def training(p, field, runner, score):
            runner, metrics = train_chunk(runner, p, field, run_cfg)
            return runner, score+metrics['loss'].sum()

        runner = init_runner(rng, p, field, run_cfg)
        return dict(envs=run_cfg.num_envs, **_time(
            training, (p, field), (runner, jnp.float32(0)),
            run_cfg.chunk_size*run_cfg.batch_size, repeats))

    key, kp = jax.random.split(key)
    results['ppo'] = _bench_ppo(cfg, kp)
    if ppo_sizes:
        for pn in ppo_sizes:
            key, kp = jax.random.split(key)
            mb = min(cfg.num_minibatches, pn)
            while (pn * cfg.num_rollout_steps) % mb != 0 and mb > 1:
                mb -= 1
            sub_cfg = PPOConfig(
                num_envs=pn, num_rollout_steps=cfg.num_rollout_steps,
                num_epochs=cfg.num_epochs, num_minibatches=mb,
                total_updates=max(cfg.total_updates, 4*cfg.chunk_size),
                chunk_size=min(cfg.chunk_size, 5),
                hidden_sizes=cfg.hidden_sizes, activation=cfg.activation,
                learning_rate=cfg.learning_rate, ent_coef=cfg.ent_coef,
                reward_scale=cfg.reward_scale, clip_vloss=cfg.clip_vloss,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            results['ppo_scaling'].append(_bench_ppo(sub_cfg, kp))
    return results


def run_benchmarks(params, flow, key, *, sizes=PARALLELISM, cpu_sizes=None, ppo_sizes=None,
                   steps=128, repeats=3, config=PPOConfig(), backends=('cpu', 'gpu')):
    if steps < 1 or repeats < 1 or not sizes or min(sizes) < 1:
        raise ValueError('Benchmark counts must be positive')
    results = dict(numpy_cpu_physics=_numpy_sps(max(steps, 1000)), jax={}, unavailable=[])
    for backend in backends:
        try:
            device = jax.devices(backend)[0]
        except (RuntimeError, IndexError):
            results['unavailable'].append(backend)
            continue
        key, subkey = jax.random.split(key)
        b_sizes = tuple(cpu_sizes) if (backend == 'cpu' and cpu_sizes) else tuple(sizes)
        b_ppo_sizes = tuple(ppo_sizes) if (backend == 'gpu' and ppo_sizes) else None
        with jax.default_device(device):
            results['jax'][backend] = _bench_device(device, params, flow, subkey,
                                                    b_sizes, steps, repeats, config, b_ppo_sizes)
    return results


def benchmark_json(*args, **kwargs):
    return json.dumps(run_benchmarks(*args, **kwargs), indent=2, allow_nan=False)
