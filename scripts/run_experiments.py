"""Build the REMUS benchmark, train policies and export replayable dashboard data."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'src'))

from remus_jax import (
    PPOConfig, evaluate_policy, evaluation_json, flow_to_json, generate_karman_flow_lbm,
    init_runner, load_flow_npz, load_legacy_karmen_pkl, make_domain_rand_params,
    make_evaluation_batch, make_no_current_params, make_steady_karman_params, make_unsteady_karman_params,
    save_checkpoint, save_flow_npz, train_chunk,
)
from remus_jax.benchmark import PARALLELISM, run_benchmarks, verify_dynamics

SCENARIOS = {'steady_karman': make_steady_karman_params,
             'no_current': make_no_current_params,
             'unsteady_karman': make_unsteady_karman_params,
             'domain_rand': make_domain_rand_params}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Small grid and short training')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--flow', type=Path, help='Existing NPZ cache or trusted legacy pickle')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument('--backends', nargs='+', choices=['cpu', 'gpu'], default=['cpu', 'gpu'])
    parser.add_argument('--parallelism', nargs='+', type=int)
    parser.add_argument('--cpu-parallelism', nargs='+', type=int, default=[1, 16, 64, 256])
    parser.add_argument('--ppo-parallelism', nargs='+', type=int, default=[64, 256, 1024, 2048])
    parser.add_argument('--benchmark-steps', type=int)
    parser.add_argument('--skip-benchmark', action='store_true')
    parser.add_argument('--pid-rpm', nargs='+', type=float, default=[300., 450., 600.])
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--rollout-steps', type=int)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--chunk-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--minibatches', type=int)
    parser.add_argument('--hidden', nargs='+', type=int)
    parser.add_argument('--activation', choices=['tanh', 'silu'], default='tanh')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--ent-coef', type=float, default=0.003)
    parser.add_argument('--reward-scale', type=float, default=0.02)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--eval-episodes', type=int)
    parser.add_argument('--replay-index', type=int, default=0)
    parser.add_argument('--current-scale', type=float, default=1.)
    parser.add_argument('--grid-stride', type=int)
    parser.add_argument('--flow-json-frames', type=int, default=16)
    return parser.parse_args()


def load_or_generate(a, output):
    path = a.flow or output / 'flow.npz'
    if path.exists():
        if path.suffix == '.pkl':
            return load_legacy_karmen_pkl(path)
        return load_flow_npz(path)
    if a.flow:
        raise FileNotFoundError(path)
    flow = (generate_karman_flow_lbm(nx=130, ny=90, num_frames=16)
            if a.quick else generate_karman_flow_lbm())
    if not all(np.isfinite(np.asarray(grid)).all() for grid in (flow.u_frames, flow.v_frames)):
        raise FloatingPointError('Unstable LBM solution')
    save_flow_npz(flow, path)
    return flow


def train(key, params, flow, cfg, early_frac=0.15):
    runner = jax.block_until_ready(init_runner(key, params, flow, cfg))
    curve = []
    early_ts = None
    early_update = max(cfg.chunk_size, int(cfg.total_updates * early_frac))
    start = perf_counter()
    steady_start = None
    steady_steps = 0
    for i in range(0, cfg.total_updates, cfg.chunk_size):
        n = min(cfg.chunk_size, cfg.total_updates - i)
        if i == cfg.chunk_size:
            steady_start = perf_counter()
        runner, metrics = train_chunk(runner, params, flow, cfg, n)
        host = jax.device_get(metrics)
        if i >= cfg.chunk_size:
            steady_steps += n * cfg.batch_size
        done_upd = i + n
        elapsed_now = perf_counter() - start
        for j in range(n):
            row = {k: v[j].item() for k, v in host.items()}
            row['env_steps'] = int((i + j + 1) * cfg.batch_size)
            row['wall_seconds'] = round(elapsed_now, 3)
            curve.append(row)
        if early_ts is None and done_upd >= early_update:
            early_ts = jax.tree.map(lambda x: x, runner.train_state)
        last = curve[-1]
        print(
            f"  upd {done_upd:3d}/{cfg.total_updates} | ret={last['episode_return']:7.1f} | "
            f"succ={last['success_rate']*100:5.1f}% | len={last['episode_length']:5.1f} | "
            f"rpm={last['rpm']:5.1f} | vloss={last['value_loss']:.4f}",
            flush=True,
        )
    elapsed = perf_counter() - start
    steady_sps = (steady_steps / max(perf_counter() - steady_start, 1e-6)) if steady_start else (
        cfg.total_updates * cfg.batch_size / elapsed
    )
    return runner.train_state, early_ts, dict(
        curve=curve,
        total_env_steps=int(cfg.total_updates * cfg.batch_size),
        seconds_including_compile=elapsed,
        sps_including_compile=cfg.total_updates * cfg.batch_size / elapsed,
        steady_sps=steady_sps,
    )


def subsample_flow_json(flow, stride, max_frames):
    raw = flow_to_json(flow, stride)
    n_frames = len(raw['u'])
    if n_frames > max_frames > 0:
        idxs = np.linspace(0, n_frames - 1, max_frames, endpoint=False, dtype=int)
        raw['u'] = [raw['u'][i] for i in idxs]
        raw['v'] = [raw['v'][i] for i in idxs]
        raw['vorticity'] = [raw['vorticity'][i] for i in idxs]
        raw['frame_indices'] = idxs.tolist()
        raw['total_source_frames'] = n_frames
    return raw


def main():
    a = arguments()
    quick = a.quick
    output = a.output_dir or ROOT / 'artifacts' / ('quick' if quick else 'full')
    output.mkdir(parents=True, exist_ok=True)
    cfg = PPOConfig(
        num_envs=a.num_envs or (8 if quick else 1024),
        num_rollout_steps=a.rollout_steps or (8 if quick else 128),
        num_epochs=a.epochs or (2 if quick else 4),
        num_minibatches=a.minibatches or (2 if quick else 16),
        total_updates=a.updates or (2 if quick else 300),
        chunk_size=a.chunk_size or (2 if quick else 20),
        hidden_sizes=tuple(a.hidden or ((32, 32) if quick else (128, 128))),
        activation=a.activation,
        learning_rate=a.learning_rate,
        ent_coef=a.ent_coef,
        reward_scale=a.reward_scale,
        clip_vloss=False,
        min_lr_ratio=0.05,
    )
    episodes = a.eval_episodes or (8 if quick else 128)
    params = {k: SCENARIOS[k](max_steps=a.max_steps or 999, current_scale=a.current_scale)
              for k in a.scenarios}
    flow = load_or_generate(a, output)
    data = dict(
        seed=a.seed,
        jax_version=jax.__version__,
        devices=[str(d) for d in jax.devices()],
        config=asdict(cfg),
        step_seconds=.1,
        eval_episodes=episodes,
        replay_index=a.replay_index,
        dynamics=verify_dynamics(),
        scenarios={},
        ablations={},
    )
    print('Dynamics', data['dynamics'], flush=True)
    key, kb = jax.random.split(jax.random.key(a.seed))
    if not a.skip_benchmark:
        bench_cfg = replace(cfg, total_updates=max(cfg.total_updates, 4 * cfg.chunk_size),
                            chunk_size=min(cfg.chunk_size, 5))
        data['benchmarks'] = run_benchmarks(
            make_steady_karman_params(), flow, kb, backends=a.backends,
            sizes=a.parallelism or ((1, 16, 64) if quick else PARALLELISM),
            cpu_sizes=(1, 16) if quick else tuple(a.cpu_parallelism),
            ppo_sizes=None if quick else tuple(a.ppo_parallelism),
            steps=a.benchmark_steps or (8 if quick else 128),
            repeats=1 if quick else 3, config=bench_cfg)
        print(json.dumps(data['benchmarks'], indent=2, allow_nan=False), flush=True)

    batches = {}

    def evaluate(k, name, ts=None, rpm=450., random_policy=False):
        return evaluation_json(evaluate_policy(
            k, params[name], flow, ts, rpm=rpm, initial_batch=batches[name],
            num_episodes=episodes, trajectory_index=a.replay_index,
            random_policy=random_policy))

    for name, p in params.items():
        key, ki, kr = jax.random.split(key, 3)
        batches[name] = make_evaluation_batch(ki, p, flow, episodes)
        baseline = {}
        for rpm in a.pid_rpm:
            key, kp = jax.random.split(key)
            baseline[f'pid_{rpm:g}'] = evaluate(kp, name, rpm=rpm)
        rand_eval = evaluate(kr, name, random_policy=True)
        data['scenarios'][name] = dict(
            pid=baseline,
            random=rand_eval,
            current_on=bool(p.current_on),
            time_varying=bool(p.time_varying_current),
            current_scale=float(p.current_scale),
            max_steps=int(p.max_steps),
            start_radius=float(p.start_radius),
            goal_radius=float(p.goal_radius),
        )

    trained_states = {}
    for name, p in params.items():
        train_p = p.replace(random_flow_phase=True, start_radius=max(float(p.start_radius), 0.5)) if name == 'unsteady_karman' else p
        train_cfg = replace(cfg, ent_coef=max(cfg.ent_coef, 0.008)) if name == 'unsteady_karman' else cfg
        print(f'\n=== Training {name} ({train_cfg.total_updates * train_cfg.batch_size:,} steps) ===', flush=True)
        key, kt, ke1, ke2 = jax.random.split(key, 4)
        ts, early_ts, training = train(kt, train_p, flow, train_cfg)
        trained_states[name] = ts
        save_checkpoint(output / f'{name}.msgpack', ts)
        ppo_eval = evaluate(ke2, name, ts)
        m = ppo_eval['metrics']
        print(
            f"  EVAL {name}: succ={m['success_rate']*100:.1f}% ret={m['mean_return']:.1f} "
            f"len={m['mean_length']:.1f} rpm_sum={m['mean_total_rpm']:.0f} "
            f"energy={m['mean_total_rpm_sq']:.0f} assist={m['mean_current_assist']:+.3f}",
            flush=True,
        )
        entry = dict(training=training, ppo=ppo_eval)
        if early_ts is not None:
            entry['ppo_early'] = evaluate(ke1, name, early_ts)
        data['scenarios'][name].update(entry)

    # Cross-scenario ablation: evaluate still-water PPO policy inside Karman vortex street
    if 'no_current' in trained_states:
        for target in ('steady_karman', 'unsteady_karman'):
            if target in params:
                key, ka = jax.random.split(key)
                ab_eval = evaluate(ka, target, trained_states['no_current'])
                data['ablations'][f'no_current_policy_in_{target}'] = ab_eval
                m = ab_eval['metrics']
                print(
                    f"  ABLATION no_current-> {target}: succ={m['success_rate']*100:.1f}% "
                    f"ret={m['mean_return']:.1f} len={m['mean_length']:.1f} "
                    f"rpm_sum={m['mean_total_rpm']:.0f} energy={m['mean_total_rpm_sq']:.0f}",
                    flush=True,
                )

    data['flow'] = subsample_flow_json(flow, a.grid_stride or (2 if quick else 5), a.flow_json_frames)
    path = output / 'dashboard_data.json'
    with path.open('w') as fp:
        json.dump(data, fp, allow_nan=False, separators=(',', ':'))
    print(f'Saved complete dashboard dataset to {path} ({path.stat().st_size / 1e6:.2f} MB)', flush=True)


if __name__ == '__main__':
    main()
