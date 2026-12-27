"""Run selected REMUS v2 modules (default all) and merge into dashboard_data.json."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / 'src'))
    from v2_results import PID_RPMS, V2_SCENARIOS, WEIGHTS, merge_dashboard, pareto_frontier
else:
    from .v2_results import PID_RPMS, V2_SCENARIOS, WEIGHTS, merge_dashboard, pareto_frontier


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, help_text in (
            ('physics-ab', 'matched open-loop controls and trained PPO comparison'),
            ('scenarios', 'four new scenes including paired GRU and MLP'),
            ('sac', 'SAC vs PPO on steady Karman and Fossen'),
            ('pareto', 'seven PPO penalties and six fixed PID speeds'),
            ('all', 'run every module')):
        parser.add_argument('--'+flag, action='store_true', help=help_text)
    parser.add_argument('--quick', action='store_true', help='small smoke test in artifacts/quick')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--base-dashboard', type=Path, help='v1 JSON to seed a new output directory')
    parser.add_argument('--flow', type=Path, help='NPZ cache or trusted legacy .pkl')
    parser.add_argument('--seed', type=int, default=42)
    for flag in ('num-envs', 'rollout-steps', 'updates', 'chunk-size', 'epochs',
                 'minibatches', 'max-steps', 'eval-episodes', 'ab-steps',
                 'sac-steps', 'sac-envs', 'sac-updates-per-step', 'sac-batch-size'):
        parser.add_argument('--'+flag, type=int)
    parser.add_argument('--sac-warmup', type=int, help='random transitions before learning')
    parser.add_argument('--gamma', type=float, default=.995)
    parser.add_argument('--ent-coef', type=float, default=.005)
    parser.add_argument('--scenario-names', nargs='+', choices=V2_SCENARIOS,
                        help='subset of v2 scenarios for --scenarios')
    parser.add_argument('--replay-index', type=int, default=0)
    a = parser.parse_args(argv)
    if a.all or not (a.physics_ab or a.scenarios or a.sac or a.pareto):
        a.physics_ab = a.scenarios = a.sac = a.pareto = True
    for name, value in vars(a).items():
        if type(value) is int and value < (0 if name in ('seed', 'sac_warmup', 'replay_index') else 1):
            parser.error(f'invalid {name}')
    a.eval_episodes = a.eval_episodes or (4 if a.quick else 128)
    if a.replay_index >= a.eval_episodes:
        parser.error('replay-index must be smaller than eval-episodes')
    return a


def open_loop(key, p1, p2, flow, length):
    """No auto-reset or early stop. Both solvers receive exactly the same commands."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from remus_jax import STEP_SECONDS, reset, step

    t = jnp.arange(length, dtype=jnp.float32)*STEP_SECONDS
    actions = jnp.stack((.23*jnp.sin(.8*t), .10*jnp.sin(1.3*t),
                         .55+.35*jnp.cos(.4*t)), axis=-1)

    @jax.jit
    def run(k, p, field, controls):
        kr, ks = jax.random.split(k)
        _, initial = reset(kr, p, field)

        def advance(s, inputs):
            key, a = inputs
            _, nxt, _, _, info = step(key, s, a, p, field)
            return nxt, (nxt.eta, nxt.nu, nxt.u_actual[2], info['reason'])

        return jax.lax.scan(advance, initial, (jax.random.split(ks, length), controls))[1]

    k1, k2 = jax.random.split(key)
    results = [jax.device_get(run(k, p, flow, actions)) for k, p in ((k1, p1), (k2, p2))]
    (x1, v1, n1, _), (x2, v2, n2, _) = results
    pos_err = np.linalg.norm(x2[:, :3]-x1[:, :3], axis=-1)
    angle = x2[:, 3:]-x1[:, 3:]
    energy = [np.cumsum(n.astype(np.float64)**2) for n in (n1, n2)]
    series = {}
    for label, (x, v, n, reasons), e in zip(('v1', 'v2'), results, energy):
        series[label] = dict(eta=x.tolist(), nu=v.tolist(), rpm=n.tolist(),
                             reason=reasons.tolist(), cumulative_rpm_sq=e.tolist())
    return dict(time_s=((np.arange(length)+1)*STEP_SECONDS).tolist(),
                actions=np.asarray(actions).tolist(), **series,
                position_error_m=pos_err.tolist(), rms_position_m=float(np.mean(pos_err**2)**.5),
                attitude_error_rad=np.arctan2(np.sin(angle), np.cos(angle)).tolist(),
                velocity_error=(v2-v1).tolist(), energy_delta=(energy[1]-energy[0]).tolist(),
                total_rpm_sq_delta=float(energy[1][-1]-energy[0][-1]))


def train(key, params, flow, cfg, algorithm, steps, *, warm_state=None):
    import jax
    from remus_jax import (init_runner, train_chunk, init_gru_runner, train_gru_chunk,
                           init_sac_runner, sac_train_chunk)

    init, advance = {'ppo': (init_runner, train_chunk), 'gru': (init_gru_runner, train_gru_chunk),
                     'sac': (init_sac_runner, sac_train_chunk)}[algorithm]
    runner = jax.block_until_ready(init(key, params, flow, cfg))
    if warm_state is not None and algorithm == 'ppo':
        import jax.numpy as jnp
        warm_params = dict(warm_state.params)
        if 'log_std' in warm_params:
            warm_params['log_std'] = jnp.full_like(warm_params['log_std'], -.8)
        runner = runner.replace(train_state=runner.train_state.replace(
            params=warm_params, rms=warm_state.rms))
    per_step = cfg.num_envs if algorithm == 'sac' else cfg.batch_size
    start = perf_counter()
    curve = []
    for i in range(0, steps, cfg.chunk_size):
        n = min(cfg.chunk_size, steps-i)
        runner, metrics = advance(runner, params, flow, cfg, n)
        host = jax.device_get(metrics)
        elapsed = perf_counter()-start
        # Keep the complete PPO curve. Aggregate each SAC chunk on policy-independent
        # counters so a long experiment does not produce millions of JSON rows.
        if algorithm == 'sac':
            row = {k: float(v.mean()) for k, v in host.items()}
            count = int(host['completed'].sum())
            for k in ('success_rate', 'episode_length', 'episode_return'):
                row[k] = float((host[k]*host['completed']).sum()/max(count, 1))
            row.update(completed=count, env_steps=int(host['env_steps'][-1]),
                       updates=int(host['updates'][-1]), wall_seconds=elapsed)
            curve.append(row)
        else:
            for j in range(n):
                row = {k: v[j].item() for k, v in host.items()}
                curve.append(dict(row, env_steps=(i+j+1)*per_step, wall_seconds=elapsed))
        if i == 0 or i+n == steps or (i//cfg.chunk_size) % 10 == 0:
            print(f'  {algorithm} {i+n}/{steps}  {elapsed:.1f} s', flush=True)
    return runner.train_state, dict(algorithm=algorithm, config=asdict(cfg), curve=curve,
                                    total_env_steps=steps*per_step, seconds_including_compile=elapsed,
                                    sps_including_compile=steps*per_step/elapsed)


def main(argv=None):
    a = arguments(argv)
    import jax
    from remus_jax import (STEP_SECONDS, PPOConfig, SACConfig, evaluate_policy,
                           evaluate_gru_policy, evaluate_sac_policy, evaluation_json,
                           make_evaluation_batch, make_steady_karman_params, save_checkpoint,
                           make_physics_v2_matched_params, make_physics_v2_fossen_params,
                           make_sonar_docking_3d_params, make_pomdp_blind_current_params)
    from remus_jax.benchmark import verify_dynamics
    if __package__:
        from .run_experiments import load_or_generate, subsample_flow_json
    else:
        from run_experiments import load_or_generate, subsample_flow_json

    quick = a.quick
    output = a.output_dir or ROOT / 'artifacts' / ('quick' if quick else 'full')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'dashboard_data.json'
    initial = None
    if path.exists():
        # Reject malformed files before starting a long run.
        json.loads(path.read_text(encoding='utf-8'))
    elif a.base_dashboard:
        initial = json.loads(a.base_dashboard.read_text(encoding='utf-8'))
    elif not quick and not a.output_dir:
        # artifacts/ is gitignored. A synced checkout may only carry the web copy.
        web_data = ROOT / 'web' / 'public' / 'data' / path.name
        if web_data.is_file():
            initial = json.loads(web_data.read_text(encoding='utf-8'))
    cfg = PPOConfig(num_envs=a.num_envs or (4 if quick else 512),
                    num_rollout_steps=a.rollout_steps or (8 if quick else 256),
                    num_epochs=a.epochs or (1 if quick else 4),
                    num_minibatches=a.minibatches or (2 if quick else 8),
                    total_updates=a.updates or (2 if quick else 250),
                    chunk_size=a.chunk_size or (2 if quick else 25),
                    gamma=a.gamma, ent_coef=a.ent_coef,
                    hidden_sizes=(16, 16) if quick else (128, 128),
                    gru_hidden_size=16 if quick else 128, sequence_length=4 if quick else 16)
    sac_cfg = SACConfig(num_envs=a.sac_envs or (4 if quick else 64),
                        capacity=1024 if quick else 262_144,
                        warmup_steps=a.sac_warmup if a.sac_warmup is not None else (8 if quick else 10240),
                        batch_size=a.sac_batch_size or (8 if quick else 256),
                        updates_per_step=a.sac_updates_per_step or (1 if quick else 16),
                        hidden_sizes=(16, 16) if quick else (256, 256),
                        chunk_size=4 if quick else 128)
    sac_steps = a.sac_steps or (16 if quick else 16_384)
    if a.sac and sac_steps*sac_cfg.num_envs < max(sac_cfg.batch_size, sac_cfg.warmup_steps):
        raise ValueError('SAC budget ends before learning. Increase steps or lower warmup/batch size.')
    flow = load_or_generate(a, output)
    options = {} if a.max_steps is None and not quick else {'max_steps': a.max_steps or 32}
    factories = (make_physics_v2_matched_params, make_physics_v2_fossen_params,
                 make_sonar_docking_3d_params, make_pomdp_blind_current_params)
    params = {name: factory(**options) for name, factory in zip(V2_SCENARIOS, factories)}
    steady = 'steady_karman'
    params[steady] = make_steady_karman_params(**options)
    rng = jax.random.key(a.seed)
    batches, trained, trained_states = {}, {}, {}

    def next_key():
        nonlocal rng
        rng, k = jax.random.split(rng)
        return k

    def evaluate(name, ts=None, algorithm='ppo', **kwargs):
        if name not in batches:
            batches[name] = make_evaluation_batch(next_key(), params[name], flow, a.eval_episodes)
        fn = {'ppo': evaluate_policy, 'gru': evaluate_gru_policy, 'sac': evaluate_sac_policy}[algorithm]
        return evaluation_json(fn(next_key(), params[name], flow, ts, num_episodes=a.eval_episodes,
                                  trajectory_index=a.replay_index, initial_batch=batches[name], **kwargs))

    def fit(name, algorithm='ppo', weight=None):
        tag = (name, algorithm, weight)
        if tag in trained:
            return trained[tag]
        p = params[name]
        run_cfg = sac_cfg if algorithm == 'sac' else cfg
        warm_state = None
        if p.hide_current:
            p = p.replace(random_flow_phase=True)
        elif not quick and p.start_radius == 0:
            # Mild training-time start/goal jitter breaks parallel-env lockstep;
            # paired evaluation always uses the exact untouched benchmark params.
            if name == 'physics_v2_fossen' and algorithm == 'ppo':
                p = p.replace(start_radius=2.5, goal_radius=1.5)
                run_cfg = PPOConfig(**{**asdict(cfg), 'ent_coef': max(cfg.ent_coef, .01),
                                       'total_updates': max(cfg.total_updates, 350)})
            elif algorithm == 'sac':
                p = p.replace(start_radius=1., goal_radius=.5)
            elif name in (steady, 'physics_v2_matched', 'sonar_docking_3d') or weight is not None:
                p = p.replace(start_radius=1.5, goal_radius=.5)
        if weight is not None:
            # Pareto continuation from anchor policy (w=0.06) preserves 100% reachability
            # while sweeping the true time-vs-energy frontier under common evaluation.
            if not quick and (name, algorithm, None) in trained_states:
                warm_state = trained_states[(name, algorithm, None)]
                run_cfg = PPOConfig(**{**asdict(cfg), 'total_updates': 150,
                                       'learning_rate': 1.5e-4, 'ent_coef': .003})
            extra_goal = 700.*max(weight-.06, 0.)
            sprint_time = .45*max(.06-weight, 0.)/.06
            p = p.replace(w_thruster_sq=weight,
                          w_thruster=.005 if weight < .06 else p.w_thruster,
                          w_goal=p.w_goal+extra_goal,
                          w_time=p.w_time+sprint_time,
                          w_out_of_bounds=-160. if weight > .15 else p.w_out_of_bounds)
        label = f'v2_{name}_{algorithm}' + ('' if weight is None else f'_w{weight:g}')
        print(f'Training {label}', flush=True)
        steps = sac_steps if algorithm == 'sac' else run_cfg.total_updates
        ts, training = train(next_key(), p, flow, run_cfg, algorithm, steps,
                             warm_state=warm_state)
        save_checkpoint(output / f'{label}.msgpack', ts)
        trained_states[tag] = ts
        # All energy policies are scored under the original, common evaluation reward.
        result = dict(training=training, eval=evaluate(name, ts, algorithm))
        trained[tag] = result
        return result

    def scene_info(p):
        return dict(current_on=bool(p.current_on), current_scale=float(p.current_scale),
                    time_varying=bool(p.time_varying_current), start_radius=float(p.start_radius),
                    goal_radius=float(p.goal_radius), max_steps=int(p.max_steps),
                    bounds=p.bounds.tolist(), current_3d=p.current_3d, hide_current=p.hide_current,
                    obs_noise_std=p.obs_noise_std, strict_docking=p.strict_docking,
                    use_sonar=p.use_sonar, dock_max_speed=float(p.dock_max_speed),
                    dock_heading=float(p.dock_heading), dock_heading_tol=float(p.dock_heading_tol))

    if not path.exists() and initial is None:
        initial = dict(seed=a.seed, devices=[str(d) for d in jax.devices()], jax_version=jax.__version__,
                       config=asdict(cfg), eval_episodes=a.eval_episodes, replay_index=a.replay_index,
                       step_seconds=STEP_SECONDS, dynamics=verify_dynamics(), ablations={},
                       flow=subsample_flow_json(flow, 2 if quick else 5, 16),
                       scenarios={steady: dict(**scene_info(params[steady]),
                                               pid={'pid_450': evaluate(steady)})})

    def save(group, **payload):
        run = dict(seed=a.seed, eval_episodes=a.eval_episodes, replay_index=a.replay_index,
                   quick=quick, jax_version=jax.__version__, devices=[str(d) for d in jax.devices()],
                   flow_shape=list(flow.u_frames.shape), dt_frame=float(flow.dt_frame))
        merge_dashboard(path, dict(payload, v2_runs={group: run}), initial=initial)
        print(f'Saved {group} to {path}', flush=True)

    if a.physics_ab:
        matched = 'physics_v2_matched'
        comparison = open_loop(next_key(), params[steady], params[matched], flow,
                               a.ab_steps or (16 if quick else 240))
        v1, v2 = fit(steady), fit(matched)
        metrics = ('mean_return', 'mean_total_rpm_sq', 'mean_length', 'success_rate')
        delta = {k: v2['eval']['metrics'][k]-v1['eval']['metrics'][k] for k in metrics}
        comparison['trained'] = dict(v1=v1, v2=v2, delta=delta)
        save('physics_ab', physics_comparison=comparison)

    if a.scenarios:
        for name in (a.scenario_names or V2_SCENARIOS):
            p = params[name]
            model = fit(name, 'gru' if p.hide_current else 'ppo')
            entry = dict(**scene_info(p), pid={f'pid_{rpm}': evaluate(name, rpm=rpm)
                                               for rpm in (300, 450, 600)},
                         random=evaluate(name, random_policy=True),
                         training=model['training'], ppo=model['eval'])
            if p.hide_current:
                entry['mlp_ppo'] = fit(name)
            save(name, scenarios={name: entry})

    if a.sac:
        for name in (steady, 'physics_v2_fossen'):
            comparison = dict(**fit(name, 'sac'), ppo=fit(name), scene=scene_info(params[name]))
            save('sac_'+name, sac_showdown={name: comparison})

    if a.pareto:
        # Train anchor policy (w=0.06) first so continuation weights warm-start cleanly.
        fit(steady)
        def point(label, result, weight=None, rpm=None):
            m = result['metrics']
            return dict(label=label, w_thruster_sq=weight, rpm=rpm, success_rate=m['success_rate'],
                        mean_time_s=m['mean_length']*STEP_SECONDS, mean_total_rpm=m['mean_total_rpm'],
                        mean_total_rpm_sq=m['mean_total_rpm_sq'], mean_return=m['mean_return'],
                        mean_current_assist=m['mean_current_assist'], trajectory=result['trajectory'])

        ppo = [point(f'PPO {w:g}', fit(steady, weight=None if w == .06 else w)['eval'], weight=w)
               for w in WEIGHTS]
        pid = [point(f'PID {n}', evaluate(steady, rpm=n), rpm=n) for n in PID_RPMS]
        save('pareto', pareto=dict(scenario=steady, ppo_points=ppo, pid_points=pid,
                                   min_success_rate=1., frontier=pareto_frontier(ppo+pid)))


if __name__ == '__main__':
    main()
