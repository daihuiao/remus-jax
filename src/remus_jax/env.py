"""Goal navigation with explicit, immutable state. Positions and goals are NED."""
from flax import struct
import jax
import jax.numpy as jnp

from .dynamics import RemusPhysParams, default_remus_params, default_remus_params_v2, remus_solver
from .flow import sample_current, sample_current_3d
from .gnc import F, Rzyx, safe_atan2, safe_norm, ssa
from .radar import SONAR_RAYS, check_cylinder_collision, check_multi_cylinder_collision, sonar_scan

OBS_DIM, ACTION_DIM = 22, 3
STEP_SECONDS = .1
HALF_PI = jnp.pi / 2
MAX_OBS = 4


def _default_obstacles():
    return jnp.array([[-13., 0., 4.]] + [[0., 0., -1.]]*(MAX_OBS-1), F)


def obs_dim(params):
    return OBS_DIM + (SONAR_RAYS if params.use_sonar else 0)


@struct.dataclass
class EnvParams:
    phys: RemusPhysParams = struct.field(default_factory=default_remus_params)
    start: jax.Array = struct.field(default_factory=lambda: jnp.array([0, -10, 0], F))
    goal: jax.Array = struct.field(default_factory=lambda: jnp.array([0, 10, 0], F))
    bounds: jax.Array = struct.field(default_factory=lambda: jnp.array([26, 18, 20], F))
    initial_yaw: float = .49 * jnp.pi
    tol: float = 1.
    max_dist: float = 20.
    max_steps: int = 999
    max_att: float = jnp.pi / 3
    u_max: float = 3.
    v_max: float = 2.
    w_max: float = 2.
    p_max: float = 1.
    q_max: float = 1.
    r_max: float = 1.
    delta_max_r: float = jnp.pi / 6
    delta_max_s: float = jnp.pi / 6
    thruster_min: float = 0.
    thruster_max: float = 600.
    n_ref: float = 600.
    current_on: bool = True
    current_scale: float = 1.
    time_varying_current: bool = False
    random_flow_phase: bool = False
    start_radius: float = 0.
    goal_radius: float = 0.
    terminate_attitude: bool = True
    terminate_collision: bool = True
    safety_radius: float = .2
    w_progress: float = 6.
    w_d: float = .04
    w_delta_psi: float = .3
    w_delta_theta: float = .2
    w_phi: float = .1
    w_theta: float = .1
    w_thetadot: float = .04
    w_action: float = .01
    w_thruster: float = .025
    w_thruster_sq: float = .06
    w_time: float = .02
    w_goal: float = 400.
    w_out_of_bounds: float = -100.
    w_attitude: float = -80.
    w_collision: float = -120.
    w_timeout: float = -30.
    obstacles_xyr: jax.Array = struct.field(default_factory=_default_obstacles)
    use_sonar: bool = struct.field(pytree_node=False, default=False)
    sonar_max_range: float = 15.
    w_sonar: float = 0.
    strict_docking: bool = struct.field(pytree_node=False, default=False)
    dock_max_speed: float = .70
    dock_heading: float = HALF_PI
    dock_heading_tol: float = .698
    w_dock_align: float = 0.
    hide_current: bool = struct.field(pytree_node=False, default=False)
    obs_noise_std: float = struct.field(pytree_node=False, default=0.)
    current_3d: bool = struct.field(pytree_node=False, default=False)


@struct.dataclass
class EnvState:
    eta: jax.Array
    nu: jax.Array
    u_actual: jax.Array
    state_dot: jax.Array
    nu_c: jax.Array
    current_ned: jax.Array
    goal: jax.Array
    step_idx: jax.Array
    flow_phase: jax.Array
    delta_d: jax.Array
    delta_theta: jax.Array
    delta_psi: jax.Array
    distance_norm: jax.Array


def make_steady_karman_params(**kwargs):
    p = EnvParams(**kwargs)
    obstacles = jnp.asarray(p.obstacles_xyr, F)
    if obstacles.shape != (MAX_OBS, 3):
        raise ValueError(f'Expected ({MAX_OBS}, 3) obstacle slots')
    return p.replace(obstacles_xyr=obstacles, start=jnp.asarray(p.start, F), goal=jnp.asarray(p.goal, F),
                     bounds=jnp.asarray(p.bounds, F))


def make_unsteady_karman_params(**kwargs):
    return make_steady_karman_params(**{'time_varying_current': True, **kwargs})


def make_no_current_params(**kwargs):
    return make_steady_karman_params(**{'current_on': False, **kwargs})


def make_domain_rand_params(**kwargs):
    return make_steady_karman_params(**{'start_radius': 3., 'goal_radius': 3.,
                                        'max_dist': 26., **kwargs})


def make_physics_v2_matched_params(**kwargs):
    return make_steady_karman_params(**{'phys': default_remus_params_v2(3., 4.), **kwargs})


def make_physics_v2_fossen_params(**kwargs):
    return make_steady_karman_params(**{
        'phys': default_remus_params_v2(), 'current_3d': True,
        'bounds': [32., 24., 20.], 'max_steps': 1200, **kwargs})


def make_sonar_docking_3d_params(**kwargs):
    obstacles = [[-13., 0., 4.], [1.8, -2.2, 1.4], [5.2, 3.2, 1.5], [0., 0., -1.]]
    return make_physics_v2_matched_params(**{
        'obstacles_xyr': obstacles, 'use_sonar': True, 'current_3d': True,
        'w_sonar': .25, 'strict_docking': True, 'tol': 1.2, 'dock_max_speed': .70,
        'dock_heading_tol': 40*jnp.pi/180, 'w_dock_align': .2, **kwargs})


def make_pomdp_blind_current_params(**kwargs):
    return make_physics_v2_matched_params(**{
        'hide_current': True, 'obs_noise_std': .015, 'time_varying_current': True,
        'random_flow_phase': True, **kwargs})


def action_to_control(action, params):
    a, p = jnp.clip(jnp.asarray(action, F), -1., 1.), params
    rpm = p.thruster_min + .5*(a[2]+1)*(p.thruster_max-p.thruster_min)
    return jnp.array([a[0]*p.delta_max_r, a[1]*p.delta_max_s, rpm], F)


def log_precision(distance, tol, max_dist):
    tol = jnp.maximum(F(tol), 1e-6)
    far = jnp.maximum(F(max_dist), tol*(1+1e-5))
    return jnp.clip(1 - jnp.log(jnp.maximum(F(distance), 1e-8)/far)
                    / jnp.log(tol/far), 0., 1.)


def _observe_state(eta, nu, act, dot, goal, idx, flow_phase, p, flow):
    diff = goal - eta[:3]
    d = safe_norm(diff)
    pitch = ssa(eta[4] + safe_atan2(diff[2], safe_norm(diff[:2])))
    yaw = ssa(safe_atan2(diff[1], diff[0]) - eta[5])
    scale = jnp.where(p.current_on, F(p.current_scale), F(0))
    effective_step = idx.astype(F) + flow_phase
    if p.phys.use_rk4 or p.phys.full_current_accel or p.current_3d:
        current = sample_current_3d(flow, eta[:3], effective_step*STEP_SECONDS,
                                    p.time_varying_current, scale, p.current_3d)
    else:
        current = sample_current(flow, eta[:3], effective_step, p.time_varying_current, scale)
    body = Rzyx(*eta[3:]).T @ current
    return EnvState(eta, nu, act, dot, jnp.concatenate((body, jnp.zeros(3, F))),
                    current, goal, idx, flow_phase, d, pitch, yaw, log_precision(d, p.tol, p.max_dist))


def _sonar(eta, p):
    if p.use_sonar:
        return sonar_scan(eta, p.obstacles_xyr, p.sonar_max_range)
    return jnp.ones(SONAR_RAYS, F)


def get_obs(state, params, *, key=None, sonar_dists=None):
    """[0:3] errors, [3:6] velocity, [6:10] attitude, [10:13] rates,
    [13:16] body current, [16:19] position, [19:22] goal.
    """
    s, p = state, params
    phi, theta, psi = s.eta[3:]
    vel = jnp.maximum(jnp.array([p.u_max, p.v_max, p.w_max], F), 1e-6)
    rates = jnp.maximum(jnp.array([p.p_max, p.q_max, p.r_max], F), 1e-6)
    att = jnp.maximum(F(p.max_att), 1e-6)
    bounds = jnp.maximum(p.bounds, 1e-6)
    obs = jnp.concatenate((
        jnp.array([s.distance_norm, s.delta_theta/HALF_PI, s.delta_psi/jnp.pi], F),
        s.nu[:3]/vel, jnp.array([phi/att, theta/att, jnp.sin(psi), jnp.cos(psi)], F),
        s.nu[3:]/rates, s.nu_c[:3]/2, s.eta[:3]/bounds, s.goal/bounds))
    if key is not None and p.obs_noise_std:
        # Velocity, attitude, angular rates and position are sensor measurements.
        noise = F(p.obs_noise_std)*jax.random.normal(key, (13,), dtype=F)
        obs = obs.at[3:13].add(noise[:10]).at[16:19].add(noise[10:])
    if p.hide_current:
        obs = obs.at[13:16].set(0.)
    if p.use_sonar:
        distances = _sonar(s.eta, p) if sonar_dists is None else sonar_dists
        obs = jnp.concatenate((obs, distances))
    return jnp.clip(obs, -1., 1.).astype(F)


def _jitter(key, center, radius):
    # Uniform disk in the navigation plane. Preserve requested NED depth.
    r, a = jax.random.uniform(key, (2,), dtype=F)
    a = a * (2*jnp.pi)
    return center + F(radius)*jnp.sqrt(r)*jnp.array([jnp.cos(a), jnp.sin(a), 0], F)


def reset(key, params, flow):
    if params.obs_noise_std:
        ks, kg, kp, kn = jax.random.split(key, 4)
    else:
        ks, kg, kp = jax.random.split(key, 3)
        kn = None
    start = _jitter(ks, params.start, params.start_radius)
    goal = _jitter(kg, params.goal, params.goal_radius)
    eta = jnp.concatenate((start, jnp.array([0, 0, params.initial_yaw], F)))
    cycle_steps = F(flow.u_frames.shape[0]) * F(flow.dt_frame) / F(STEP_SECONDS)
    phase = jnp.where(params.random_flow_phase,
                      jax.random.uniform(kp, (), F, 0., cycle_steps), F(0))
    state = _observe_state(eta, jnp.zeros(6, F), jnp.zeros(3, F), jnp.zeros(12, F),
                           goal, jnp.int32(0), phase, params, flow)
    return get_obs(state, params, key=kn), state


def _collision(position, p, flow):
    obstacles = p.obstacles_xyr
    multi = check_multi_cylinder_collision(position, obstacles, p.safety_radius)
    if not p.use_sonar:
        # v1 callers can override the upstream cylinder through FlowField.
        legacy = jnp.all(obstacles == _default_obstacles())
        single = check_cylinder_collision(position, flow.cyl_x, flow.cyl_y, flow.cyl_r,
                                          p.safety_radius)
        return jnp.where(legacy, single, multi)
    return multi


def step(key, state, action, params, flow):
    """One physical transition, no reset. True terminals take precedence over timeout."""
    p = params
    a = jnp.clip(jnp.asarray(action, F), -1., 1.)
    control = action_to_control(a, p)
    live = p.phys.use_rk4 or p.phys.full_current_accel
    eta, nu, act, dot = remus_solver(
        p.phys, control, state.eta, state.nu, state.nu_c, state.u_actual,
        flow=flow if live else None, time_sec=(F(state.step_idx)+state.flow_phase)*STEP_SECONDS,
        time_varying=p.time_varying_current, current_scale=jnp.where(p.current_on, p.current_scale, 0.),
        current_3d=p.current_3d)
    s = _observe_state(eta, nu, act, dot, state.goal, state.step_idx+jnp.int32(1),
                       state.flow_phase, p, flow)
    distances = _sonar(eta, p)
    kn = jax.random.split(key)[1] if p.obs_noise_std else None
    obs = get_obs(s, p, key=kn, sonar_dists=distances)
    collision = _collision(eta[:3], p, flow)
    speed = safe_norm(nu[:3])
    heading_error = ssa(eta[5]-p.dock_heading)
    speed_ok = speed <= p.dock_max_speed
    heading_ok = jnp.abs(heading_error) <= p.dock_heading_tol
    attitude = jnp.any(jnp.abs(eta[3:5]) > p.max_att)
    outside = jnp.any(jnp.abs(eta[:3]) > p.bounds)
    crash = collision & p.terminate_collision
    tipped = attitude & p.terminate_attitude
    goal = (s.delta_d <= p.tol) & ~(outside | crash | tipped)
    if p.strict_docking:
        goal = goal & speed_ok & heading_ok
    terminated = goal | outside | crash | tipped
    timeout = (s.step_idx >= p.max_steps) & ~terminated
    done = terminated | timeout
    # Disjoint terminal rewards and reason codes: ongoing, goal, bounds, crash, attitude, time.
    reason = jnp.select([goal, outside, crash, tipped, timeout], [1, 2, 3, 4, 5],
                        default=0).astype(jnp.int32)
    rpm = act[2]
    normalized = rpm / jnp.maximum(F(p.n_ref), 1e-6)
    omega2 = jnp.dot(dot[3:6], dot[3:6]) / jnp.maximum(F(p.p_max)**2, 1e-8)
    rewards = {
        'progress': p.w_progress*(state.delta_d-s.delta_d),
        'distance': -p.w_d*s.distance_norm,
        'heading': -p.w_delta_psi*(s.delta_psi/jnp.pi)**2,
        'pitch_error': -p.w_delta_theta*(s.delta_theta/HALF_PI)**2,
        'roll': -p.w_phi*(eta[3]/HALF_PI)**2,
        'pitch': -p.w_theta*(eta[4]/HALF_PI)**2,
        'angular_rate': -p.w_thetadot*omega2,
        'action': -p.w_action*jnp.mean(a**2),
        'thruster': -p.w_thruster*normalized,
        'thruster_sq': -p.w_thruster_sq*normalized**2,
        'time': -F(p.w_time),
        'goal': F(p.w_goal)*(reason == 1),
        'out_of_bounds': F(p.w_out_of_bounds)*(reason == 2),
        'collision': F(p.w_collision)*(reason == 3),
        'attitude': F(p.w_attitude)*(reason == 4),
        'timeout': F(p.w_timeout)*(reason == 5),
    }
    if p.use_sonar:
        nearest = distances.min()
        near = jnp.where(nearest < 1., jnp.maximum(1. - nearest*p.sonar_max_range/3.5, 0.), 0.)
        rewards['sonar'] = -p.w_sonar*near**2
    if p.strict_docking:
        # Smooth, bounded cost vanishes at the 4 m boundary. No reward for loitering.
        gate = jnp.clip(1.-s.delta_d/4., 0., 1.)
        excess = jnp.maximum(speed / jnp.maximum(p.dock_max_speed, 1e-6) - 1., 0.)
        cost = .5*(1.-jnp.cos(heading_error)) + jnp.tanh(excess)**2
        rewards['dock_align'] = -p.w_dock_align*gate**2*(3.-2.*gate)*cost
    info = dict(terminal_obs=obs, terminated=terminated, truncated=timeout,
                sonar_dists=distances, dock_speed_ok=speed_ok, dock_heading_ok=heading_ok,
                goal_reached=goal, out_of_bounds=outside, collision=collision,
                attitude_fail=attitude, timeout=timeout, reason=reason,
                delta_d=s.delta_d, thruster_rpm=rpm, thruster_sq=rpm**2,
                step_distance=safe_norm(eta[:3]-state.eta[:3]),
                current_assist=jnp.dot(dot[:3], s.current_ned), reward_terms=rewards)
    return obs, s, sum(rewards.values()), done, info


def step_auto_reset(key, state, action, params, flow):
    ks, kr = jax.random.split(key)
    obs, s, reward, done, info = step(ks, state, action, params, flow)
    obs, s = jax.lax.cond(done, lambda k: reset(k, params, flow),
                          lambda _: (obs, s), kr)
    return obs, s, reward, done, info


class RemusEnv:
    """Stateless convenience namespace. All parameters and state are explicit."""
    obs_dim = OBS_DIM
    action_dim = ACTION_DIM
    reset = staticmethod(reset)
    step = staticmethod(step)
    step_auto_reset = staticmethod(step_auto_reset)
    get_obs = staticmethod(get_obs)
