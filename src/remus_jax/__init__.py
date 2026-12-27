"""Pure-JAX REMUS 100 simulation and control. No data or devices opened on import."""
from .dynamics import (
    RemusPhysParams, body_current_acceleration, default_remus_params,
    default_remus_params_v2, remus_solver, step_dynamics,
)
from .gnc import cross_flow_drag_3d
from .env import (
    ACTION_DIM, MAX_OBS, OBS_DIM, STEP_SECONDS, EnvParams, EnvState, RemusEnv, action_to_control,
    get_obs, log_precision, make_domain_rand_params, make_no_current_params, obs_dim,
    make_physics_v2_matched_params, make_physics_v2_fossen_params,
    make_pomdp_blind_current_params, make_sonar_docking_3d_params,
    make_steady_karman_params, make_unsteady_karman_params, reset, step, step_auto_reset,
)
from .flow import (
    FlowField, compute_vorticity, flow_to_json, generate_karman_flow_lbm,
    load_flow_npz, load_legacy_karmen_pkl, sample_current, save_flow_npz,
    sample_current_3d, sample_current_and_derivs,
)
from .pid import PIDState, init_pid, pid_action
from .ppo import (
    ActorCritic, PPOConfig, PPOTrainState, RunningMeanStd, compute_gae, evaluate_policy,
    evaluation_json, init_runner, load_checkpoint, make_evaluation_batch, save_checkpoint,
    train_chunk, train_ppo, GRUTrainState, RecurrentActorCritic, init_gru_runner,
    train_gru_chunk, evaluate_gru_policy, reset_hidden,
)
from .radar import (
    check_capsule_collision, check_cylinder_collision, check_sphere_collision,
    raycast_cylinder, SONAR_RAYS, check_multi_cylinder_collision,
    default_sonar_directions, sonar_scan,
)
from .sac import (
    Actor, TwinCritic, SACConfig, SACRunner, SACTrainState, ReplayBatch,
    ReplayBuffer, ReplayBufferState, init_sac_runner, sac_train_chunk, evaluate_sac_policy,
)

__all__ = (
    'MAX_OBS', 'SONAR_RAYS', 'body_current_acceleration', 'cross_flow_drag_3d',
    'default_remus_params_v2', 'obs_dim', 'make_physics_v2_matched_params',
    'make_physics_v2_fossen_params', 'make_pomdp_blind_current_params',
    'make_sonar_docking_3d_params', 'sample_current_3d', 'sample_current_and_derivs',
    'check_multi_cylinder_collision', 'default_sonar_directions', 'sonar_scan',
    'GRUTrainState', 'RecurrentActorCritic', 'init_gru_runner', 'train_gru_chunk',
    'evaluate_gru_policy', 'reset_hidden', 'Actor', 'TwinCritic', 'SACConfig',
    'SACRunner', 'SACTrainState', 'ReplayBatch', 'ReplayBuffer', 'ReplayBufferState',
    'init_sac_runner', 'sac_train_chunk', 'evaluate_sac_policy',
    'ACTION_DIM', 'OBS_DIM', 'STEP_SECONDS', 'ActorCritic', 'EnvParams', 'EnvState',
    'FlowField', 'PIDState', 'PPOConfig', 'PPOTrainState', 'RemusEnv', 'RemusPhysParams',
    'RunningMeanStd', 'action_to_control', 'check_capsule_collision',
    'check_cylinder_collision', 'check_sphere_collision', 'compute_gae',
    'compute_vorticity', 'default_remus_params', 'evaluate_policy', 'evaluation_json',
    'flow_to_json', 'generate_karman_flow_lbm', 'get_obs', 'init_pid', 'init_runner',
    'load_checkpoint', 'load_flow_npz', 'load_legacy_karmen_pkl', 'log_precision',
    'make_domain_rand_params', 'make_evaluation_batch', 'make_no_current_params', 'make_steady_karman_params',
    'make_unsteady_karman_params', 'pid_action', 'raycast_cylinder', 'remus_solver',
    'reset', 'sample_current', 'save_checkpoint', 'save_flow_npz', 'step',
    'step_auto_reset', 'step_dynamics', 'train_chunk', 'train_ppo',
)
