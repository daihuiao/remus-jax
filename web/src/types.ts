export interface BenchPoint {
  envs: number
  compile_seconds: number
  seconds: number
  sps: number
  transitions: number
  repeats: number
}
export interface DeviceBench {
  device: string
  physics: BenchPoint[]
  rollout: BenchPoint[]
  ppo: BenchPoint
  ppo_scaling?: BenchPoint[]
}
export interface Flow {
  x: number[]
  y: number[]
  extent: [number, number, number, number]
  frames: number
  dt_frame: number
  frame_indices?: number[]
  total_source_frames?: number
  cylinder: [number, number, number]
  u: number[][][]
  v: number[][][]
  vorticity: number[][][]
}
export interface EnergyPoint {
  label: string
  w_thruster_sq?: number | null
  rpm?: number | null
  mean_time_s: number
  mean_total_rpm?: number
  mean_total_rpm_sq: number
  mean_return?: number
  mean_current_assist?: number
  success_rate: number
}
export interface TrainingRun {
  algorithm?: string
  curve: TrainingPoint[]
  total_env_steps?: number
  seconds_including_compile: number
  sps_including_compile: number
  steady_sps?: number
}
export interface DashboardData {
  seed: number
  jax_version: string
  devices: string[]
  config: {
    num_envs: number
    num_rollout_steps: number
    num_epochs: number
    num_minibatches: number
    total_updates: number
    chunk_size: number
    hidden_sizes: number[]
    activation: string
    learning_rate: number
    ent_coef: number
    reward_scale: number
    clip_vloss: boolean
    min_lr_ratio: number
  }
  step_seconds: number
  eval_episodes: number
  replay_index: number
  dynamics: { max_abs_error: number; cases: Record<string, number> }
  benchmarks?: {
    numpy_cpu_physics: { envs:number; steps:number; sps:number; seconds:number }
    jax: Record<string, DeviceBench>
    unavailable: string[]
  }
  scenarios: Record<string, ScenarioData>
  ablations?: Record<string, EvalResult>
  physics_comparison?: {time_s: number[]; position_error_m: number[]; energy_delta: number[]; rms_position_m?: number; total_rpm_sq_delta?: number}
  pareto?: {ppo_points: EnergyPoint[]; pid_points: EnergyPoint[]; frontier: string[]}
  sac_showdown?: Record<string, { training?: TrainingRun; eval: EvalResult; ppo?: { training?: TrainingRun; eval: EvalResult }; scene?: Omit<ScenarioData,'pid'> }>
  flow: Flow
}
export interface EvalMetrics {
  success_rate: number
  mean_return: number
  mean_length: number
  mean_total_rpm: number
  mean_total_rpm_sq: number
  mean_distance: number
  mean_speed: number
  mean_current_assist: number
  unfinished: number
  termination: Record<'goal' | 'out_of_bounds' | 'collision' | 'attitude' | 'timeout', number>
}
export interface TrajectoryData {
  valid: boolean[]
  step: number[]
  eta: number[][]
  nu: number[][]
  state_dot: number[][]
  current_ned: number[][]
  nu_c: number[][]
  goal: number[][]
  action: number[][]
  control: number[][]
  u_actual: number[][]
  reward: number[]
  done: boolean[]
  reason: number[]
  delta_d: number[]
  step_distance: number[]
  current_assist: number[]
  reward_terms: Record<string, number[]>
  sonar_dists?: number[][]
  dock_speed_ok?: boolean[]
  dock_heading_ok?: boolean[]
}
export interface EvalResult {
  metrics: EvalMetrics
  sonar_enabled?: boolean
  sonar_directions?: number[][]
  sonar_max_range?: number
  obstacles?: number[][]
  tol?: number
  safety_radius?: number
  initial?: { eta: number[]; goal: number[]; [k:string]: unknown }
  trajectory?: TrajectoryData
}
export interface TrainingPoint {
  update: number
  env_steps?: number
  wall_seconds?: number
  learning_rate: number
  reward: number
  rpm: number
  completed: number
  episode_return: number
  episode_length: number
  success_rate: number
  loss: number
  policy_loss: number
  value_loss: number
  entropy: number
  approx_kl: number
  clip_fraction: number
}
export interface ScenarioData {
  current_on: boolean
  time_varying: boolean
  current_scale: number
  max_steps: number
  start_radius: number
  goal_radius: number
  mlp_ppo?: { training?: TrainingRun; eval: EvalResult }
  random?: EvalResult
  pid: Record<string, EvalResult>
  ppo_early?: EvalResult
  ppo?: EvalResult
  training?: TrainingRun
}
