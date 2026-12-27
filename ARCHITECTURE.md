# REMUS-JAX Architecture & Engineering Contract (SSOT)

## 1. Mission & Design Principles
This project is a ground-up modern Pure-JAX refactor of `daihuiao/gym_dockauv` (`e611(copy)_jax`), modeling a 6-DOF **REMUS 100 AUV** navigating across a **2D/3D Karman Vortex Street** ocean current field for **Current-Assisted Energy-Saving Navigation (洋流助力节能控制)**.

### Core JAX Engineering Invariants
1. **100% Pure Functional & PyTree-Native**: Every mutable state lives in `@flax.struct.dataclass` (`EnvState`, `FlowField`, `RemusPhysParams`, `EnvParams`, `PPOTrainState`). Zero hidden instance mutation (`self.z_int += ...`), zero module-import-time file I/O (`karmen_current = Karmen_current()` eliminated).
2. **End-to-End XLA Compilation**: `reset`, `step`, `rollout`, `GAE`, and `PPO update` compile into a single `jax.jit` + `jax.vmap` + `jax.lax.scan` graph with zero Python callbacks or host-device syncs inside the hot loop.
3. **Numerical Safety**:
   - Gimbal-lock protection in `Tzyx(phi, theta)` (`cos(theta)` safely clamped away from 0).
   - Bilinear interpolation with `jnp.clip` boundary clamping in `FlowField` (eliminating `ind = -1` opposite-edge wrap-around bug and O(N) `jnp.sum` scan).
   - Epsilon protection in `log_precision` and `obs_0` (`delta_d` protected against `0.0`).
   - Exact `float32` / `int32` dtype consistency across `reset` and `step` branches for `lax.select`/`lax.cond`.
   - Strict PRNGKey splitting (never reuse a key).
4. **Vectorized Physics**:
   - `cross_flow_drag` vectorized over 21 strip coordinates in a single array op (replacing the 21-iteration Python loop).
   - 5-substep Euler integration (`dt = 0.02s`, `N = 5`, total `0.10s/step`) via `jax.lax.fori_loop` (with optional RK4 verification mode).
5. **Physical Fidelity + Bug Fixes vs Legacy `remus_v1.py`**:
   - **Action mapping fixed**: Policy actions in `[-1, 1]^3` map to physical actuator commands:
     - `delta_r_c ∈ [-deltaMax_r, +deltaMax_r]` (`±30° = ±0.5236 rad`, fixing legacy `[-10, +10]` rad 19x unit-mismatch bang-bang saturation bug!)
     - `delta_s_c ∈ [-deltaMax_s, +deltaMax_s]` (`±30° = ±0.5236 rad`)
     - `n_c ∈ [thruster_min, thruster_max]` (default `[0, 600]` rpm, configurable via `EnvParams`, while preserving `nMax = 1525` rpm physical actuator ceiling).
   - **Rudder/stern lift coefficients**: Configurable in `RemusPhysParams` (`CL_delta_r`, `CL_delta_s`); default maneuverable setting (`CL_delta_r = 2.5, CL_delta_s = 3.5` or validated turning radius so AUV turns smoothly within the 20m Karman arena; authentic Fossen `0.5 / 0.7` also supported for tests).
   - **Observation vector (19-dim, cleanly ordered & documented)**:
     - `[0]` `delta_d_norm`: `clip(1 - log(max(delta_d, eps) / max_dist) / log(tol / max_dist), 0, 1)` (removed legacy `0.5 *` bias!)
     - `[1]` `delta_theta / (pi/2)`
     - `[2]` `delta_psi / pi`
     - `[3..5]` body velocities `[u/u_max, v/v_max, w/w_max]`
     - `[6..9]` attitude `[phi/max_att, theta/max_att, sin(psi), cos(psi)]`
     - `[10..12]` angular rates `[p/p_max, q/q_max, r/r_max]`
     - `[13..15]` local body-frame current `[u_c/2, v_c/2, w_c/2]` (computed at current pose BOTH on `reset` and after `step`!)
     - `[16..18]` normalized NED position `[x/bx, y/by, z/bz]`
     - Optional `+3` goal coordinates `[gx/bx, gy/by, gz/bz]` when randomized goal mode is enabled (or always include relative goal/target encoding cleanly — keep fixed `obs_dim=22` with goal position `[19..21]` so a single network architecture works seamlessly across fixed-goal AND random-goal scenarios!).
   - **Reward & Termination fixed**:
     - Computes `diff`, `delta_d`, `delta_theta`, `delta_psi`, `out_of_bounds`, `collision` ONCE per step (no duplicate recomputation across `reward_step`, `is_terminal`, `discount`, `get_obs`!).
     - Includes ALL active terms: distance progress (`delta_distance`), log precision shaping, heading error (`delta_psi`), pitch error (`delta_theta`, restoring dropped `last_reward_arr_1`!), roll/pitch stability (`phi`, `theta` change using fixed index `[4]`!), angular rate penalty, normalized action smoothness penalty (on `[-1, 1]` action, not raw `[0, 400]`!), thruster energy penalty (`n_actual / n_ref` and `(n_actual / n_ref)^2`), optional cylinder collision & attitude limit termination (`|phi|, |theta| > max_att`), goal reached bonus (`+400`), out-of-bounds/collision/timeout penalties.
   - **Karman Vortex Street Flow Field (`flow.py`)**:
     - Pure-JAX D2Q9 Lattice Boltzmann Method (LBM) solver on `520 × 360` grid (`nx=520, ny=360`, cylinder at `cx=130, cy=180, r=40`, `Re=200–220`) matching legacy geometry `x ∈ [-26, 26]`, `y ∈ [-18, 18]`, cylinder at `(-13, 0), R = 4.0 m`!
     - Saves/loads cached `.npz` with a full shedding cycle (`T` frames, e.g., `64` frames covering 1+ full vortex shedding periods) so BOTH `steady_karman` (single snapshot) and `unsteady_karman` (time-varying shedding) work identically, plus optional `.pkl` loader for legacy `karmen_520_360.pkl`!
     - Velocity scaling calibrated so peak wake velocity is realistic `~0.8–1.2 m/s` (strong enough to meaningfully help or hinder REMUS 100 whose cruise speed at `300–600 rpm` is `~0.7–1.4 m/s`, making vortex surfing genuinely rewarding!).

## 2. Module Map
- `src/remus_jax/gnc.py`: Pure-JAX Fossen 2021 GNC math (`ssa`, `Rzyx`, `Tzyx`, `J_matrix`, `m2c`, `hoerner`, `cross_flow_drag`, `force_lift_drag`, `gvect`, `attitude_euler`, `attitude_rk4`).
- `src/remus_jax/flow.py`: JAX D2Q9 LBM Karman vortex street generator + `FlowField` PyTree + smooth bilinear `sample_current(flow, pos, t)` + vorticity helper for visualization.
- `src/remus_jax/dynamics.py`: `RemusPhysParams` + pure-JAX 6-DOF `step_dynamics` & `remus_solver` (`lax.fori_loop`).
- `src/remus_jax/radar.py`: Pure-JAX cylinder/capsule/sphere collision & optional 3D sonar raycast distance checks.
- `src/remus_jax/env.py`: `EnvState`, `EnvParams`, `RemusEnv` with `reset`, `step`, `step_auto_reset` (single clean auto-reset with `terminal_obs` in `info`), `get_obs`, plus scenario factory presets (`steady_karman`, `unsteady_karman`, `no_current`, `domain_rand`).
- `src/remus_jax/pid.py`: Pure-JAX PID heading+depth+thruster baseline controller for fair apples-to-apples comparison.
- `src/remus_jax/ppo.py`: PureJaxRL end-to-end compiled PPO (RunningMeanStd obs norm, orthogonal init, Tanh/Normal continuous policy, GAE, clipped value loss, vectorized evaluation, checkpointing, JSON export).
- `src/remus_jax/benchmark.py`: Multi-backend (NumPy CPU vs JAX CPU vs JAX GPU `1..4096` envs) SPS & compile-time benchmark suite.
- `scripts/generate_flow.py`: Generates and caches the D2Q9 LBM Karman vortex street `.npz` on GPU.
- `scripts/run_experiments.py`: End-to-end experiment runner (generates flow -> runs SPS benchmarks -> runs PID baselines -> trains PPO across scenarios -> evaluates 128 episodes per policy -> exports complete JSON dataset for the web dashboard).
- `web/`: Modern Vite + React + TypeScript interactive maritime telemetry & Karman flow replay workbench.
