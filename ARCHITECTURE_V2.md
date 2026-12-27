# REMUS-JAX v2 Upgrade Contract (High-Fidelity Physics, 3D Sonar Docking, POMDP, Pure-JAX SAC & Pareto Frontier)

This document extends `ARCHITECTURE.md` with the exact mathematical and engineering contracts for v2. All v1 APIs and existing 28 tests MUST remain 100% backwards-compatible and green.

## 1. High-Fidelity 6-DOF Physics (`gnc.py`, `flow.py`, `dynamics.py`)
Keep `physics_mode: str` or boolean flags in `RemusPhysParams` / `EnvParams` so BOTH **v1 Legacy Parity** (exact match to original Fossen `remus100.py`) and **v2 High-Fidelity Physics** can run side-by-side for A/B comparison without code duplication:

### 1.1 Exact 3D Midpoint Cross-Flow Drag (`gnc.py: cross_flow_drag_3d`)
- Replace 21-endpoint (`1.05 L`) sum with exact **20-midpoint stations**:
  `dx = L / 20`, `x = jnp.linspace(-L/2 + dx/2, L/2 - dx/2, 20)`.
- Horizontal strip velocity: `v_s = nu_r[1] + x * nu_r[5]`
  - `dY = -0.5 * rho * T * Cd_h * |v_s| * v_s * dx`
  - `Y_h = sum(dY)`, `N_h = sum(x * dY)` (since `(r x F)_z = +x * dY`)
- Vertical strip velocity (heave/pitch, NED $+z$ down, $+q$ nose-up): `w_s = nu_r[2] - x * nu_r[4]`
  - `dZ = -0.5 * rho * B * Cd_v * |w_s| * w_s * dx`
  - `Z_h = sum(dZ)`, `M_h = sum(-x * dZ)` (since `(r x F)_y = -x * dZ`; strictly dissipative for both $w_r$ and $q$!)
- Returns `[0, Y_h, Z_h, 0, M_h, N_h]`.

### 1.2 Exact Right-Handed NED Stern-Plane Pitch Moment (`dynamics.py`)
- In `RemusPhysParams`, add:
  - `relative_advance: bool = False` (v2 = `True`)
  - `right_hand_pitch: bool = False` (v2 = `True`)
  - `crossflow_3d: bool = False` (v2 = `True`)
  - `use_rk4: bool = False` (v2 = `True`)
  - `full_current_accel: bool = False` (v2 = `True`)
- When `right_hand_pitch=True`:
  - Standard SNAME / Fossen NED right-hand convention: positive `delta_s` (trailing edge down) generates upward force `Z_s = -0.5 * rho * U_rv^2 * A_s * CL_delta_s * delta_s` on tail `x_s = -a < 0`, creating nose-down pitch moment `tau[4] = -x_s * Z_s` (exact `(r_s x F_s)_y = -x_s * Z_s`).
  - Update `pid.py` so `stern` automatically flips sign when `params.phys.right_hand_pitch` is True!
- When `relative_advance=True`:
  - Propeller advance velocity uses relative surge velocity `Va = 0.944 * jnp.maximum(nu_r[0], 0.0)` instead of ground speed `U = ||nu[:3]||`.

### 1.3 Exact Non-Uniform Unsteady Ocean Current Material Derivative via `jax.jacfwd` + RK4 (`flow.py`, `dynamics.py`)
- In `flow.py`:
  - Add optional 3D current modulation on `FlowField` or `sample_current_3d(flow, pos, time_sec, time_varying, current_scale, current_3d=False)`:
    - Continuous time argument `time_sec` (seconds) so `jax.jacfwd(..., argnums=1)` gives exact spatial Jacobian $\nabla_{\boldsymbol{p}} \boldsymbol{v}_c^n \in \mathbb{R}^{3\times 3}$ and `jax.jacfwd(..., argnums=2)` gives exact temporal derivative $\partial \boldsymbol{v}_c^n / \partial t \in \mathbb{R}^3$!
    - When `current_3d=True`, gently modulate with depth attenuation $\exp(-0.025 |z|)$ and smooth weak vertical internal wave $w_c = 0.06 \sin(0.18 x - 0.12 t) \cos(0.15 y)$ (clipped/smoothly differentiable everywhere!).
- Full body-frame current acceleration in `dynamics.py`:
  $$\dot{\boldsymbol{v}}_c^b = \boldsymbol{R}_b^n(\boldsymbol{\Theta})^T \left(\frac{\partial \boldsymbol{v}_c^n}{\partial t} + (\nabla_{\boldsymbol{p}} \boldsymbol{v}_c^n)\,(\boldsymbol{R}_b^n \boldsymbol{v}^b)\right) - \boldsymbol{\omega}^b \times \boldsymbol{v}_c^b$$
  - Check: for uniform steady flow, $\partial_t \boldsymbol{v}_c^n = 0, \nabla_{\boldsymbol{p}} \boldsymbol{v}_c^n = 0$, and with $p=q=0$, $-\boldsymbol{\omega}\times\boldsymbol{v}_c^b = (r v_c, -r u_c, 0)^T$ — exact generalization of Fossen!
  - Clamp `Dnu_c[:3]` gently to `[-15, 15]` for numerical robustness across cylinder boundary gradients.
- Full **RK4 Integrator (`remus_solver_v2` / integrated `remus_solver`)**:
  - When `use_rk4=True` and `flow` is provided: 5 substeps × `dt=0.02s`, evaluating full coupled `(eta_dot, nu_dot, u_actual_dot)` with live per-stage `sample_current_3d` + `jacfwd` material derivative across all 4 RK4 stages `(k1, k2, k3, k4)`!
- Provide `default_remus_params_v2(cl_delta_r=0.5, cl_delta_s=0.7)` (authentic Fossen fins!) and `default_remus_params_v2(cl_delta_r=3.0, cl_delta_s=4.0)` (for direct apples-to-apples v1 vs v2 physics comparison!).

## 2. Challenge Scenarios (`radar.py`, `env.py`)

### 2.1 Multi-Obstacle 3D Sonar Avoidance + Strict Docking (`sonar_docking_3d`)
- Obstacles stored cleanly in `EnvParams` as fixed-shape arrays `obstacles_xyr: jax.Array` of shape `(MAX_OBS, 3)` (default `MAX_OBS = 4`, unused slots have `r = -1.0` so everything stays static-shape & `jit`/`vmap` friendly!):
  - Slot 0: upstream Karman vortex cylinder `(-13.0, 0.0, 4.0)`
  - Slot 1 & 2 (active in `sonar_docking_3d`): two corridor pillar obstacles right along the natural crossing path, e.g. `(1.5, -2.5, 1.5)` and `(5.5, 3.0, 1.6)` (verified clear of start `(0,-10)` and goal `(0,+10)`!).
- **16-Beam Pure-JAX Vectorized Sonar (`radar.py: sonar_scan`)**:
  - 16 rays spanning horizontal fan `[-75°, +75°]` in body frame (12 horizontal rays at 0° pitch + 2 upward +15° + 2 downward -15° rays), transformed to NED via `Rzyx(phi, theta, psi)`, raycast against ALL active cylinders in `obstacles_xyr` (`max_range = 15.0 m`), returning normalized distances `d / max_range ∈ [0, 1]` of shape `(16,)`.
  - When `params.use_sonar=False`, sonar returns all `1.0` (or separate `obs_dim` controlled cleanly via `params.use_sonar` — **even cleaner**: keep `OBS_DIM = 22` for base scenarios and add `SONAR_RAYS = 16` -> `obs_dim = 22 + 16 = 38` when `use_sonar=True`, or pass `obs_dim` dynamically to `ActorCritic` / `RunningMeanStd` so PPO & SAC automatically adapt to ANY `obs_dim`!).
- **Strict Docking Terminal Constraints (`params.strict_docking = True`)**:
  - Goal reached requires:
    1. `delta_d <= params.tol` (`1.2 m`)
    2. Approach speed `||nu[:3]|| <= params.dock_max_speed` (`0.70 m/s`)
    3. Heading alignment `|ssa(eta[5] - params.dock_heading)| <= params.dock_heading_tol` (`40° = 0.698 rad`, with `dock_heading = pi/2` pointing north into the dock!)
  - Smooth approach shaping near goal (`delta_d < 4.0 m`): gently rewards slowing down toward `dock_max_speed` and aligning heading toward `dock_heading`, plus sonar clearance penalty `w_sonar` when rays detect obstacle `< 3.5 m`!
  - Export `sonar_dists` `(16,)` and `obstacles_xyr` in replay trajectory JSON so the web Canvas renders **glowing live 16-beam sonar rays** hitting obstacles in real time!

### 2.2 Authentic Fossen Fin-Lift Physics v2 Scenario (`physics_v2_fossen`)
- Uses `default_remus_params_v2(cl_delta_r=0.5, cl_delta_s=0.7)` (100% authentic Fossen REMUS 100 fin lift, ZERO artificial multiplier!) + RK4 + `jacfwd` material current acceleration + relative `Va` + 3D midpoint cross-flow drag + right-hand NED pitch + 3D gentle current modulation!
- Uses realistic `max_steps = 1200`, `bounds = [30, 22, 20]` (matching the authentic ~4-6m turning radius of real REMUS 100 in the Karman wake!).
- Also include `physics_v2_matched` (v2 RK4+jacfwd+Va+3D crossflow with `(3.0, 4.0)` fins on the exact same `[-26, 26]×[-18, 18]` arena) for a pure **apples-to-apples Physics v1 vs v2 A/B comparison**!

### 2.3 Sim2Real Blind-Current POMDP (`pomdp_blind_current`)
- `params.hide_current = True`, `params.obs_noise_std = 0.015` (realistic IMU/DVL Gaussian noise on velocity, attitude, angular rate, position; current channels `obs[13:16]` zeroed out so the agent CANNOT read ocean current directly!).
- Implement a clean, ultra-fast **Pure-JAX Recurrent GRU PPO (`ppo_gru` or `use_gru=True` in `ppo.py`)** OR **8-Frame Observation History Stacking Wrapper (`HistoryStackEnv`)** — ACTUALLY **8-Frame History Stacking (or GRU)**? Let's do **TRUE Pure-JAX GRU-PPO (`RecurrentActorCritic` with `nn.GRUCell` inside `jax.lax.scan`, resetting hidden state `h = jnp.where(done[:, None], 0.0, h)` at episode boundaries!!)** — because a real recurrent GRU-PPO in pure JAX is both super fast on 1080Ti AND genuinely impressive for Sim2Real POMDP research!
  - Let's verify hidden state reset on `done` in both rollout & minibatch sequence-chunk SGD (split each 128-step rollout into sequence chunks of length `16` or `32` with stored initial `h0` — standard PureJaxRL / R2D2 / PopGym recurrent PPO!).

## 3. Pure-JAX SAC (`src/remus_jax/sac.py`)
- Clean, modern, end-to-end compiled Pure-JAX Soft Actor-Critic (~300 lines, zero external RL library bloat!):
  - **Actor**: MLP `(256, 256)` (`silu`/`relu` + `LayerNorm`) -> mean & `log_std ∈ [-5, 2]` -> Tanh-Squashed Gaussian (reparameterized sampling with exact Jacobian log-prob, zero `atanh`!).
  - **Twin Q-Networks (`Q1`, `Q2`) + Target Twin Q-Networks** with `LayerNorm` + Polyak averaging (`tau = 0.005`).
  - **Auto-tuned Entropy Temperature `alpha`** (`target_entropy = -ACTION_DIM = -3.0`).
  - **On-Device GPU Ring Replay Buffer (`ReplayBufferState`)**: `capacity = 262_144` (256K transitions on GPU VRAM — easily fits in < 50 MB VRAM on 1080 Ti!), storing `(obs, action, reward, next_obs, terminated)` (explicitly using `info['terminal_obs']` for `next_obs` on terminal steps and `terminated` NOT `done`, so timeout truncations bootstrap cleanly!).
  - **Compiled `sac_train_chunk`**: Runs `N` parallel envs (`num_envs = 64` or `128`, UTD balanced: e.g. `1` env step across `64` envs + `16`–`32` gradient updates of batch `256` per scan step, wrapped in `jax.lax.scan`!).
  - Supports `RunningMeanStd` obs normalization or raw bounded `[-1, 1]` obs (since our obs is ALREADY cleanly bounded in `[-1, 1]`, raw obs works great for SAC without off-policy staleness!).
  - Same `evaluate_policy` / `evaluation_json` output format as PPO so it plugs straight into the dashboard for apples-to-apples **PPO vs SAC** comparison!

## 4. Time-vs-Energy Pareto Frontier (`scripts/run_pareto.py`)
- Sweeps 7 thruster energy penalty scales on `steady_karman` (and/or `physics_v2_matched`):
  - `w_thruster_sq ∈ [0.005, 0.02, 0.06, 0.15, 0.35, 0.70, 1.20]` (scaling `w_thruster` proportionally or cleanly)
- Also evaluates PID across 7 fixed RPMs (`[350, 400, 450, 500, 550, 600]`) on the exact same paired 128-episode batch!
- Exports `pareto` object into `dashboard_data.json` with each point's `(label, w_thruster_sq, success_rate, mean_time_s, mean_total_rpm, mean_total_rpm_sq, mean_return, mean_current_assist, trajectory)`!

## 5. Extended `dashboard_data.json` Schema (100% backwards-compatible with v1!)
Keep every single v1 top-level key intact, and ADD:
- `scenarios` gains:
  - `physics_v2_matched` (v2 RK4+jacfwd+Va+3D crossflow, `(3.0, 4.0)` fins for direct v1 vs v2 A/B)
  - `physics_v2_fossen` (authentic Fossen `(0.5, 0.7)` fins + v2 RK4 + 3D current)
  - `sonar_docking_3d` (multi-obstacle + 16-beam sonar + strict speed/heading docking, with `obstacles` & `sonar_dists` in replay!)
  - `pomdp_blind_current` (blind-current noisy IMU/DVL + Recurrent GRU-PPO!)
- `sac_showdown`: `{ steady_karman: { training, eval }, physics_v2_fossen: { training, eval } }`
- `pareto`: `{ scenario, ppo_points: [...], pid_points: [...], sac_point?: {...} }`
- `physics_comparison`: exact numerical trajectory & energy delta between v1 Euler/uniform-current and v2 RK4/jacfwd/relative-Va/3D-crossflow!
