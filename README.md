# REMUS-JAX

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![JAX 0.6.2](https://img.shields.io/badge/JAX-0.6.2-00b4d8.svg)](https://jax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Tests: 63 passed](https://img.shields.io/badge/pytest-63%20passed-34d399.svg)](tests/)

**Pure-JAX, end-to-end GPU-compiled 6-DOF REMUS 100 AUV hydrodynamic simulator, Karman vortex street LBM solver, 16-beam vectorized 3D sonar docking suite, Pure-JAX PPO / Recurrent GRU-PPO / SAC, and interactive maritime telemetry workbench.**

> 纯 JAX 端到端 GPU 编译的 6 自由度 REMUS 100 自主水下航行器（AUV）流体动力学仿真与强化学习套件：支持 1,440 万 SPS 级并行物理仿真、D2Q9 TRT LBM 卡门涡街流场、v2 高保真 RK4 + `jax.jacfwd` 物质导数海流动力学、16 束纯 JAX 声纳避障与严苛对接、盲流 POMDP 循环策略（GRU-PPO）、纯 JAX 离线策略 SAC、航时–能耗帕累托前沿扫描与交互式海工遥测看板。

> **Technical Report (LaTeX / PDF)**: [`docs/paper/remus_jax_technical_report.pdf`](docs/paper/remus_jax_technical_report.pdf) ([`.tex` source](docs/paper/remus_jax_technical_report.tex)) ｜ **Blog Article (Markdown)**: [`docs/blog_post.md`](docs/blog_post.md)

![REMUS-JAX Interactive Maritime Telemetry Workbench](docs/images/dashboard_preview.png)

---

## Highlights & Verified Benchmarks (NVIDIA GTX 1080 Ti, JAX 0.6.2)

### 1. Massive GPU Parallel Throughput (`4,642×` vs single-core NumPy)

| Workload | Device | Parallel Envs | Steady Throughput (SPS) | Speedup vs NumPy CPU | 100M Steps Time |
| --- | --- | ---: | ---: | ---: | ---: |
| 6-DOF Physics (NumPy ref) | CPU (1 thread) | 1 | `3,107` | `1.0×` | `8.9 h` |
| **JAX 6-DOF Physics (5 substeps)** | **GTX 1080 Ti** | **4,096** | **`14,422,923`** | **`4,642×`** | **`6.9 s`** |
| **JAX Full Rollout (env + flow + reset)** | **GTX 1080 Ti** | **4,096** | **`10,094,186`** | **`3,249×`** | **`9.9 s`** |
| **JAX End-to-End PPO (rollout + GAE + SGD)** | **GTX 1080 Ti** | **2,048** | **`1,237,417`** | **`398×`** | **`80.8 s`** |

- **Double-precision physics verification**: v1 6-DOF JAX dynamics match the independent float64 NumPy Fossen reference across 6 thrust/maneuver regimes (`max_abs_error = 3.21e-5` in float32).
- **LBM Karman Vortex Street**: Pure-JAX D2Q9 Two-Relaxation-Time (TRT) solver generates a `520 × 360 × 64` unsteady wake (`Re = 200`, `U_inf = 0.55 m/s`) in **76.96 s** on GTX 1080 Ti.

---

### 2. High-Fidelity Physics v2 (`v1` Legacy Parity + `v2` Upgraded Solver)

Both **v1** (exact parity with classic Fossen `remus100.py` / `gym_dockauv`) and **v2** (high-fidelity hydrodynamic upgrades) live cleanly side-by-side via `RemusPhysParams` flags:

1. **5-Substep Coupled RK4 Integrator**: Full 15-state `(eta, nu, u_actual)` classical 4th-order Runge-Kutta with live per-stage flow resampling (`4 stages × 5 substeps = 20` evaluations per `0.1 s` RL step).
2. **Exact 3D Non-Uniform Unsteady Material Derivative via `jax.jacfwd`**: Spatial & periodic temporal C1 cardinal Hermite flow interpolation differentiated analytically via `jax.jacfwd`:
   $$\dot{\boldsymbol{v}}_c^b = \boldsymbol{R}_b^n(\boldsymbol{\Theta})^T\!\left(\frac{\partial \boldsymbol{v}_c^n}{\partial t} + (\nabla_{\boldsymbol{p}}\boldsymbol{v}_c^n)(\boldsymbol{R}_b^n\boldsymbol{v}^b)\right) - \boldsymbol{\omega}^b \times \boldsymbol{v}_c^b$$
3. **Relative-Flow Propeller Advance Speed**: `Va = 0.944 * max(u_r, 0)` instead of ground speed `||nu[:3]||`.
4. **Right-Handed NED Stern-Plane Pitch Moment**: Exact `tau[4] = -x_s * Z_s` (`(r_s × F_s)_y`), with automatic PID pitch-sign matching.
5. **Exact 20-Midpoint 3D Cross-Flow Drag**: Full horizontal + vertical strip theory (`Y_h, Z_h, M_h, N_h`) with exact length `L` and strictly dissipative moments.
6. **Authentic Fossen (2021) Fin Lift**: Supports both maneuverable `(3.0, 4.0)` and authentic Fossen REMUS 100 `(0.5, 0.7)` fin lift coefficients, plus optional 3D depth attenuation and mild vertical internal wave modulation.

**Physics v1 vs v2 Open-Loop A/B Divergence (24 s identical controls)**: RMS position difference = **`4.3042 m`**, max position difference = **`6.3266 m`**.

---

### 3. 8-Scenario Grand Slam Results (128 Paired Episodes Each)

Every trained RL policy across all **4 v1 scenarios + 4 v2 challenge scenarios** achieved **100.0% success** on paired 128-episode benchmarks:

| Scenario | Suite | Policy | Success | Mean Return | Mean Steps | Mean Σn² (Energy) | Current Assist | Baseline Comparison |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `steady_karman` | v1 | **PPO** | **100.0%** | `478.7` | `252.0` | `85.0M` | `+0.3212` | `-24.2%` Σn² vs PID@600, `-32.8%` vs PID@450; no-current PPO ablation = `0.0%` |
| `unsteady_karman` | v1 | **PPO** | **100.0%** | `471.7` | `319.0` | `108.3M` | `+0.0331` | `477.7` (`100.0%`) across 128 random shedding phases |
| `no_current` | v1 | **PPO** | **100.0%** | `483.9` | `226.0` | `75.1M` | `0.0000` | Matches PID@600 (`485.0`) |
| `domain_rand` | v1 | **PPO** | **100.0%** | `479.6` | `254.0` | `85.7M` | `+0.3367` | Randomized 3 m start & goal disks |
| `physics_v2_matched` | v2 | **PPO** | **100.0%** | `479.4` | `245.0` | `82.3M` | `+0.3452` | Beats PID@600 (`282.0` / `96.3M`) & PID@450 (`665.0` / `131.7M`) |
| `physics_v2_fossen` | v2 | **PPO** | **100.0%** | `479.9` | `262.0` | `80.0M` | `+0.3178` | **4.43× faster & -65.5% energy** vs PID@450 (`1160` / `232.0M`); PID@600 = `0.0%` OOB |
| `physics_v2_fossen` | v2 | **Pure-JAX SAC** | **100.0%** | **`481.4`** | **`254.0`** | **`79.0M`** | **`+0.3406`** | **1.05M steps (43.7× fewer samples than PPO)** & faster wall-clock (`321 s` vs `375 s`)! |
| `sonar_docking_3d` | v2 | **38-D Sonar PPO** | **100.0%** | `460.1` | `314.0` | `82.3M` | `+0.2796` | **2.69× faster & -51.1% energy** vs PID@450 (`845` / `168.2M`); PID@600 = `100%` pillar crash |
| `pomdp_blind_current` | v2 | **GRU-PPO** | **100.0%** | **`474.6`** | **`275.2`** | **`88.0M`** | **`+0.2359`** | Beats memoryless MLP-PPO (`471.9` / `288.4` / `95.8M`, `-8.1%` energy) & PID@450 (`39.8%`) |

---

### 4. Pure-JAX SAC vs PPO Sample-Efficiency Showdown

| Scenario | Algorithm | Env Steps | Wall Time (1080 Ti) | Success | Return | Steps | Σn² Energy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady_karman` (v1 Euler) | **Pure-JAX SAC** | **`1.05M`** | `268 s` | **100.0%** | `476.5` | `284.0` | **`85.6M`** |
| `steady_karman` (v1 Euler) | **PPO** | `32.77M` | **`60 s`** | **100.0%** | `477.7` | **`270.0`** | `91.7M` |
| `physics_v2_fossen` (v2 RK4+`jacfwd`) | **Pure-JAX SAC** | **`1.05M`** | **`321 s`** | **100.0%** | **`481.4`** | **`254.0`** | **`79.0M`** |
| `physics_v2_fossen` (v2 RK4+`jacfwd`) | **PPO** | `45.88M` | `375 s` | **100.0%** | `479.9` | `262.0` | `80.0M` |

> **Key Takeaway**: On lightweight v1 Euler physics, massive GPU rollout parallelism lets on-policy PPO win wall-clock time (`60 s` vs `268 s`). On expensive high-fidelity v2 RK4 + `jacfwd` authentic-Fossen physics, off-policy SAC's **43.7× sample efficiency** overtakes PPO in **both wall-clock speed (`321 s` vs `375 s`) and final policy quality (`481.4` vs `479.9`)**.

---

### 5. Time-vs-Energy Pareto Sweep (`steady_karman`)

All **7/7** PPO quadratic thruster-penalty policies (`w_thruster_sq ∈ {0.005, 0.02, 0.06, 0.15, 0.35, 0.70, 1.20}`, trained via Pareto continuation and scored under the common benchmark reward) achieved **100.0% success** (`26.6–30.1 s`, `89.9M–102.4M` RPM²), strictly dominating all 6 fixed-RPM PID baselines (`PID 350/400 = 0%`, `PID 450 = 63.9 s / 126.5M`, `PID 550 = 38.5 s / 112.1M`, `PID 600 = 32.6 s / 112.2M`).

---

## Quickstart

### 1. Python Environment & Tests

Requires Python 3.11 or 3.12 (install your platform-appropriate `jax` / `jax[cuda12]` wheel first if using a GPU):

```bash
pip install -e '.[dev]'
python -c "import jax; print(jax.__version__, jax.devices())"
pytest -q
```

### 2. Run Experiments

```bash
# Quick end-to-end smoke (v1 or v2)
python scripts/run_experiments.py --quick
python scripts/run_v2_suite.py --quick

# Full v1 flow generation, benchmarks & 4 scenarios
python scripts/generate_flow.py
python scripts/run_experiments.py

# Full v2 upgrade suite (Physics A/B, 4 challenge scenarios, SAC showdown, Pareto sweep)
python scripts/run_v2_suite.py --all
# Or run individual modules:
python scripts/run_v2_suite.py --physics-ab
python scripts/run_v2_suite.py --scenarios --scenario-names sonar_docking_3d pomdp_blind_current
python scripts/run_v2_suite.py --sac
python scripts/run_pareto.py
```

All v2 modules merge atomically into `artifacts/full/dashboard_data.json` without overwriting existing v1 scenarios, benchmarks, or ablations.

### 3. Launch the Interactive Telemetry Workbench

A compact pre-computed `dashboard_data.json` (all 8 scenarios, benchmarks, Physics A/B, SAC showdown, and Pareto table) is bundled under `web/public/data/dashboard_data.json`:

```bash
cd web
npm install
npm run dev
# Or build & preview:
npm run build && npx vite preview --port 4173 --host 127.0.0.1
```

On macOS, you can also double-click `start_dashboard.command` to open the workbench directly at `http://127.0.0.1:4173/`.

---

## Repository Structure

```text
remus-jax/
├── src/remus_jax/
│   ├── gnc.py              # NED kinematics, Coriolis, restoring forces, 3D midpoint cross-flow drag
│   ├── flow.py             # Pure-JAX D2Q9 TRT LBM solver, C1 Hermite 3D sampling & jax.jacfwd derivs
│   ├── dynamics.py         # 6-DOF REMUS 100 v1 Euler & v2 coupled RK4 + full current material accel
│   ├── radar.py            # Multi-cylinder collision & vectorized 16-beam 3D sonar raycasting
│   ├── env.py              # Stateless PyTree environment + all 8 v1/v2 scenario factories
│   ├── pid.py              # Explicit-state cascaded depth/pitch/heading PID baseline
│   ├── ppo.py              # PureJaxRL-style compiled MLP-PPO & Recurrent GRU-PPO + paired eval
│   ├── sac.py              # Pure-JAX LayerNorm Twin-Q SAC with on-device GPU ring replay buffer
│   ├── benchmark.py        # Float64 NumPy oracle verification & CPU/GPU scaling benchmarks
│   └── _numpy_reference.py # Independent double-precision NumPy reference solver
├── scripts/
│   ├── generate_flow.py    # Generate/cache 520x360x64 Karman vortex street flow.npz
│   ├── run_experiments.py  # v1 full benchmark + 4-scenario training + ablations pipeline
│   ├── run_v2_suite.py     # v2 modular Physics A/B, scenarios, SAC showdown & Pareto pipeline
│   ├── run_pareto.py       # Standalone Pareto time-vs-energy sweep entrypoint
│   └── v2_results.py       # Atomic dashboard JSON merger & non-dominated Pareto selector
├── tests/                  # 63 unit, numerical-oracle, gradient, sonar, GRU, SAC & merge tests
├── web/                    # React + TypeScript + Canvas interactive maritime telemetry workbench
├── docs/images/            # Dashboard preview assets
├── ARCHITECTURE.md         # v1 clean-room architecture contract
├── ARCHITECTURE_V2.md      # v2 high-fidelity physics, sonar, POMDP, SAC & Pareto contract
└── LICENSE                 # MIT License
```

---

## Credits & References

- **Thor I. Fossen (2021)**, *Handbook of Marine Craft Hydrodynamics and Motion Control* (2nd ed., Wiley) & [PythonVehicleSimulator](https://github.com/cybergalactic/PythonVehicleSimulator) (`remus100.py`).
- Evolved from the author's original graduate research project [`daihuiao/gym_dockauv`](https://github.com/daihuiao/gym_dockauv) (branch `e611(copy)_jax`), thoroughly audited, debugged, and rebuilt from the ground up in pure modern JAX.
