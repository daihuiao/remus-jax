#!/usr/bin/env python3
"""Generate publication-grade vector PDF & 300-DPI PNG figures from verified GPU results."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / 'artifacts' / 'full' / 'dashboard_data.json'
OUT_DIR = Path(__file__).resolve().parent / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean IEEE / scientific publication typography (ASCII/English labels in figures
# ensure universal compatibility in both XeLaTeX PDFs and web/blog dark/light themes,
# while avoiding any CJK font metric quirks inside matplotlib axes).
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'grid.color': '#cbd5e1',
    'grid.linestyle': '--',
    'grid.linewidth': 0.55,
    'grid.alpha': 0.65,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'legend.frameon': True,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '#cbd5e1',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
})

C_CYAN = '#0284c7'
C_TEAL = '#0d9488'
C_GREEN = '#16a34a'
C_VIOLET = '#7c3aed'
C_AMBER = '#d97706'
C_RED = '#dc2626'
C_SLATE = '#475569'


def save_fig(fig, stem):
    fig.savefig(OUT_DIR / f'{stem}.pdf')
    fig.savefig(OUT_DIR / f'{stem}.png')
    plt.close(fig)
    print(f'[ok] Saved {stem}.pdf & {stem}.png')


def plot_vorticity_bg(ax, flow):
    x = np.asarray(flow['x'])
    y = np.asarray(flow['y'])
    w = np.asarray(flow['vorticity'][0])
    vmax = 0.72
    im = ax.pcolormesh(x, y, w, shading='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax, alpha=0.38)
    ax.set_aspect('equal', adjustable='box')
    return im


def fig1_scaling(d):
    b = d['benchmarks']
    np_sps = b['numpy_cpu_physics']['sps']
    gpu = b['jax']['gpu']
    cpu = b['jax']['cpu']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={'width_ratios': [1.35, 1.0]})

    # Left: Log-log scaling
    for key, label, color, marker, ls in [
        ('physics', 'JAX GPU Physics (5 substeps)', C_CYAN, 'o', '-'),
        ('rollout', 'JAX GPU Full Rollout (env+flow)', C_GREEN, 's', '-'),
        ('ppo_scaling', 'JAX GPU End-to-End PPO', C_VIOLET, '^', '-'),
    ]:
        pts = sorted(gpu[key], key=lambda p: p['envs'])
        xs = [p['envs'] for p in pts]
        ys = [p['sps'] for p in pts]
        ax1.loglog(xs, ys, marker=marker, color=color, lw=2.0, ms=5.5, ls=ls, label=label)

    cpu_phys = sorted(cpu['physics'], key=lambda p: p['envs'])
    ax1.loglog([p['envs'] for p in cpu_phys], [p['sps'] for p in cpu_phys],
               marker='D', color=C_AMBER, lw=1.6, ms=4.8, ls='--', label='JAX CPU Physics')
    ax1.axhline(np_sps, color=C_SLATE, ls=':', lw=1.6, label=f'NumPy 1-Env CPU ({np_sps:,.0f} SPS)')

    # Annotate peaks
    ax1.annotate('14.42M SPS\n(4,642x)', xy=(4096, 14422923), xytext=(620, 1.2e7),
                 fontsize=8.2, fontweight='bold', color=C_CYAN,
                 arrowprops=dict(arrowstyle='->', color=C_CYAN, lw=1.0))
    ax1.annotate('1.24M SPS\n(PPO, 2048 envs)', xy=(2048, 1237417), xytext=(520, 1.1e5),
                 fontsize=8.0, fontweight='bold', color=C_VIOLET,
                 arrowprops=dict(arrowstyle='->', color=C_VIOLET, lw=1.0))

    ax1.set_xlabel('Parallel Environments (log scale)')
    ax1.set_ylabel('Steady-State Throughput (SPS, log scale)')
    ax1.set_title('(a) Parallel Throughput Scaling on GTX 1080 Ti')
    ax1.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_ylim(1.2e3, 3.5e7)
    ax1.legend(loc='lower right', fontsize=7.6)

    # Right: Time for 100M transitions (log horizontal bar)
    items = [
        ('NumPy CPU\nPhysics (1 env)', 1e8 / np_sps, C_SLATE, '8.94 h'),
        ('JAX CPU\nPhysics (64 envs)', 1e8 / max(p['sps'] for p in cpu['physics']), C_AMBER, '101.4 s'),
        ('JAX GPU PPO\nEnd-to-End (2048)', 1e8 / max(p['sps'] for p in gpu['ppo_scaling']), C_VIOLET, '80.8 s'),
        ('JAX GPU Rollout\n(4096 envs)', 1e8 / max(p['sps'] for p in gpu['rollout']), C_GREEN, '9.9 s'),
        ('JAX GPU Physics\n(4096 envs)', 1e8 / max(p['sps'] for p in gpu['physics']), C_CYAN, '6.9 s'),
    ]
    y_pos = np.arange(len(items))
    vals = [it[1] for it in items]
    bars = ax2.barh(y_pos, vals, color=[it[2] for it in items], height=0.58, alpha=0.88)
    ax2.set_xscale('log')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel('Wall-Clock Time for 100M Steps (s, log scale)')
    ax2.set_title('(b) Time to Simulate 100M Steps')
    ax2.set_xlim(1, 2.2e5)
    for bar, (_, v, _, txt) in zip(bars, items):
        ax2.text(v * 1.28, bar.get_y() + bar.get_height() / 2, txt,
                 va='center', ha='left', fontsize=8.3, fontweight='bold', color='#1e293b')

    fig.tight_layout()
    save_fig(fig, 'fig1_scaling_benchmark')


def fig2_physics_ab(d):
    ab = d['physics_comparison']
    flow = d['flow']
    t = np.asarray(ab['time_s'])
    eta1 = np.asarray(ab['v1']['eta'])
    eta2 = np.asarray(ab['v2']['eta'])
    perr = np.asarray(ab['position_error_m'])
    edelta = np.asarray(ab['energy_delta']) / 1e3  # kRPM^2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # Left: Open-loop spatial trajectories over vorticity
    plot_vorticity_bg(ax1, flow)
    cx, cy, cr = flow['cylinder']
    ax1.add_patch(Circle((cx, cy), cr, facecolor='#334155', edgecolor='#0f172a', lw=1.2, zorder=4))
    ax1.plot(eta1[:, 0], eta1[:, 1], color=C_AMBER, lw=2.2, ls='--', label='v1: Euler + Uniform Current + 21-pt Drag', zorder=5)
    ax1.plot(eta2[:, 0], eta2[:, 1], color=C_CYAN, lw=2.4, label='v2: RK4 + jacfwd Material Accel + Rel. Va', zorder=6)
    ax1.scatter([eta1[0, 0]], [eta1[0, 1]], color='#0f172a', s=42, zorder=7, label='Start (0, -10)')
    ax1.scatter([eta1[-1, 0], eta2[-1, 0]], [eta1[-1, 1], eta2[-1, 1]],
                color=[C_AMBER, C_CYAN], edgecolor='white', s=52, zorder=8)
    ax1.plot([eta1[-1, 0], eta2[-1, 0]], [eta1[-1, 1], eta2[-1, 1]], color=C_RED, lw=1.4, ls=':', zorder=7)
    mx = 0.5 * (eta1[-1, 0] + eta2[-1, 0])
    my = 0.5 * (eta1[-1, 1] + eta2[-1, 1])
    ax1.annotate(f'Δp(24s) = {perr[-1]:.2f} m', xy=(mx, my), xytext=(mx + 1.8, my + 1.8),
                 fontsize=8.0, fontweight='bold', color=C_RED,
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor=C_RED, alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.1))
    ax1.set_xlim(-20, 29)
    ax1.set_ylim(-15, 15)
    ax1.set_xlabel('X (m, Downstream)')
    ax1.set_ylabel('Y (m, Cross-Stream)')
    ax1.set_title('(a) Identical Open-Loop Controls (24 s) in Karman Wake')
    ax1.legend(loc='upper left', fontsize=7.5)

    # Right: Error curves
    l1 = ax2.plot(t, perr, color=C_CYAN, lw=2.2, label='3D Position Divergence ||p_v2 - p_v1|| (m)')
    ax2.axhline(ab['rms_position_m'], color=C_CYAN, ls=':', lw=1.2, alpha=0.8)
    ax2.text(0.8, ab['rms_position_m'] + 0.32, f"RMS = {ab['rms_position_m']:.2f} m (Max = {perr.max():.2f} m)",
             fontsize=7.9, color=C_CYAN, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.82))
    ax2.set_xlabel('Elapsed Time (s)')
    ax2.set_ylabel('Position Error (m)', color=C_CYAN)
    ax2.tick_params(axis='y', labelcolor=C_CYAN)
    ax2.set_ylim(0, perr.max() * 1.18)

    ax2r = ax2.twinx()
    ax2r.grid(False)
    l2 = ax2r.plot(t, edelta, color=C_AMBER, lw=1.8, ls='--', label='Cumulative Σn² Delta (×10³ RPM², right)')
    ax2r.set_ylabel('Cumulative Σn² Delta (×10³ RPM²)', color=C_AMBER)
    ax2r.tick_params(axis='y', labelcolor=C_AMBER)
    ax2.set_title('(b) Open-Loop Divergence Growth (v2 − v1)')

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc='upper left', fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, 'fig2_physics_v1_v2_ab')


def fig3_trajectories(d):
    flow = d['flow']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35))

    # Left: physics_v2_fossen (authentic 0.5/0.7 fin lifts)
    s_f = d['scenarios']['physics_v2_fossen']
    sac_f = d['sac_showdown']['physics_v2_fossen']['eval']
    plot_vorticity_bg(ax1, flow)
    cx, cy, cr = flow['cylinder']
    ax1.add_patch(Circle((cx, cy), cr, facecolor='#334155', edgecolor='#0f172a', lw=1.2, zorder=4))
    ax1.add_patch(Circle((0, 10), 1.0, facecolor='#dcfce7', edgecolor=C_GREEN, lw=1.3, ls='--', alpha=0.85, zorder=3))

    tracks_f = [
        ('PID@600 (OOB, 924 steps)', s_f['pid']['pid_600'], C_RED, ':', 1.4),
        ('PID@450 (1160 steps, 232M)', s_f['pid']['pid_450'], C_AMBER, '--', 1.7),
        ('PPO (262 steps, 80.0M)', s_f['ppo'], C_VIOLET, '-', 2.1),
        ('SAC (254 steps, 79.0M)', sac_f, C_CYAN, '-', 2.3),
    ]
    for lbl, ev, col, ls, lw in tracks_f:
        eta = np.asarray(ev['trajectory']['eta'])
        ax1.plot(eta[:, 0], eta[:, 1], color=col, ls=ls, lw=lw, label=lbl, zorder=6)
        if 'OOB' in lbl:
            ax1.scatter([eta[-1, 0]], [eta[-1, 1]], marker='x', s=65, color=C_RED, lw=2.0, zorder=8)
    ax1.scatter([0, 0], [-10, 10], color=['#0f172a', C_GREEN], edgecolor='white', s=52, zorder=9)
    ax1.set_xlim(-18, 33)
    ax1.set_ylim(-14, 22)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('(a) Authentic Fossen Fins (0.5/0.7) + RK4 + 3D Flow')
    ax1.legend(loc='lower right', fontsize=7.4)

    # Right: sonar_docking_3d (3 obstacles + 16-beam sonar fan)
    s_s = d['scenarios']['sonar_docking_3d']
    ppo_s = s_s['ppo']
    plot_vorticity_bg(ax2, flow)
    for idx, (ox, oy, r) in enumerate(ppo_s['obstacles']):
        ax2.add_patch(Circle((ox, oy), r + ppo_s['safety_radius'], facecolor='none',
                             edgecolor=C_AMBER, lw=0.9, ls='--', zorder=4))
        ax2.add_patch(Circle((ox, oy), r, facecolor='#334155', edgecolor='#0f172a', lw=1.2, zorder=5))
    ax2.add_patch(Circle((0, 10), ppo_s['tol'], facecolor='#dcfce7', edgecolor=C_GREEN, lw=1.3, ls='--', alpha=0.85, zorder=3))

    for lbl, ev, col, ls, lw in [
        ('PID@600 (Crash @ step 112)', s_s['pid']['pid_600'], C_RED, ':', 1.7),
        ('PID@450 (845 steps, 168.2M)', s_s['pid']['pid_450'], C_AMBER, '--', 1.7),
        ('38-D Sonar PPO (314 steps, 82.3M)', ppo_s, C_TEAL, '-', 2.4),
    ]:
        eta = np.asarray(ev['trajectory']['eta'])
        ax2.plot(eta[:, 0], eta[:, 1], color=col, ls=ls, lw=lw, label=lbl, zorder=6)
        if 'Crash' in lbl:
            ax2.scatter([eta[-1, 0]], [eta[-1, 1]], marker='X', s=75, color=C_RED, edgecolor='white', lw=0.8, zorder=10)

    # Draw 16-beam sonar fan on PPO at mid-corridor frame (~step 115)
    tr = ppo_s['trajectory']
    eta_p = np.asarray(tr['eta'])
    sdists = np.asarray(tr['sonar_dists'])
    dirs = np.asarray(ppo_s['sonar_directions'])
    rmax = ppo_s['sonar_max_range']
    # Pick a frame right between the two corridor pillars where multiple beams hit
    hits_per_step = (sdists < 0.99).sum(axis=1)
    mid_candidates = np.where((eta_p[:, 1] > -4.5) & (eta_p[:, 1] < 4.0) & (hits_per_step >= 3))[0]
    fi = int(mid_candidates[len(mid_candidates) // 2]) if len(mid_candidates) else 100
    x0, y0, _, phi, theta, psi = eta_p[fi]
    for j in range(16):
        u, v, w = dirs[j]
        lat = np.cos(phi) * v - np.sin(phi) * w
        fwd = np.cos(theta) * u + np.sin(theta) * (np.sin(phi) * v + np.cos(phi) * w)
        dist = sdists[fi, j] * rmax
        xe = x0 + dist * (np.cos(psi) * fwd - np.sin(psi) * lat)
        ye = y0 + dist * (np.sin(psi) * fwd + np.cos(psi) * lat)
        hit = sdists[fi, j] < 0.999
        ax2.plot([x0, xe], [y0, ye], color='#06b6d4' if hit else '#38bdf8',
                 lw=1.1 if hit else 0.65, alpha=0.88 if hit else 0.32, zorder=7)
        if hit:
            ax2.scatter([xe], [ye], color='#0891b2', s=14, zorder=8)
    ax2.scatter([x0], [y0], color=C_TEAL, edgecolor='white', s=45, zorder=9)
    ax2.scatter([0, 0], [-10, 10], color=['#0f172a', C_GREEN], edgecolor='white', s=52, zorder=9)
    ax2.set_xlim(-18, 16)
    ax2.set_ylim(-13, 14)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(f'(b) 3D 16-Beam Sonar Avoidance & Strict Docking (fan @ step {fi})')
    ax2.legend(loc='lower right', fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, 'fig3_vortex_and_sonar_trajectories')


def extract_curve(curve, x_key, y_key, dedup_x=False):
    if dedup_x:
        # Aggregate PPO rows that share a chunk-end wall timestamp cleanly
        buckets = {}
        order = []
        for p in curve:
            c = p.get('completed', 0)
            if c <= 0:
                continue
            x = p.get(x_key)
            y = p.get(y_key)
            if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)):
                continue
            k = round(float(x), 4)
            if k not in buckets:
                buckets[k] = [0.0, 0.0]
                order.append(k)
            buckets[k][0] += y * c
            buckets[k][1] += c
        xs = [k for k in order]
        ys = [buckets[k][0] / max(buckets[k][1], 1.0) for k in order]
        return np.asarray(xs), np.asarray(ys)
    xs, ys = [], []
    for p in curve:
        if p.get('completed', 0) <= 0:
            continue
        x = p.get(x_key)
        y = p.get(y_key)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            xs.append(x / 1e6 if x_key == 'env_steps' else x)
            ys.append(y)
    return np.asarray(xs), np.asarray(ys)


def smooth(y, w=5):
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode='edge'), kernel, mode='valid')


def fig4_sac_vs_ppo(d):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.5))
    scenes = [
        ('steady_karman', 'Light Physics: steady_karman (v1 Euler)'),
        ('physics_v2_fossen', 'Heavy Physics: physics_v2_fossen (v2 RK4 + jacfwd + 0.5/0.7 Fins)'),
    ]
    for col_i, (key, title) in enumerate(scenes):
        sc = d['sac_showdown'][key]
        sac_c = sc['training']['curve']
        ppo_c = sc['ppo']['training']['curve']
        pid450 = d['scenarios'][key]['pid']['pid_450']['metrics']['mean_return']

        # Top row: vs Log Env Steps (M)
        ax_top = axes[0, col_i]
        sx, sy = extract_curve(sac_c, 'env_steps', 'episode_return')
        px, py = extract_curve(ppo_c, 'env_steps', 'episode_return')
        ax_top.semilogx(sx, smooth(sy, 5), color=C_CYAN, lw=2.2, label=f"SAC (1.05M steps -> {sc['eval']['metrics']['mean_return']:.1f})")
        ax_top.semilogx(px, smooth(py, 7), color=C_VIOLET, lw=2.0, ls='--', label=f"PPO ({sc['ppo']['training']['total_env_steps']/1e6:.1f}M steps -> {sc['ppo']['eval']['metrics']['mean_return']:.1f})")
        ax_top.axhline(pid450, color=C_AMBER, ls=':', lw=1.4, label=f'PID@450 ({pid450:.1f})')
        ax_top.set_title(title, fontsize=9.6)
        ax_top.set_xlabel('Environment Steps (Millions, log scale)')
        if col_i == 0:
            ax_top.set_ylabel('Episode Return')
        ax_top.set_ylim(-360, 530)
        ax_top.legend(loc='lower right', fontsize=7.5)

        # Bottom row: vs Wall-Clock Time (s)
        ax_bot = axes[1, col_i]
        st, sy2 = extract_curve(sac_c, 'wall_seconds', 'episode_return')
        pt, py2 = extract_curve(ppo_c, 'wall_seconds', 'episode_return', dedup_x=True)
        ax_bot.plot(st, smooth(sy2, 5), color=C_CYAN, lw=2.2, label=f"SAC ({sc['training']['seconds_including_compile']:.0f} s)")
        ax_bot.plot(pt, py2, color=C_VIOLET, lw=2.1, ls='--', marker='o', ms=3.5, label=f"PPO ({sc['ppo']['training']['seconds_including_compile']:.0f} s)")
        ax_bot.axhline(pid450, color=C_AMBER, ls=':', lw=1.4)
        ax_bot.set_xlabel('GTX 1080 Ti Wall-Clock Time (s, incl. XLA compile)')
        if col_i == 0:
            ax_bot.set_ylabel('Episode Return')
            ax_bot.text(122, 165, 'Light physics:\nPPO wins wall-clock\n(60 s vs 268 s)',
                        fontsize=8.2, fontweight='bold', color=C_VIOLET,
                        bbox=dict(boxstyle='round,pad=0.35', facecolor='#f5f3ff', edgecolor=C_VIOLET, alpha=0.92))
        else:
            ax_bot.text(24, 155, 'Heavy RK4+jacfwd physics:\nSAC overtakes PPO in BOTH\nwall-clock (321s vs 375s)\nand return (481.4 vs 479.9)!',
                        fontsize=8.0, fontweight='bold', color=C_CYAN,
                        bbox=dict(boxstyle='round,pad=0.35', facecolor='#f0f9ff', edgecolor=C_CYAN, alpha=0.94))
        ax_bot.set_ylim(-360, 530)
        ax_bot.legend(loc='lower right', fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, 'fig4_sac_vs_ppo_crossover')


def fig5_pomdp_and_pareto(d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # Left: POMDP GRU-PPO vs MLP-PPO learning curves
    pomdp = d['scenarios']['pomdp_blind_current']
    gx, gy = extract_curve(pomdp['training']['curve'], 'env_steps', 'episode_return')
    mx, my = extract_curve(pomdp['mlp_ppo']['training']['curve'], 'env_steps', 'episode_return')
    ax1.plot(gx, smooth(gy, 7), color=C_GREEN, lw=2.2,
             label=f"GRU-PPO (ret={pomdp['ppo']['metrics']['mean_return']:.1f}, Σn²=88.0M)")
    ax1.plot(mx, smooth(my, 7), color=C_VIOLET, lw=1.9, ls='--',
             label=f"MLP-PPO (ret={pomdp['mlp_ppo']['eval']['metrics']['mean_return']:.1f}, Σn²=95.8M)")
    ax1.axhline(pomdp['pid']['pid_600']['metrics']['mean_return'], color=C_AMBER, ls=':', lw=1.4,
                label=f"PID@600 (100%, ret={pomdp['pid']['pid_600']['metrics']['mean_return']:.1f}, Σn²=137.3M)")
    ax1.axhline(pomdp['pid']['pid_450']['metrics']['mean_return'], color=C_RED, ls='-.', lw=1.3,
                label=f"PID@450 (39.8% succ, ret={pomdp['pid']['pid_450']['metrics']['mean_return']:.1f})")
    ax1.set_xlabel('Environment Steps (Millions)')
    ax1.set_ylabel('Episode Return')
    ax1.set_title('(a) Blind-Current Noisy POMDP: GRU-PPO vs MLP-PPO')
    ax1.set_ylim(-320, 520)
    ax1.legend(loc='lower right', fontsize=7.4)

    # Right: Time-vs-Energy Pareto Plane
    par = d['pareto']
    ppo_pts = par['ppo_points']
    pid_ok = [p for p in par['pid_points'] if p['success_rate'] >= 1.0]
    pid_fail = [p for p in par['pid_points'] if p['success_rate'] < 1.0]

    # Plot PID feasible curve
    pid_ok_s = sorted(pid_ok, key=lambda p: p['mean_time_s'])
    ax2.plot([p['mean_time_s'] for p in pid_ok_s], [p['mean_total_rpm_sq'] / 1e6 for p in pid_ok_s],
             color=C_AMBER, lw=1.8, ls='--', marker='s', ms=6.2, label='PID Fixed RPM (100% succ)')
    pid_offsets = {
        'PID 600': (-18, 8),
        'PID 550': (-8, -14),
        'PID 500': (5, -12),
        'PID 450': (4, 6),
    }
    for p in pid_ok_s:
        dx, dy = pid_offsets.get(p['label'], (4, 5))
        ax2.annotate(p['label'], (p['mean_time_s'], p['mean_total_rpm_sq'] / 1e6),
                     xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color='#92400e', fontweight='bold')

    # Plot PID failed points
    ax2.scatter([p['mean_time_s'] for p in pid_fail], [p['mean_total_rpm_sq'] / 1e6 for p in pid_fail],
                marker='x', s=65, color=C_RED, lw=1.8, label='PID Failed (0% succ, timeout)')
    for p in pid_fail:
        ax2.annotate(p['label'] + ' (0%)', (p['mean_time_s'], p['mean_total_rpm_sq'] / 1e6),
                     xytext=(-52, -12 if '350' in p['label'] else 5), textcoords='offset points',
                     fontsize=7.3, color=C_RED)

    # Plot PPO 7-point cluster & highlight Pareto frontier
    front = set(par['frontier'])
    ppo_norm = [p for p in ppo_pts if p['label'] not in front]
    ppo_star = [p for p in ppo_pts if p['label'] in front]
    ax2.scatter([p['mean_time_s'] for p in ppo_norm], [p['mean_total_rpm_sq'] / 1e6 for p in ppo_norm],
                color=C_CYAN, s=46, edgecolor='white', lw=0.7, zorder=6, label='PPO Sweep (7/7 = 100% succ)')
    ax2.scatter([p['mean_time_s'] for p in ppo_star], [p['mean_total_rpm_sq'] / 1e6 for p in ppo_star],
                color=C_GREEN, marker='*', s=170, edgecolor='#064e3b', lw=0.8, zorder=8,
                label='Non-Dominated Optimum (PPO 1.2)')
    if ppo_star:
        p0 = ppo_star[0]
        ax2.annotate(f"PPO 1.2\n({p0['mean_time_s']:.1f}s, {p0['mean_total_rpm_sq']/1e6:.1f}M)",
                     xy=(p0['mean_time_s'], p0['mean_total_rpm_sq'] / 1e6),
                     xytext=(p0['mean_time_s'] + 12, p0['mean_total_rpm_sq'] / 1e6 - 7),
                     fontsize=7.8, fontweight='bold', color='#047857',
                     arrowprops=dict(arrowstyle='->', color='#047857', lw=1.0))

    # Shaded dominance region from PPO 1.2
    if ppo_star:
        ax2.axvspan(20, ppo_star[0]['mean_time_s'], color='#dcfce7', alpha=0.22)
    ax2.set_xlabel('Mean Mission Time (s)  [lower is better]')
    ax2.set_ylabel('Quadratic Energy Σn² (×10⁶ RPM²)')
    ax2.set_title('(b) Time-vs-Energy Pareto Trade-off (lower-left is better)')
    ax2.set_xlim(22, 106)
    ax2.set_ylim(78, 168)
    ax2.legend(loc='upper left', fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, 'fig5_pomdp_and_pareto')


def main():
    d = json.loads(DATA_PATH.read_text(encoding='utf-8'))
    fig1_scaling(d)
    fig2_physics_ab(d)
    fig3_trajectories(d)
    fig4_sac_vs_ppo(d)
    fig5_pomdp_and_pareto(d)


if __name__ == '__main__':
    main()
