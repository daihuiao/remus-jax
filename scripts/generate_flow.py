"""Generate an LBM cache and a time-resolved, downsampled dashboard grid."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'src'))

from remus_jax.flow import flow_to_json, generate_karman_flow_lbm, save_flow_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--nx', type=int)
    parser.add_argument('--ny', type=int)
    parser.add_argument('--num-frames', type=int)
    parser.add_argument('--warmup-steps', type=int)
    parser.add_argument('--sample-interval', type=int)
    parser.add_argument('--re', type=float, default=200.)
    parser.add_argument('--u-inlet', type=float, default=.04)
    parser.add_argument('--current-speed', type=float, default=.55)
    parser.add_argument('--stride', type=int)
    a = parser.parse_args()
    output = a.output or ROOT / 'artifacts' / ('quick' if a.quick else 'full') / 'flow.npz'
    grid_path = a.json or output.with_suffix('.json')
    if output.suffix != '.npz' or grid_path == output:
        parser.error('Use distinct output paths and an .npz cache')
    if a.current_speed <= 0:
        parser.error('current-speed must be positive')
    nx, ny, count = (130, 90, 16) if a.quick else (520, 360, 64)
    flow = generate_karman_flow_lbm(nx=a.nx or nx, ny=a.ny or ny,
                                    num_frames=a.num_frames or count, re=a.re,
                                    warmup_steps=a.warmup_steps, sample_interval=a.sample_interval,
                                    u_inlet=a.u_inlet, current_speed=a.current_speed)
    peak = float(np.hypot(np.asarray(flow.u_frames), np.asarray(flow.v_frames)).max())
    if not np.isfinite(peak):
        raise FloatingPointError('Unstable LBM solution')
    output.parent.mkdir(parents=True, exist_ok=True)
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    save_flow_npz(flow, output)
    with grid_path.open('w') as fp:
        json.dump(flow_to_json(flow, a.stride or (2 if a.quick else 5)), fp,
                  allow_nan=False, separators=(',', ':'))
    print(json.dumps(dict(cache=str(output), grid=str(grid_path), shape=flow.u_frames.shape,
                          peak_m_s=peak, dt_frame=float(flow.dt_frame)), indent=2))


if __name__ == '__main__':
    main()
