"""Host-side regression checks, independent of JAX and any GPU installation."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_v2_suite import arguments
from scripts.v2_results import PID_RPMS, WEIGHTS, merge_dashboard, pareto_frontier


def test_module_selection_and_sweep():
    args = arguments([])
    assert args.physics_ab and args.scenarios and args.sac and args.pareto
    assert args.eval_episodes == 128
    args = arguments(['--pareto', '--sac'])
    assert args.pareto and args.sac and not args.scenarios and not args.physics_ab
    assert WEIGHTS == (.005, .02, .06, .15, .35, .70, 1.2)
    assert PID_RPMS == (350, 400, 450, 500, 550, 600)


def test_nondominated_successes_exclude_early_crashes():
    points = [dict(label=name, success_rate=s, mean_time_s=t, mean_total_rpm_sq=e)
              for name, s, t, e in [('crash', .5, 1, 1), ('fast', 1., 3, 9),
                                    ('slow', 1., 6, 5), ('waste', 1., 6, 6),
                                    ('dominated', 1., 4, 9), ('medium', 1., 5, 7)]]
    assert pareto_frontier(points) == ['fast', 'medium', 'slow']
    assert pareto_frontier(points[:1]) == []


def test_incremental_atomic_dashboard_merge(tmp_path):
    path = tmp_path / 'dashboard_data.json'
    legacy = dict(scenarios={k: {'v1': True} for k in
                             ('steady_karman', 'no_current', 'domain_rand', 'unsteady_karman')},
                  benchmarks={'jax': {'gpu': [1, 16, 64, 256, 512, 1024, 2048, 4096]}},
                  ablations={'test': [1, 2]}, custom='保留')
    path.write_text(json.dumps(legacy), encoding='utf-8')
    merge_dashboard(path, {'scenarios': {'physics_v2_fossen': {'pid': {}}}})
    merge_dashboard(path, {'pareto': {'frontier': []}, 'sac_showdown': {'steady_karman': {}}})
    merge_dashboard(path, {'sac_showdown': {'physics_v2_fossen': {}}})
    data = json.loads(path.read_text(encoding='utf-8'))
    for k, v in legacy.items():
        if k != 'scenarios':
            assert data[k] == v
    assert legacy['scenarios'].items() <= data['scenarios'].items()
    assert 'physics_v2_fossen' in data['scenarios']
    assert len(data['sac_showdown']) == 2 and data['pareto']['frontier'] == []
    previous = path.read_bytes()
    for invalid in ({'benchmarks': {}}, {'scenarios': {'steady_karman': {}}},
                    {'pareto': {'invalid': float('nan')}}):
        with pytest.raises(ValueError):
            merge_dashboard(path, invalid)
        assert path.read_bytes() == previous
