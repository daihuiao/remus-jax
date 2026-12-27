"""Host-only validation, Pareto selection and atomic dashboard writes."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

WEIGHTS = (.005, .02, .06, .15, .35, .70, 1.20)
PID_RPMS = (350, 400, 450, 500, 550, 600)
V2_SCENARIOS = ('physics_v2_matched', 'physics_v2_fossen', 'sonar_docking_3d',
                'pomdp_blind_current')


def pareto_frontier(points):
    """Minimize both costs, comparing only policies that complete every trial."""
    feasible = [p for p in points if p['success_rate'] == 1.]

    def cost(p):
        return p['mean_time_s'], p['mean_total_rpm_sq']

    def dominated(p):
        t, e = cost(p)
        return any(t2 <= t and e2 <= e and (t2 < t or e2 < e)
                   for t2, e2 in map(cost, feasible))

    return [p['label'] for p in sorted(feasible, key=cost) if not dominated(p)]


def merge_dashboard(path, updates, *, initial=None):
    """Re-read at each module boundary so separate invocations retain earlier results."""
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
    elif initial is not None:
        data = dict(initial)
    else:
        raise FileNotFoundError(path)
    for name, result in updates.items():
        if name == 'scenarios':
            if set(result).difference(V2_SCENARIOS):
                raise ValueError('Cannot replace a legacy scenario')
            data.setdefault('scenarios', {}).update(result)
        elif name in ('sac_showdown', 'v2_runs'):
            data.setdefault(name, {}).update(result)
        elif name in ('physics_comparison', 'pareto'):
            data[name] = result
        else:
            raise ValueError(f'Protected dashboard key {name}')
    # Keep the previous valid file even if serialization fails or a run is interrupted.
    out = NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            json.dump(data, out, allow_nan=False, separators=(',', ':'), ensure_ascii=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
