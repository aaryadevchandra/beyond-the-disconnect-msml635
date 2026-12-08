"""Reproduce the final locked-test results from the shipped models, without retraining.

Re-flies the six final policies (residual PPO+PID v3, seeds 0-2; upset PPO v2, seeds 0-2) and their reference controllers
on the same locked test episodes, applies the same pre-declared gate, and compares every per-seed number and verdict with
the recorded summaries in runs/m4_residual_v3_aggregate.json and runs/m4_upset_v2_aggregate.json.

    python scripts/reproduce_results.py            # all six models (a few minutes on a multi-core CPU)
    python scripts/reproduce_results.py --runs ppo_res3_s0

Writes nothing into runs/ except the reference-controller cache (runs/pid_reference_<gate>.json, git-ignored).
On Windows with JSBSim 1.3.1 the numbers are identical; on other platforms small floating-point differences are possible,
so the exit status is 0 when every pass/fail verdict matches, and numeric deviations are printed.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))
import gate as GT  # noqa: E402
from common import close_pools, evaluate_parallel, load_run_policy  # noqa: E402

AGGREGATES = {'runs/m4_residual_v3_aggregate.json': ['ppo_res3_s0', 'ppo_res3_s1', 'ppo_res3_s2'],
              'runs/m4_upset_v2_aggregate.json': ['ppo_u2_s0', 'ppo_u2_s1', 'ppo_u2_s2']}
PREFIX = {'nominal': 'N', 'loading': 'L', 'turbulence': 'T', 'upset': 'U'}
REL_TOL = 1e-9  # recorded on Windows / JSBSim 1.3.1, where re-flights are bit-identical


def rel_diff(a, b):
    """0 for identical values; relative difference for numbers; inf for a type or None mismatch."""
    if a is None or b is None or isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        return 0.0 if a == b else math.inf
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return 0.0
    return abs(a - b) / max(1.0, abs(b))


def check_run(run, recorded):
    rd = ROOT / 'runs' / run
    cfg = json.loads((rd / 'config.json').read_text())
    summ = json.loads((rd / 'summary.json').read_text())
    GT.use(cfg['gate'])
    pid = GT.pid_reference('test')
    ms = evaluate_parallel(load_run_policy(run), GT.scenario_set('test'), processes=10)
    g = GT.gate(None, ms, pid)
    ok = True
    for fam in pid:
        crit = {k: v for k, v in g['criteria'].items() if k[0] == PREFIX[fam]}
        now = dict(selection_status=summ['selection_status'], family_passed_test=all(crit.values()),
                   counts_as_pass=all(crit.values()) and summ['selection_status'] == 'eligible',
                   failed=[k for k, x in crit.items() if not x], ppo=g['families'][fam])
        rec = recorded['families'][fam]['per_seed'][run]
        verdicts = [k for k in ('selection_status', 'family_passed_test', 'counts_as_pass', 'failed') if now[k] != rec[k]]
        numbers = {k: rel_diff(now['ppo'].get(k), rec['ppo'][k]) for k in rec['ppo']}
        worst = max(numbers.values())
        p = now['ppo']
        if verdicts:
            status = f'VERDICT DIFFERS: {verdicts}'
        elif worst <= REL_TOL:
            status = 'MATCH (identical numbers)'
        else:
            status = f'verdict MATCH, numbers differ by up to {worst:.2g} (relative; expected off Windows/JSBSim 1.3.1)'
        print(f'  {run:12s} {fam:10s} bank {p["roll_rmse_deg"]:.3f} pitch {p["pitch_rmse_deg"]:.3f} '
              f'peak {p["worst_peak_g"]:.2f} g  pass={now["counts_as_pass"]!s:5s} failed={now["failed"]}  {status}', flush=True)
        ok &= not verdicts
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', help='subset of the six final runs')
    a = ap.parse_args()
    ok = True
    for path, runs in AGGREGATES.items():
        recorded = json.loads((ROOT / path).read_text())
        for run in runs:
            if a.runs and run not in a.runs:
                continue
            ok &= check_run(run, recorded)
        if not a.runs:
            print(f'{path}: seeds passing per family (recorded) ',
                  {f: f"{v['seeds_passing']}/{v['n_seeds']}" for f, v in recorded['families'].items()})
    close_pools()
    print('ALL VERDICTS REPRODUCED' if ok else 'VERDICT DIFFERENCES FOUND (see above)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
