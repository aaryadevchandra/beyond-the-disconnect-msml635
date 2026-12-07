"""Cross-seed result for one configuration, applying the multi-seed decision rule of its gate.

  .venv\\Scripts\\python.exe training\\aggregate_seeds.py --runs ppo_v4_s0 ppo_v4_s1 ppo_v4_s2 --out runs/v4_aggregate.json
"""
import argparse
import json

import numpy as np

from common import ROOT

KEYS = ['roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g', 'min_cas_kt', 'max_cas_kt', 'max_altitude_loss_ft',
        'tv_aileron', 'tv_elevator', 'tv_rudder', 'tv_throttle', 'throttle_at_limit_fraction', 'max_roll_rate_deg_s']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    per = {}
    for r in a.runs:
        asm = json.loads((ROOT / 'runs' / r / 'test_assessment' / 'assessment.json').read_text())
        gt = asm['test']['gate_criteria_on_test']
        eligible = asm.get('selection_status') == 'eligible'
        s = asm['test']['ppo']
        per[r] = dict(selected_timesteps=asm['selected_timesteps'], selection_status=asm.get('selection_status'),
                      test_gate_passed=gt['passed'], counts_as_pass=bool(eligible and gt['passed']),
                      failed_criteria=[k for k, v in gt['criteria'].items() if not v], worst_min_g=gt['worst_min_g'],
                      metrics={k: s[k] for k in KEYS}, paired_bank=asm['test']['paired_bank_rmse'],
                      paired_pitch=asm['test']['paired_pitch_rmse'])
    pid = asm['test']['pid']
    n_pass = sum(v['counts_as_pass'] for v in per.values())
    agg = {k: dict(mean=float(np.mean([v['metrics'][k] for v in per.values()])),
                   min=float(min(v['metrics'][k] for v in per.values())),
                   max=float(max(v['metrics'][k] for v in per.values())), pid=pid[k]) for k in KEYS}
    out = dict(runs=a.runs, seeds_passing=n_pass, n_seeds=len(a.runs),
               configuration_passes=n_pass == len(a.runs), per_seed=per, across_seeds=agg)
    (ROOT / a.out).write_text(json.dumps(out, indent=2))
    for r, v in per.items():
        m = v['metrics']
        print(f"{r:12s} sel {v['selected_timesteps']:>8} {v['selection_status']:24s} test {'PASS' if v['test_gate_passed'] else 'fail'}"
              f"  bank {m['roll_rmse_deg']:.2f} pitch {m['pitch_rmse_deg']:.2f}  g {v['worst_min_g']:.2f}..{m['worst_peak_g']:.2f}"
              f"  cas {m['min_cas_kt']:.1f}-{m['max_cas_kt']:.1f}  fails {v['failed_criteria']}")
    print(f"PID          bank {pid['roll_rmse_deg']:.2f} pitch {pid['pitch_rmse_deg']:.2f}  peak {pid['worst_peak_g']:.2f}  cas {pid['min_cas_kt']:.1f}-{pid['max_cas_kt']:.1f}")
    print(f"seeds passing: {n_pass}/{len(a.runs)}  configuration passes: {out['configuration_passes']}")


if __name__ == '__main__':
    main()
