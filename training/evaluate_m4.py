"""Milestone 4: the one-time locked test of a run's selected checkpoint on its gate's test set (configs/m4_*.json),
against the frozen PID on the same episodes. Refuses to run twice for a run.

  .venv\\Scripts\\python.exe training\\evaluate_m4.py --run ppo_m4r_s0
  .venv\\Scripts\\python.exe training\\evaluate_m4.py --aggregate ppo_m4r_s0 ppo_m4r_s1 ppo_m4r_s2 --out runs/m4_robust_aggregate.json
"""
import argparse
import csv
import json
import sys

import numpy as np

from common import ROOT, close_pools, evaluate_parallel, load_run_policy
import gate as GT

FIELDS = ['name', 'family', 'termination', 'roll_rmse_deg', 'pitch_rmse_deg', 'peak_g', 'min_g', 'stall_s', 'outside_envelope_s',
          'min_cas_kt', 'max_cas_kt', 'max_altitude_loss_ft', 'attitude_recovery_time_s', 'strict_recovery_success',
          'return_after_event_s', 'action_total_variation', 'tv_throttle', 'tv_rudder']


def bootstrap(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    means = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def loading_kind(sc):
    if sc.event_s > 0:
        return 'payload_step'
    return 'pilot_cg' if sc.pilot_x_in is not None else 'static_payload'


def assess(run, dry_run=False):
    rd = ROOT / 'runs' / run
    which = 'validation' if dry_run else 'test'  # --dry-run: pipeline check on the validation set
    out = rd / ('dryrun_validation_m4' if dry_run else 'test_assessment_m4')
    if out.exists():
        sys.exit(f'{out} exists: the locked test is used once per run')
    cfg = json.loads((rd / 'config.json').read_text())
    summ = json.loads((rd / 'summary.json').read_text())
    GT.use(cfg['gate'])
    test = GT.scenario_set(which)
    pid = GT.pid_reference(which)
    pid_eps = json.loads(GT.PID_REF_PATH.read_text())[which]['per_episode']
    resel = rd / 'reselection.json'  # a gate amendment re-applied the selection rule before any test
    if resel.exists() and not dry_run:
        rs = json.loads(resel.read_text())
        summ = dict(summ, selected=dict(summ['selected'], timesteps=rs['selected_timesteps']), selection_status=rs['selection_status'])
        policy = load_run_policy(run, rs['checkpoint'])
    else:
        policy = load_run_policy(run)
    ms = evaluate_parallel(policy, test, processes=10)
    close_pools()
    g = GT.gate(None, ms, pid)
    res = dict(run=run, gate_version=cfg['gate'], reselected=resel.exists() and not dry_run, selected_timesteps=summ['selected']['timesteps'],
               selection_status=summ['selection_status'], test_gate=g, pid_test=pid, families={})
    for fam in pid:
        idx = [i for i, m in enumerate(ms) if m['family'] == fam]
        P, Q = [ms[i] for i in idx], [pid_eps[i] for i in idx]
        assert all(a['name'] == b['name'] for a, b in zip(P, Q))
        crit = {k: v for k, v in g['criteria'].items() if k[0] == {'nominal': 'N', 'loading': 'L', 'turbulence': 'T', 'upset': 'U'}[fam]}
        r = dict(criteria=crit, family_passed=all(crit.values()),
                 counts_as_pass=all(crit.values()) and summ['selection_status'] == 'eligible', ppo=g['families'][fam])
        if fam == 'upset':
            sp, sq = [bool(m['strict_recovery_success']) for m in P], [bool(m['strict_recovery_success']) for m in Q]
            r.update(both=sum(a and b for a, b in zip(sp, sq)), ppo_only=sum(a and not b for a, b in zip(sp, sq)),
                     pid_only=sum(b and not a for a, b in zip(sp, sq)), neither=sum(not a and not b for a, b in zip(sp, sq)),
                     ppo_peak_g_median=float(np.median([m['peak_g'] for m in P])), pid_peak_g_median=float(np.median([m['peak_g'] for m in Q])),
                     ppo_over_3p8g=sum(m['peak_g'] > 3.8 for m in P), pid_over_3p8g=sum(m['peak_g'] > 3.8 for m in Q),
                     ppo_stall_episodes=sum(m['stall_s'] > 0 for m in P), pid_stall_episodes=sum(m['stall_s'] > 0 for m in Q),
                     ppo_alt_loss_median_ft=float(np.median([m['max_altitude_loss_ft'] for m in P])),
                     pid_alt_loss_median_ft=float(np.median([m['max_altitude_loss_ft'] for m in Q])),
                     ppo_recovery_median_s=float(np.median([m['attitude_recovery_time_s'] for m in P if m['attitude_recovery_time_s'] is not None] or [np.nan])),
                     pid_recovery_median_s=float(np.median([m['attitude_recovery_time_s'] for m in Q if m['attitude_recovery_time_s'] is not None] or [np.nan])))
        else:
            for k in ('roll_rmse_deg', 'pitch_rmse_deg'):
                d = [a[k] - b[k] for a, b in zip(P, Q)]
                mean, ci = bootstrap(d)
                r[f'paired_{k}'] = dict(mean_diff=mean, ci95=ci, ppo_better=sum(x < 0 for x in d), n=len(d))
            r['pid'] = {k: pid[fam][k] for k in ('roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g', 'worst_min_g', 'min_cas_kt', 'max_cas_kt', 'tv_throttle')}
            groups = {}
            for i, a, b in zip(idx, P, Q):
                key = f"severity_{test[i].turbulence_severity}" if fam == 'turbulence' else loading_kind(test[i])
                groups.setdefault(key, []).append((a, b))
            r['by_group'] = {k: dict(n=len(v), ppo_bank=float(np.mean([a['roll_rmse_deg'] for a, _ in v])),
                                     pid_bank=float(np.mean([b['roll_rmse_deg'] for _, b in v])),
                                     ppo_pitch=float(np.mean([a['pitch_rmse_deg'] for a, _ in v])),
                                     pid_pitch=float(np.mean([b['pitch_rmse_deg'] for _, b in v])),
                                     ppo_min_g=float(min(a['min_g'] for a, _ in v)), pid_min_g=float(min(b['min_g'] for _, b in v)),
                                     ppo_peak_g=float(max(a['peak_g'] for a, _ in v)), pid_peak_g=float(max(b['peak_g'] for _, b in v)))
                             for k, v in sorted(groups.items())}
            if fam == 'loading':
                steps = [(a, b) for i, a, b in zip(idx, P, Q) if test[i].event_s > 0]
                r['payload_step_return_s'] = dict(
                    ppo_returned=sum(a['return_after_event_s'] is not None for a, _ in steps),
                    pid_returned=sum(b['return_after_event_s'] is not None for _, b in steps), n=len(steps))
        res['families'][fam] = r
    out.mkdir(parents=True)
    (out / 'assessment.json').write_text(json.dumps(res, indent=2, default=float))
    for name, rows in (('test_ppo.csv', ms), ('test_pid.csv', pid_eps)):
        with (out / name).open('w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
    print(run, res['selection_status'], {f: (v['family_passed'], v['counts_as_pass']) for f, v in res['families'].items()})
    for f, v in res['families'].items():
        print(' ', f, {k: v[k] for k in v if k not in ('by_group', 'pid', 'criteria')})
        print('   failed criteria:', [k for k, x in v['criteria'].items() if not x])


def aggregate(runs, outp):
    agg = dict(runs=runs, families={})
    for run in runs:
        a = json.loads((ROOT / 'runs' / run / 'test_assessment_m4' / 'assessment.json').read_text())
        for fam, v in a['families'].items():
            f = agg['families'].setdefault(fam, dict(seeds_passing=0, n_seeds=0, per_seed={}))
            f['n_seeds'] += 1
            f['seeds_passing'] += int(v['counts_as_pass'])
            f['per_seed'][run] = dict(selection_status=a['selection_status'], selected=a['selected_timesteps'],
                                      family_passed_test=v['family_passed'], counts_as_pass=v['counts_as_pass'],
                                      failed=[k for k, x in v['criteria'].items() if not x], ppo=v['ppo'])
    for f in agg['families'].values():
        f['configuration_passes'] = f['seeds_passing'] == f['n_seeds']
    (ROOT / outp).write_text(json.dumps(agg, indent=2, default=float))
    print({fam: f"{f['seeds_passing']}/{f['n_seeds']}" for fam, f in agg['families'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run')
    ap.add_argument('--aggregate', nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.aggregate, a.out)
    else:
        assess(a.run, a.dry_run)
