"""Milestone 3 locked test (configs/m3_classical_v1.json): the frozen classical baselines, once, on the existing locked test sets,
side by side with the October PID and the PPO policies that were assessed on the same episodes.

  .venv\\Scripts\\python.exe training\\evaluate_m3.py

The PPO policies are re-run deterministically (their recorded test CSVs are checked to match exactly; nothing about their
selection changes). Writes runs/m3_test/assessment.json and per-episode CSVs; refuses to run twice.
"""
import csv
import json
import sys

import numpy as np

from common import ROOT, FixedGainPID, close_pools, evaluate_parallel, load_run_policy
import gate as GT
from beyond_disconnect.classical import ParamPID, ScriptedRecovery
from tune_m3 import SUFFIX, amended_t8

OUT = ROOT / 'runs' / 'm3_test'
TUNE = ROOT / 'runs' / 'm3_tuning'
SETS = [  # (gate whose test set is used, families, PPO runs assessed on it, recorded PPO test csv)
    ('nominal_gate_v9_reference', ['nominal'], ['ppo_v9_s0', 'ppo_v9_s1', 'ppo_v9_s2'], 'test_assessment/test_ppo.csv'),
    ('m4_upset_v1', ['upset'], ['ppo_m4u_s0', 'ppo_m4u_s1', 'ppo_m4u_s2'], 'test_assessment_m4/test_ppo.csv'),
    ('m4_robust_v2', ['loading', 'turbulence'], ['ppo_m4r2_s0', 'ppo_m4r2_s1', 'ppo_m4r2_s2'], 'test_assessment_m4/test_ppo.csv'),
]
CLASSICAL = ['october', 'pid_relaxed', 'pid_scheduled', 'scripted_recovery']
REFERENCE = 'scripted_recovery'  # the strongest classical controller: the recovery state machine around the better tracker


def classical(name):
    if name == 'october':
        return FixedGainPID()
    fr = json.loads((TUNE / (name + SUFFIX) / 'frozen.json').read_text())
    if name == 'scripted_recovery':
        return ScriptedRecovery(fr['tracker'], **fr['rec'])
    return ParamPID(**fr['params'])


def ppo_policy(run):
    rd = ROOT / 'runs' / run
    resel = rd / 'reselection.json'
    return load_run_policy(run, json.loads(resel.read_text())['checkpoint']) if resel.exists() else load_run_policy(run)


def paired(a, b, key):
    d = np.array([x[key] - y[key] for x, y in zip(a, b)])
    return dict(mean_diff=float(d.mean()), better=int((d < 0).sum()), n=len(d))


def criteria(fam, ms, ref):
    s, q = GT.family_summary(ms), GT.family_summary(ref)
    if fam == 'upset':
        return dict(U1_strict_success=s['strict_successes'] >= q['strict_successes'], U2_no_terminations=s['completed'] == s['n'],
                    U3_attainment=s['attained'] >= q['attained'])
    return amended_t8(GT._tracking_criteria({'nominal': 'G', 'loading': 'L', 'turbulence': 'T'}[fam], s, ms, q, fam), s, q)


def fam_row(ms):
    s = GT.family_summary(ms)
    keys = ['roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g', 'worst_min_g', 'min_cas_kt', 'max_cas_kt', 'action_total_variation',
            'tv_aileron', 'tv_elevator', 'tv_rudder', 'tv_throttle', 'throttle_at_limit_fraction', 'max_roll_rate_deg_s', 'completed', 'n',
            'strict_successes', 'attained', 'median_recovery_s', 'max_altitude_loss_worst_ft', 'total_stall_s', 'total_outside_envelope_s']
    return {k: s[k] for k in keys}


def main():
    if (OUT / 'assessment.json').exists():
        sys.exit(f'{OUT} exists: the Milestone 3 locked test is used once')
    for n in CLASSICAL[1:]:
        if not (TUNE / (n + SUFFIX) / 'frozen.json').exists():
            sys.exit(f'{n} is not frozen')
    OUT.mkdir(parents=True)
    res = dict(protocol='configs/m3_classical_v1.json', reference=REFERENCE, families={}, reproduction={})
    for gate, fams, runs, csv_rel in SETS:
        GT.use(gate)
        test = GT.scenario_set('test')
        ms = {c: evaluate_parallel(classical(c), test) for c in CLASSICAL}
        for r in runs:
            ms[r] = evaluate_parallel(ppo_policy(r), test)
            rec = list(csv.DictReader(open(ROOT / 'runs' / r / csv_rel)))
            recp = list(csv.DictReader(open(ROOT / 'runs' / r / csv_rel.replace('test_ppo', 'test_pid'))))
            res['reproduction'][r] = dict(
                ppo_max_abs_diff_roll_rmse=float(max(abs(float(x['roll_rmse_deg']) - m['roll_rmse_deg']) for x, m in zip(rec, ms[r]))),
                pid_max_abs_diff_roll_rmse=float(max(abs(float(x['roll_rmse_deg']) - m['roll_rmse_deg']) for x, m in zip(recp, ms['october']))),
                n=len(rec))
        for fam in fams:
            idx = [i for i, sc in enumerate(test) if (sc.family or 'nominal') == fam]
            F = {k: [{kk: vv for kk, vv in v[i].items() if kk != 'reward_terms'} for i in idx] for k, v in ms.items()}
            out = dict(set=f'{gate} test', n=len(idx), controllers={}, ppo={})
            for c in CLASSICAL:
                out['controllers'][c] = dict(summary=fam_row(F[c]),
                                             criteria_vs_october=criteria(fam, F[c], F['october']),
                                             paired_bank_vs_october=paired(F[c], F['october'], 'roll_rmse_deg'),
                                             paired_pitch_vs_october=paired(F[c], F['october'], 'pitch_rmse_deg'))
            for r in runs:
                cv = criteria(fam, F[r], F[REFERENCE])
                out['ppo'][r] = dict(summary=fam_row(F[r]), criteria_vs_october=criteria(fam, F[r], F['october']),
                                     criteria_vs_reference=cv, fails_vs_reference=[k for k, v in cv.items() if not v],
                                     paired_bank_vs_reference=paired(F[r], F[REFERENCE], 'roll_rmse_deg'),
                                     paired_pitch_vs_reference=paired(F[r], F[REFERENCE], 'pitch_rmse_deg'))
            res['families'][fam] = out
            keys = ['name', 'family', 'termination', 'roll_rmse_deg', 'pitch_rmse_deg', 'peak_g', 'min_g', 'stall_s', 'outside_envelope_s',
                    'min_cas_kt', 'max_cas_kt', 'action_total_variation', 'tv_throttle', 'throttle_at_limit_fraction',
                    'attitude_recovery_time_s', 'strict_recovery_success', 'max_altitude_loss_ft']
            with open(OUT / f'test_{fam}.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['controller'] + keys)
                for k, v in F.items():
                    for m in v:
                        w.writerow([k] + [m.get(x) for x in keys])
    close_pools()
    (OUT / 'assessment.json').write_text(json.dumps(res, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    print('reproduction', json.dumps(res['reproduction']))
    for fam, out in res['families'].items():
        print(f'\n== {fam} ({out["set"]}, {out["n"]} episodes)')
        for k, v in list(out['controllers'].items()) + list(out['ppo'].items()):
            s = v['summary']
            extra = f" strict {s['strict_successes']}/{s['n']} median {s['median_recovery_s']}" if fam == 'upset' else ''
            fails = [c for c, ok in v['criteria_vs_october'].items() if not ok]
            print(f"{k:18s} bank {s['roll_rmse_deg']:.2f} pitch {s['pitch_rmse_deg']:.2f} g {s['worst_min_g']:.2f}-{s['worst_peak_g']:.2f} "
                  f"cas {s['min_cas_kt']:.1f}-{s['max_cas_kt']:.1f} TV {s['action_total_variation']:.1f} thrTV {s['tv_throttle']:.2f} "
                  f"lim {s['throttle_at_limit_fraction']:.3f}{extra} | fails vs October {fails}"
                  + (f" | vs reference {v['fails_vs_reference']} bank {v['paired_bank_vs_reference']['mean_diff']:+.2f} "
                     f"({v['paired_bank_vs_reference']['better']}) pitch {v['paired_pitch_vs_reference']['mean_diff']:+.2f} "
                     f"({v['paired_pitch_vs_reference']['better']})" if 'fails_vs_reference' in v else ''))


if __name__ == '__main__':
    main()
