"""Milestone 1 regression: reproduce every recorded PID result through the shared Gymnasium environment.

ACCEPTANCE RULE (declared before the first full run, November 26, 2026):
  * Every numeric cell of every recorded metrics row and trajectory row must match within an absolute
    tolerance of 1e-9; every non-numeric cell (names, termination, booleans, blanks) must match exactly;
    row counts must match. Because the env replays the original arithmetic, bit-exact equality is
    expected and is reported separately; any non-exact cell is listed.
  * The 18 recorded tuning scores and the selected gains must reproduce under the same rule.
  * Case generators re-seeded with 20261026 / 20261027 must regenerate the recorded case lists exactly.
  * The seeded repeat checks of the original runners (combined_steps repeat; last turbulence case) must hold.

Reads outputs/ (evidence) only; writes to verification/pid_reproduction/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import jsbsim  # noqa: E402
import numpy as np  # noqa: E402

from beyond_disconnect import evaluation as E  # noqa: E402
from beyond_disconnect import scenarios as SC  # noqa: E402
from beyond_disconnect.controllers import FixedGainPID  # noqa: E402
from beyond_disconnect.env import C172AttitudeEnv, run_episode  # noqa: E402
from beyond_disconnect.scenarios import Scenario  # noqa: E402

EVID = ROOT / 'outputs'
OUT = ROOT / 'verification' / 'pid_reproduction'
TOL = 1e-9


class Tally:
    def __init__(self):
        self.cells = self.exact = self.within = 0
        self.max_abs = 0.0
        self.failures = []

    def cell(self, where, ref: str, new):
        self.cells += 1
        if ref == '' or ref in ('True', 'False') or not _isnum(ref):
            newtxt = '' if new is None else str(new)
            ok = newtxt == ref
            if ok:
                self.exact += 1; self.within += 1
            else:
                self.failures.append((where, ref, newtxt))
            return
        r, n = float(ref), float(new)
        d = abs(r - n) if np.isfinite(r) or np.isfinite(n) else 0.0
        self.max_abs = max(self.max_abs, d)
        if r == n:
            self.exact += 1; self.within += 1
        elif d <= TOL:
            self.within += 1; self.failures.append((where, ref, repr(n), 'within_tol'))
        else:
            self.failures.append((where, ref, repr(n)))

    @property
    def passed(self):
        return self.within == self.cells and not any(len(f) == 3 for f in self.failures)

    def summary(self):
        return dict(cells=self.cells, exact=self.exact, within_tolerance=self.within, max_abs_diff=self.max_abs,
                    passed=self.passed, non_exact=[list(map(str, f)) for f in self.failures[:50]])


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_csv(path):
    with open(path, newline='') as h:
        r = csv.reader(h)
        header = next(r)
        return header, list(r)


def compare_rows(t: Tally, label, ref_rows, new_rows):
    if len(ref_rows) != len(new_rows):
        t.cells += 1
        t.failures.append((label, f'{len(ref_rows)} rows', f'{len(new_rows)} rows'))
        return
    for k, (a, b) in enumerate(zip(ref_rows, new_rows)):
        if len(a) != len(b):
            t.cells += 1; t.failures.append((f'{label}[{k}]', f'{len(a)} cols', f'{len(b)} cols')); continue
        for j, (x, y) in enumerate(zip(a, b)):
            t.cell(f'{label}[{k}][{j}]', x, y)


def compare_metrics(t: Tally, label, ref: dict, new: dict):
    if list(ref) != list(new):
        t.cells += 1; t.failures.append((label, 'fields ' + ','.join(ref), 'fields ' + ','.join(new))); return
    for k in ref:
        t.cell(f'{label}.{k}', ref[k], new[k])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = dict(date='2026-11-26', jsbsim_version=jsbsim.__version__, numpy_version=np.__version__,
                  python=sys.version.split()[0], tolerance_abs=TOL)
    base_cfg = json.loads((EVID / 'pid_baseline/configuration.json').read_text())
    rob_cfg = json.loads((EVID / 'pid_robustness/configuration.json').read_text())

    # ---- D. case generation
    gen_cmds = {k: [list(x) for x in v] for k, v in SC.generate_baseline_commands().items()}
    gen_cases = json.loads(json.dumps(SC.generate_robustness_cases()))
    report['case_generation'] = dict(baseline_commands_match=gen_cmds == base_cfg['commands'],
                                     robustness_cases_match=gen_cases == rob_cfg['cases'],
                                     n_baseline=len(gen_cmds), n_robustness=len(gen_cases))

    # nominal-baseline runner stopped below 100 ft AGL; keep that rule for its regression
    env_b = C172AttitudeEnv(action_mode='absolute', record=True, terminate_below_agl_ft=100)
    env_r = C172AttitudeEnv(action_mode='absolute', record=True)

    # ---- A. tuning grid
    tt = Tally()
    trials = []
    for g, rec in zip(SC.BASELINE_GAIN_GRID, base_cfg['tuning_trials']):
        mm = [E.baseline_metrics(run_episode(env_b, FixedGainPID(gains=g),
                                             Scenario(name='tune', family='nominal', commands=c)), 'tune')
              for c in SC.BASELINE_TUNING_COMMANDS]
        score = E.baseline_tuning_score(mm)
        trials.append(dict(gains=g, score=score))
        tt.cell(f'gains{g}', json.dumps(list(rec['gains'])), json.dumps(list(g)))
        tt.cell(f'score{g}', repr(rec['score']), score)
    best = min(trials, key=lambda z: z['score'])['gains']
    tt.cell('selected_gains', json.dumps(base_cfg['gains']), json.dumps(list(best)))
    report['tuning'] = dict(episodes=2 * len(trials), selected=list(best), **tt.summary())

    # ---- B. nominal evaluation (24 controlled + open-loop trim) and deterministic repeat
    tb = Tally()
    _, ref_metrics = read_csv(EVID / 'pid_baseline/metrics.csv')
    header = next(csv.reader(open(EVID / 'pid_baseline/metrics.csv')))
    ref_by_name = {r[0]: dict(zip(header, r)) for r in ref_metrics}
    new_metrics = []
    cases = SC.baseline_regression_cases()
    runs = [(n, sc, False) for n, sc in cases.items()] + [('open_loop_trim', Scenario(name='open_loop_trim', family='nominal'), True)]
    for name, sc, frozen in runs:
        log = run_episode(env_b, FixedGainPID(frozen=frozen), sc)
        m = E.baseline_metrics(log, name)
        new_metrics.append(m)
        compare_metrics(tb, f'metrics:{name}', ref_by_name[name], {k: m[k] for k in header})
        hdr, ref_rows = read_csv(EVID / f'pid_baseline/{name}.csv')
        assert hdr == E.BASELINE_ROW_FIELDS, hdr
        compare_rows(tb, f'{name}.csv', ref_rows, E.baseline_rows(log))
    rep = E.baseline_metrics(run_episode(env_b, FixedGainPID(), cases['combined_steps']), 'repeat')
    report['nominal'] = dict(episodes=len(runs), trajectory_files=len(runs),
                             deterministic_repeat_exact=rep['roll_rmse_deg'] == new_metrics[3]['roll_rmse_deg'] and
                             {k: v for k, v in rep.items() if k != 'name'} == {k: v for k, v in new_metrics[3].items() if k != 'name'},
                             **tb.summary())
    _write_metrics(OUT / 'baseline_metrics_env.csv', new_metrics)

    # ---- C. 270 off-nominal cases and the seeded repeat
    tr = Tally()
    header = next(csv.reader(open(EVID / 'pid_robustness/metrics.csv')))
    _, ref_rows_all = read_csv(EVID / 'pid_robustness/metrics.csv')
    ref_by_name = {r[0]: dict(zip(header, r)) for r in ref_rows_all}
    new_metrics = []
    rcases = SC.robustness_regression_cases()
    for sc in rcases:
        log = run_episode(env_r, FixedGainPID(), sc)
        m = E.robustness_metrics(log)
        new_metrics.append(m)
        compare_metrics(tr, f'metrics:{sc.name}', ref_by_name[sc.name], {k: m[k] for k in header})
        hdr, ref_rows = read_csv(EVID / f'pid_robustness/{sc.name}.csv')
        assert hdr == E.ROBUSTNESS_ROW_FIELDS, hdr
        compare_rows(tr, f'{sc.name}.csv', ref_rows, E.robustness_rows(log))
    rep = E.robustness_metrics(run_episode(env_r, FixedGainPID(), rcases[-1]))
    fam = {}
    for m in new_metrics:
        fam[m['family']] = fam.get(m['family'], 0) + 1
    report['robustness'] = dict(episodes=len(rcases), by_family=fam, trajectory_files=len(rcases),
                                seeded_repeat_exact=rep == new_metrics[-1],
                                upset_strict_successes=sum(m['strict_recovery_success'] is True for m in new_metrics),
                                upset_attitude_dwell_attained=sum(m['family'] == 'upset' and m['attitude_recovery_time_s'] is not None
                                                                  for m in new_metrics),
                                **tr.summary())
    _write_metrics(OUT / 'robustness_metrics_env.csv', new_metrics)

    report['all_passed'] = bool(report['case_generation']['baseline_commands_match'] and report['case_generation']['robustness_cases_match']
                                and report['tuning']['passed'] and report['nominal']['passed'] and report['nominal']['deterministic_repeat_exact']
                                and report['robustness']['passed'] and report['robustness']['seeded_repeat_exact'])
    report['elapsed_s'] = round(time.time() - t0, 1)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'non_exact'})
                      for k, v in report.items()}, indent=2))
    return 0 if report['all_passed'] else 1


def _write_metrics(path, rows):
    with path.open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    raise SystemExit(main())
