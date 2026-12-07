"""Milestone 3 tuning of the classical baselines, exactly as declared in configs/m3_classical_v1.json.

  .venv\\Scripts\\python.exe training\\tune_m3.py --controller pid_relaxed
  .venv\\Scripts\\python.exe training\\tune_m3.py --controller pid_scheduled      (needs pid_relaxed frozen)
  .venv\\Scripts\\python.exe training\\tune_m3.py --controller scripted_recovery  (needs both frozen)

Every trial goes to runs/m3_tuning/<controller>/trials.jsonl; the selection to frozen.json. A controller that is already frozen
is never re-tuned. Only tuning and validation sets are used here; the locked test sets are used by evaluate_m3.py.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from common import ROOT, evaluate
import gate as GT

CFG = json.loads((ROOT / 'configs' / 'm3_classical_v1.json').read_text(encoding='utf-8'))
TRACK_FAMS = ('nominal', 'loading', 'turbulence')
OUT = ROOT / 'runs' / 'm3_tuning'
SUFFIX = '_a2'  # amendment 2 (relative T8 in turbulence); the first, failed pid_relaxed search is kept without suffix


def amended_t8(crit, s, q):
    """Amendment 2: turbulence T8 at-limit fraction <= max(1 %, October's on the same episodes); variation part unchanged."""
    if 'T8_throttle' in crit:
        crit['T8_throttle'] = bool(s['tv_throttle'] <= 2 * q['tv_throttle']
                                   and s['throttle_at_limit_fraction'] <= max(0.01, q['throttle_at_limit_fraction']))
    return crit


def make_set(which, fam):
    from beyond_disconnect.scenarios import FAMILY_SAMPLERS
    spec = CFG[f'{which}_sets'][fam]
    rng = np.random.default_rng(spec['rng_seed'])
    smp = FAMILY_SAMPLERS[fam]()
    return [replace(smp(rng), name=f'm3_{which}_{fam}_{i:03d}') for i in range(spec['episodes'])]


def build(spec):
    from beyond_disconnect.controllers import FixedGainPID
    from beyond_disconnect.classical import ParamPID, ScriptedRecovery
    if spec['kind'] == 'october':
        return FixedGainPID()
    if spec['kind'] == 'param':
        return ParamPID(**spec['params'])
    return ScriptedRecovery(spec['tracker'], **spec['rec'])


def run_job(args):
    spec, sc = args
    pol = build(spec)
    m = evaluate(pol, [sc])[0]
    m.pop('reward_terms', None)
    m['m3_triggers'] = int(getattr(pol, 'n_recoveries', 0))
    return m


class Runner:
    def __init__(self, processes=11):
        self.pool = get_context('spawn').Pool(processes)

    def run(self, specs, scenarios):
        jobs = [(s, sc) for s in specs for sc in scenarios]
        res = self.pool.map(run_job, jobs, chunksize=4)
        n = len(scenarios)
        return [res[i * n:(i + 1) * n] for i in range(len(specs))]

    def run_sets(self, specs, sets):
        """sets: {fam: scenarios}; returns per spec {fam: metrics list}."""
        fams = list(sets)
        allsc = [sc for f in fams for sc in sets[f]]
        per = self.run(specs, allsc)
        out = []
        for ms in per:
            d, k = {}, 0
            for f in fams:
                d[f] = ms[k:k + len(sets[f])]
                k += len(sets[f])
            out.append(d)
        return out


def assess_tracking(ms, ref):
    """Feasibility (criteria + margins against the October PID on the same episodes) and score."""
    crit, margin, fam_out, score = {}, True, {}, []
    for fam in TRACK_FAMS:
        s, q = GT.family_summary(ms[fam]), GT.family_summary(ref[fam])
        crit.update(amended_t8(GT._tracking_criteria({'nominal': 'N', 'loading': 'L', 'turbulence': 'T'}[fam], s, ms[fam], q, fam), s, q))
        if fam == 'turbulence':
            t5 = max(3.8, q['worst_peak_g'] + 0.2)
            v_lo, v_hi = min(85.0, q['min_cas_kt'] - 2), max(115.0, q['max_cas_kt'] + 2)
            ok = s['worst_peak_g'] <= t5 - 0.1 and all(v_lo + 2 <= m['min_cas_kt'] and m['max_cas_kt'] <= v_hi - 2 for m in ms[fam])
        else:
            ok = s['worst_min_g'] >= 0.35 and all(91 <= m['min_cas_kt'] and m['max_cas_kt'] <= 109 for m in ms[fam])
        margin &= bool(ok)
        score.append(s['roll_rmse_deg'] + 2 * s['pitch_rmse_deg'])
        fam_out[fam] = {k: s[k] for k in ('roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g', 'worst_min_g', 'min_cas_kt', 'max_cas_kt',
                                          'action_total_variation', 'tv_throttle', 'throttle_at_limit_fraction', 'completed', 'n')}
    fails = [k for k, v in crit.items() if not v]
    return dict(feasible=not fails and margin, fails=fails, margin_ok=margin, score=float(np.mean(score)), families=fam_out)


def assess_upset(ms):
    rec = [m['attitude_recovery_time_s'] for m in ms if m['attitude_recovery_time_s'] is not None]
    return dict(strict=int(sum(bool(m['strict_recovery_success']) for m in ms)), n=len(ms),
                completed=int(sum(m['termination'] == 'completed' for m in ms)),
                median_recovery_s=float(np.median(rec)) if rec else 60.0, worst_peak_g=float(max(m['peak_g'] for m in ms)),
                stall_s=float(sum(m['stall_s'] for m in ms)))


def upset_key(a):
    return (-a['strict'], a['median_recovery_s'], a['worst_peak_g'])


RANGES = CFG['search']['ranges_pid']
REC_RANGES = CFG['search']['ranges_recovery']


def draw(rng, lo, hi, log=False):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi)))) if log else float(rng.uniform(lo, hi))


def random_pid(rng):
    p = {}
    for k, r in RANGES.items():
        if isinstance(r[0], str):  # optional feature
            p[k] = 0.0 if rng.random() < 0.5 else draw(rng, r[1], r[2])
        else:
            p[k] = draw(rng, r[0], r[1], len(r) > 2)
    return p


def clip_to(k, v, ranges):
    r = ranges[k]
    lo, hi = (r[1], r[2]) if isinstance(r[0], str) else (r[0], r[1])
    return float(min(hi, max(lo, v)))


def perturb_pid(rng, base, sigma, ranges=RANGES, flip=0.1):
    p = dict(base)
    for k, r in ranges.items():
        if isinstance(r[0], str):
            if rng.random() < flip:
                p[k] = 0.0 if p[k] else draw(rng, r[1], r[2])
            elif p[k]:
                p[k] = clip_to(k, p[k] * math.exp(rng.normal(0, sigma)), ranges)
        elif r[0] == 0.0 and p[k] == 0.0:
            p[k] = clip_to(k, abs(rng.normal(0, sigma)) * r[1] * 0.2, ranges)
        else:
            p[k] = clip_to(k, p[k] * math.exp(rng.normal(0, sigma)), ranges)
    return p


def log_trial(f, rec):
    f.write(json.dumps(rec) + '\n')
    f.flush()


def tune_tracking(name, runner):
    out = OUT / (name + SUFFIX)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'frozen.json').exists() or (out / 'trials.jsonl').exists():
        sys.exit(f'{out} already has a search; it is never re-tuned or overwritten')
    tun = {f: make_set('tuning', f) for f in TRACK_FAMS}
    val = {f: make_set('validation', f) for f in TRACK_FAMS}
    ref_t = runner.run_sets([{'kind': 'october'}], tun)[0]
    ref_v = runner.run_sets([{'kind': 'october'}], val)[0]
    rng = np.random.default_rng({'pid_relaxed': 3001, 'pid_scheduled': 3002}[name])
    f = open(out / 'trials.jsonl', 'w')
    records, t0 = [], time.time()

    def evaluate_batch(params_list, stage):
        specs = [{'kind': 'param', 'params': p} for p in params_list]
        for p, ms in zip(params_list, runner.run_sets(specs, tun)):
            a = assess_tracking(ms, ref_t)
            rec = dict(i=len(records), stage=stage, params=p, **a)
            records.append(rec)
            log_trial(f, rec)
        best = sorted([r for r in records if r['feasible']], key=lambda r: r['score'])
        print(f'[{name}] {stage}: {len(records)} trials, {len(best)} feasible, best score '
              f'{best[0]["score"] if best else None}, {time.time() - t0:.0f}s', flush=True)
        return best

    if name == 'pid_relaxed':
        from beyond_disconnect.classical import OCTOBER
        october = {k: float(OCTOBER[k]) for k in RANGES}  # amendment 1: the October parameters as candidate 0
        for b in range(6):
            best = evaluate_batch(([october] if b == 0 else []) + [random_pid(rng) for _ in range(50)], 'stage1')
        top = best[:5]
        if not top:
            top = sorted(records, key=lambda r: (len(r['fails']), r['score']))[:5]
            print('no feasible stage-1 candidate; stage 2 starts from the 5 with fewest failures', flush=True)
        for b in range(6):
            best = evaluate_batch([perturb_pid(rng, top[int(rng.integers(len(top)))]['params'], 0.15) for _ in range(50)], 'stage2')
    else:
        base = json.loads((OUT / ('pid_relaxed' + SUFFIX) / 'frozen.json').read_text())['params']
        cands = [dict(base, sched_n=0.0, k_load=0.0)]
        while len(cands) < 200:
            p = perturb_pid(rng, base, 0.1, flip=0.0)
            p.update(sched_n=float(rng.uniform(0, 2)), k_load=float(rng.uniform(-3, 3)))
            cands.append(p)
        for b in range(4):
            best = evaluate_batch(cands[b * 50:(b + 1) * 50], 'schedule')
    best = sorted([r for r in records if r['feasible']], key=lambda r: r['score'])[:10]
    vrecs = []
    if best:
        for r, ms in zip(best, runner.run_sets([{'kind': 'param', 'params': r['params']} for r in best], val)):
            a = assess_tracking(ms, ref_v)
            vr = dict(trial=r['i'], tuning_score=r['score'], **a)
            vrecs.append(vr)
            log_trial(f, dict(stage='validation', params=r['params'], **vr))
    f.close()
    ok = sorted([v for v in vrecs if v['feasible']], key=lambda v: v['score'])
    october_v = assess_tracking(ref_v, ref_v)
    summary = dict(controller=name, n_trials=len(records), n_feasible_tuning=sum(r['feasible'] for r in records),
                   validation=vrecs, october_on_validation=october_v, elapsed_s=round(time.time() - t0, 1))
    if not ok:
        summary['status'] = 'failed: no candidate feasible on validation'
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(summary['status'])
        return
    sel = ok[0]
    params = records[sel['trial']]['params']
    (out / 'summary.json').write_text(json.dumps(dict(summary, status='frozen', selected_trial=sel['trial']), indent=2))
    (out / 'frozen.json').write_text(json.dumps(dict(controller=name, params=params, trial=sel['trial'], validation=sel,
                                                     frozen=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    print(f'[{name}] frozen trial {sel["trial"]}: validation score {sel["score"]:.3f} (October {october_v["score"]:.3f})',
          json.dumps(sel['families']), flush=True)


def random_rec(rng):
    return {k: draw(rng, r[0], r[1]) for k, r in REC_RANGES.items()}


def tune_recovery(runner):
    name = 'scripted_recovery'
    out = OUT / (name + SUFFIX)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'frozen.json').exists() or (out / 'trials.jsonl').exists():
        sys.exit(f'{out} already has a search; it is never re-tuned or overwritten')
    fr = {n: json.loads((OUT / (n + SUFFIX) / 'frozen.json').read_text()) for n in ('pid_relaxed', 'pid_scheduled')
          if (OUT / (n + SUFFIX) / 'frozen.json').exists()}
    tracker_name = min(fr, key=lambda n: fr[n]['validation']['score'])
    tracker = fr[tracker_name]['params']
    tun, val = make_set('tuning', 'upset'), make_set('validation', 'upset')
    val_track = {f: make_set('validation', fam) for f, fam in ((f, f) for f in TRACK_FAMS)}
    rng = np.random.default_rng(3003)
    f = open(out / 'trials.jsonl', 'w')
    records, t0 = [], time.time()
    cands = [random_rec(rng) for _ in range(200)]
    for b in range(4):
        specs = [{'kind': 'scripted', 'tracker': tracker, 'rec': r} for r in cands[b * 50:(b + 1) * 50]]
        for r, ms in zip(cands[b * 50:(b + 1) * 50], runner.run(specs, tun)):
            rec = dict(i=len(records), stage='tuning', rec=r, **assess_upset(ms))
            records.append(rec)
            log_trial(f, rec)
        bst = min(records, key=upset_key)
        print(f'[{name}] {len(records)} trials, best {bst["strict"]}/{bst["n"]} strict, median {bst["median_recovery_s"]:.1f}s, '
              f'peak {bst["worst_peak_g"]:.2f} g, {time.time() - t0:.0f}s', flush=True)
    top = sorted(records, key=upset_key)[:5]
    vrecs = []
    for r, ms in zip(top, runner.run([{'kind': 'scripted', 'tracker': tracker, 'rec': t['rec']} for t in top], val)):
        vr = dict(trial=r['i'], **assess_upset(ms))
        vrecs.append(vr)
        log_trial(f, dict(stage='validation', rec=r['rec'], **vr))
    oct_up = assess_upset(runner.run([{'kind': 'october'}], val)[0])
    trk_up = assess_upset(runner.run([{'kind': 'param', 'params': tracker}], val)[0])
    chosen = None
    for vr in sorted(vrecs, key=upset_key):
        rp = records[vr['trial']]['rec']
        trig = runner.run_sets([{'kind': 'scripted', 'tracker': tracker, 'rec': rp}], val_track)[0]
        n_trig = sum(m['m3_triggers'] for fam in trig.values() for m in fam)
        log_trial(f, dict(stage='trigger_check', trial=vr['trial'], triggers_on_tracking_validation=n_trig))
        if n_trig == 0:
            chosen = vr
            break
    f.close()
    summary = dict(controller=name, tracker=tracker_name, n_trials=len(records), validation=vrecs,
                   october_on_upset_validation=oct_up, tracker_on_upset_validation=trk_up, elapsed_s=round(time.time() - t0, 1))
    if chosen is None:
        summary['status'] = 'failed: every validation candidate triggered on a tracking episode'
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(summary['status'])
        return
    (out / 'summary.json').write_text(json.dumps(dict(summary, status='frozen', selected_trial=chosen['trial']), indent=2))
    (out / 'frozen.json').write_text(json.dumps(dict(controller=name, tracker_name=tracker_name, tracker=tracker,
                                                     rec=records[chosen['trial']]['rec'], trial=chosen['trial'], validation=chosen,
                                                     frozen=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    print(f'[{name}] frozen trial {chosen["trial"]}: validation {chosen["strict"]}/{chosen["n"]} strict '
          f'(October {oct_up["strict"]}, tracker {trk_up["strict"]}), median {chosen["median_recovery_s"]:.1f}s, '
          f'peak {chosen["worst_peak_g"]:.2f} g', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controller', required=True, choices=['pid_relaxed', 'pid_scheduled', 'scripted_recovery'])
    a = ap.parse_args()
    GT.use('m4_robust_v3')  # loads turbulence_T5_T6_relative (the criteria definitions used by PPO in M4)
    runner = Runner()
    try:
        if a.controller == 'scripted_recovery':
            tune_recovery(runner)
        else:
            tune_tracking(a.controller, runner)
    finally:
        runner.pool.close()


if __name__ == '__main__':
    main()
