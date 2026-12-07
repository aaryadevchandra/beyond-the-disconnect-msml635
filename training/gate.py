"""Validation/test scenario sets and the predeclared nominal gates (configs/nominal_gate_*.json).

`use(version)` selects the active gate; v1 is the default so the first pilot's pipeline is unchanged.
"""
import json
from dataclasses import replace

import numpy as np

from common import ROOT, FixedGainPID, evaluate, summarize
from beyond_disconnect.scenarios import FAMILY_SAMPLERS, NominalCommandSampler

GATE = None
PID_REF_PATH = None


def use(version='nominal_gate_v1'):
    global GATE, PID_REF_PATH
    GATE = json.loads((ROOT / 'configs' / f'{version}.json').read_text())
    # v1 keeps its original cache file name
    PID_REF_PATH = ROOT / 'runs' / ('pid_reference_nominal_v1.json' if version == 'nominal_gate_v1' else f'pid_reference_{version}.json')
    return GATE


use()


def scenario_set(which):
    spec = GATE[f'{which}_set']
    if 'families' in spec:  # Milestone 4 gates: one seeded set per family, in declared order
        out = []
        for fam, fs in spec['families'].items():
            rng = np.random.default_rng(fs['rng_seed'])
            smp = FAMILY_SAMPLERS[fam]()
            out += [replace(smp(rng), name=f'{which}_{fam}_{i:03d}') for i in range(fs['episodes'])]
        return out
    rng = np.random.default_rng(spec['rng_seed'])
    sampler = NominalCommandSampler()
    return [replace(sampler(rng), name=f'{which}_{i:02d}') for i in range(spec['episodes'])]


def reference_controller():
    """The gate's reference: the October PID, or (m4_upset_v2) the frozen Milestone 3 scripted recovery."""
    if GATE.get('reference_policy') == 'scripted_recovery_a2':
        from beyond_disconnect.classical import ScriptedRecovery
        fr = json.loads((ROOT / 'runs' / 'm3_tuning' / 'scripted_recovery_a2' / 'frozen.json').read_text())
        return ScriptedRecovery(fr['tracker'], **fr['rec'])
    return FixedGainPID()


def pid_reference(which):
    """PID summary on a set (frozen classical controller; computed once and cached per gate version)."""
    ref = json.loads(PID_REF_PATH.read_text()) if PID_REF_PATH.exists() else {}
    if which not in ref and 'families' in GATE[f'{which}_set']:
        from common import evaluate_parallel
        ms = evaluate_parallel(reference_controller(), scenario_set(which), processes=10)
        ref[which] = dict(families={f: family_summary([m for m in ms if m['family'] == f]) for f in GATE[f'{which}_set']['families']},
                          per_episode=[{k: v for k, v in m.items() if k != 'reward_terms'} for m in ms])
        PID_REF_PATH.parent.mkdir(parents=True, exist_ok=True)
        PID_REF_PATH.write_text(json.dumps(ref, indent=2))
    if 'families' in ref.get(which, {}):
        return ref[which]['families']
    if which not in ref:
        ms = evaluate(FixedGainPID(), scenario_set(which))
        ref[which] = dict(rng_seed=GATE[f'{which}_set']['rng_seed'], summary=summarize(ms),
                          per_episode=[{k: v for k, v in m.items() if k != 'reward_terms'} for m in ms])
        PID_REF_PATH.parent.mkdir(parents=True, exist_ok=True)
        PID_REF_PATH.write_text(json.dumps(ref, indent=2))
    return ref[which]['summary']


def family_summary(ms):
    s = summarize(ms)
    s.update(worst_min_g=float(min(m['min_g'] for m in ms)),
             strict_successes=int(sum(bool(m['strict_recovery_success']) for m in ms if m['family'] == 'upset')),
             attained=int(sum(m['attitude_recovery_time_s'] is not None for m in ms)),
             median_recovery_s=float(np.median([m['attitude_recovery_time_s'] for m in ms if m['attitude_recovery_time_s'] is not None]))
             if any(m['attitude_recovery_time_s'] is not None for m in ms) else None,
             max_altitude_loss_worst_ft=float(max(m['max_altitude_loss_ft'] for m in ms)))
    return s


def _tracking_criteria(p, s, ms, q, kind):
    """Loading: the nominal G1-G10. Turbulence: the same, but G9/G10 widened to the PID's own range when the PID exceeds them."""
    tv = lambda x: x['tv_aileron'] + x['tv_elevator'] + x['tv_rudder'] + x['tv_throttle']  # noqa: E731
    lo_g, hi_g, lo_v, hi_v = 0.3, 2.0, 90.0, 110.0
    pk, v_lo, v_hi = 3.8, 85.0, 115.0
    if kind == 'turbulence' and GATE.get('turbulence_T5_T6_relative'):  # m4_robust_v1 amendment 2
        pk = max(3.8, q['worst_peak_g'] + 0.2)
        v_lo, v_hi = min(85.0, q['min_cas_kt'] - 2), max(115.0, q['max_cas_kt'] + 2)
    if kind == 'turbulence':
        lo_g, hi_g = min(0.3, q['worst_min_g'] - 0.1), max(2.0, q['worst_peak_g'] + 0.2)
        lo_v, hi_v = min(90.0, q['min_cas_kt'] - 2), max(110.0, q['max_cas_kt'] + 2)
    return {f'{p}1_bank_rmse': s['roll_rmse_deg'] <= 1.25 * q['roll_rmse_deg'],
            f'{p}2_pitch_rmse': s['pitch_rmse_deg'] <= 1.25 * q['pitch_rmse_deg'],
            f'{p}3_no_terminations': s['completed'] == s['n'],
            f'{p}4_stall': s['total_stall_s'] <= q['total_stall_s'],
            f'{p}5_load_and_envelope': s['worst_peak_g'] <= pk and s['total_outside_envelope_s'] <= q['total_outside_envelope_s'],
            f'{p}6_speed': all(v_lo <= m['min_cas_kt'] and m['max_cas_kt'] <= v_hi for m in ms),
            f'{p}7_total_effort': tv(s) <= 1.5 * tv(q),
            f'{p}8_throttle': s['tv_throttle'] <= 2 * q['tv_throttle'] and s['throttle_at_limit_fraction'] <= 0.01,
            f'{p}9_load_band': s['worst_peak_g'] <= hi_g and s['worst_min_g'] >= lo_g,
            f'{p}10_speed_band': all(lo_v <= m['min_cas_kt'] and m['max_cas_kt'] <= hi_v for m in ms)}


def gate_m4(ms, pid):
    """Milestone 4 criteria per family against the PID on the same instances (configs/m4_*.json)."""
    crit, fams, score = {}, {}, []
    for fam, q in pid.items():
        mf = [m for m in ms if m['family'] == fam]
        s = family_summary(mf)
        fams[fam] = {k: s[k] for k in ('n', 'completed', 'roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g', 'worst_min_g', 'min_cas_kt',
                                        'max_cas_kt', 'tv_throttle', 'strict_successes', 'attained', 'median_recovery_s')}
        if fam == 'upset':
            crit.update(U1_strict_success=s['strict_successes'] >= q['strict_successes'],
                        U2_no_terminations=s['completed'] == s['n'],
                        U3_attainment=s['attained'] >= q['attained'])
            if GATE.get('upset_win'):  # m4_upset_v2: faster median recovery or lower attitude error than the reference
                crit.update(U4_better=bool((s['median_recovery_s'] or 60) < (q['median_recovery_s'] or 60)
                                           or s['roll_rmse_deg'] + 2 * s['pitch_rmse_deg'] < q['roll_rmse_deg'] + 2 * q['pitch_rmse_deg']))
            score.append(-s['strict_successes'] + (s['median_recovery_s'] or 60) / 1000)
        else:
            p = {'nominal': 'N', 'loading': 'L', 'turbulence': 'T'}[fam]
            crit.update(_tracking_criteria(p, s, mf, q, fam))
            if GATE.get('tracking_win'):  # m4_residual_v1: tracking score strictly below the reference's on the same episodes
                crit[f'{p}0_tracking_win'] = bool(s['roll_rmse_deg'] + 2 * s['pitch_rmse_deg']
                                                  < q['roll_rmse_deg'] + 2 * q['pitch_rmse_deg'])
            score.append(s['roll_rmse_deg'] + 2 * s['pitch_rmse_deg'])
    tracking = [k for k in crit if k[1:].startswith(('0_', '1_', '2_')) or k.startswith('U1') or k.startswith('U3')]
    margin_ok = True
    if GATE.get('m4_margin'):  # m4_robust_v2: selection margin on validation (configs/m4_robust_v2.json)
        mg = GATE['m4_margin']
        for fam, q in pid.items():
            mf = [m for m in ms if m['family'] == fam]
            if fam in ('loading', 'nominal'):  # nominal: m4_residual_v1 applies the loading margin
                margin_ok &= (min(m['min_g'] for m in mf) >= mg['loading_min_g']
                              and all(mg['loading_cas_kt'][0] <= m['min_cas_kt'] and m['max_cas_kt'] <= mg['loading_cas_kt'][1] for m in mf))
            elif fam == 'turbulence':
                margin_ok &= max(m['peak_g'] for m in mf) <= max(3.8, q['worst_peak_g'] + 0.2) - mg['turbulence_peak_g_below_T5']
                if mg.get('turbulence_cas_kt_inside_T6'):  # m4_robust_v3: every validation episode this far inside the T6 limits
                    d = mg['turbulence_cas_kt_inside_T6']
                    v_lo, v_hi = min(85.0, q['min_cas_kt'] - 2), max(115.0, q['max_cas_kt'] + 2)
                    margin_ok &= all(v_lo + d <= m['min_cas_kt'] and m['max_cas_kt'] <= v_hi - d for m in mf)
    return dict(criteria=crit, safety_ok=all(v for k, v in crit.items() if k not in tracking), margin_ok=bool(margin_ok),
                passed=all(crit.values()), worst_min_g=float(min(m['min_g'] for m in ms)),
                selection_score=float(np.mean(score)), families=fams)


def gate(summary, ms, pid):
    if GATE.get('kind', '').startswith('m4'):
        return gate_m4(ms, pid)
    g = dict(
        G1_bank_rmse=summary['roll_rmse_deg'] <= 1.25 * pid['roll_rmse_deg'],
        G2_pitch_rmse=summary['pitch_rmse_deg'] <= 1.25 * pid['pitch_rmse_deg'],
        G3_no_terminations=summary['completed'] == summary['n'],
        G4_stall=summary['total_stall_s'] <= pid['total_stall_s'],
        G5_load_and_envelope=summary['worst_peak_g'] <= 3.8 and summary['total_outside_envelope_s'] <= pid['total_outside_envelope_s'],
        G6_speed=all(85 <= m['min_cas_kt'] and m['max_cas_kt'] <= 115 for m in ms),
    )
    if 'G7_total_effort' in GATE['gate']:
        tv = lambda s: s['tv_aileron'] + s['tv_elevator'] + s['tv_rudder'] + s['tv_throttle']  # noqa: E731
        g.update(G7_total_effort=tv(summary) <= 1.5 * tv(pid),
                 G8_throttle=summary['tv_throttle'] <= 2 * pid['tv_throttle'] and summary['throttle_at_limit_fraction'] <= 0.01,
                 G9_load_ceiling=summary['worst_peak_g'] <= 2.0)
    worst_min_g = min(m['min_g'] for m in ms)
    margin_ok = True
    if 'G9_load_band' in GATE['gate']:
        del g['G9_load_ceiling']
        g.update(G9_load_band=summary['worst_peak_g'] <= 2.0 and worst_min_g >= 0.3,
                 G10_speed_band=all(90 <= m['min_cas_kt'] and m['max_cas_kt'] <= 110 for m in ms))
        margin_ok = summary['worst_peak_g'] <= 1.9 and worst_min_g >= 0.4
        if 'margin' in GATE and '91-109' in GATE['margin']:  # v4 adds an airspeed margin (amended from 92-108)
            margin_ok = margin_ok and all(91 <= m['min_cas_kt'] and m['max_cas_kt'] <= 109 for m in ms)
    safety = all(v for k, v in g.items() if k not in ('G1_bank_rmse', 'G2_pitch_rmse'))
    return dict(criteria=g, safety_ok=safety, margin_ok=margin_ok, passed=all(g.values()), worst_min_g=worst_min_g,
                selection_score=summary['roll_rmse_deg'] + 2 * summary['pitch_rmse_deg'])


def select(records):
    """Apply the active gate's checkpoint-selection rule to a run's validation records (in order).

    Returns (selected record, status). Gates v1-v3: max of (safety_ok, margin_ok, -score), first wins on ties.
    Gate v4: consecutive-evaluation eligibility (see configs/nominal_gate_v4_protocol.json).
    Gate v5: the same, with eligibility on G1-G10 instead of G3-G10.
    """
    if not records:
        return None, 'no_records'
    key = lambda r: (r['gate']['safety_ok'], r['gate'].get('margin_ok', True), -r['gate']['selection_score'])  # noqa: E731
    fallback = max(records, key=key)  # max() returns the first maximal element, like the original incremental rule
    if 'immediately preceding' not in GATE.get('checkpoint_selection', ''):
        return fallback, 'selected'
    # v4: eligibility on G3-G10 (safety_ok). v5 onward ("eligibility_criteria": "G1-G10"): on all criteria (passed).
    ok = 'passed' if GATE.get('eligibility_criteria') == 'G1-G10' else 'safety_ok'
    eligible = [r for prev, r in zip(records, records[1:])
                if r['gate'][ok] and r['gate']['margin_ok'] and prev['gate'][ok]]
    if not eligible:
        return fallback, 'no_eligible_checkpoint'
    return min(eligible, key=lambda r: r['gate']['selection_score']), 'eligible'


if __name__ == '__main__':
    import sys
    use(sys.argv[1] if len(sys.argv) > 1 else 'nominal_gate_v1')
    for w in ('validation', 'test'):
        s = pid_reference(w)
        print(GATE['version'], w, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
