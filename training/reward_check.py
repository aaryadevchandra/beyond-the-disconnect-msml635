"""Test the provisional reward on known good and bad trajectories before any long training run.

Pass rule (declared before running):
  Nominal (6 recorded dev cases: roll/pitch/combined steps, heldout_00-02):
    mean return  PID > PID at half gains > trim hold > random actions, and PID > PID with action chatter.
  Upsets (upset_000-009): mean return PID (recovers) > trim hold (does not recover).
v5_load_speed_band adds (declared Nov 26, before the first v5 check run):
  - PID's v5 band and soft-load costs (load_soft + load_band + speed_band) on the 6 nominal cases <= 2% of its return;
  - on the 50-episode v4 validation set (seed 20261130; a selection set, not a test set), for the selected policies of
    runs/ppo_v4_s0 and runs/ppo_v4_s2: mean band cost (load_band + speed_band) >= 5x the PID's, and in every episode where
    that policy's minimum load is below 0.3 g or its CAS leaves 90-110 kt, its v5 return is below the PID's return on the
    same episode (a gate violation must outweigh the tracking advantage);
  - the upset ordering is reported but not required (nominal-only preset, as for v3).
v6_balanced: the same checks as v5 (on the same v4 validation set), plus (declared Nov 26, before the first v6 check run):
  - on that set, the mean v6 return of the v5 seed-0 and seed-1 selected policies (which bank about a quarter of the command)
    is below the PID's mean v6 return (the reward must rank the PID above both v4-style dips and v5-style timidity);
  - random actions score above -10,000 on the 6 nominal cases (exploration outliers stay bounded for the reward normaliser).
    Amended after the first v6 check, before any v6 training: random actions score at least half of v5's capped random return
    (>= 0.5 x -64,105.5 = -32,052.8). The -10,000 bound was set below what v6 inherits from v3 alone (v3 scores random
    actions at -7,062, mostly its uncapped load_soft term).
v8_targeted: all v6 checks (band cost now including speed_edge; the PID cost bound now also counts speed_edge and
  throttle_limit), plus (declared Nov 26, before the first v8 check run), on the 50-episode v7 validation set (seed 20261208;
  a selection set, not a test set):
  - ppo_v7_s2 checkpoint 3.25M (80.5-112.8 kt there): at least one episode leaves 90-110 kt, and every such episode has a
    v8 return below the PID's return on the same episode;
  - ppo_v7_s1 checkpoint 4M (throttle 1.8, at a limit 6.7% of decisions): its mean throttle cost (throttle_extra +
    throttle_limit) is >= 3x the PID's, and every episode where it leaves 90-110 kt is below the PID on that episode;
  - ppo_v7_s0 checkpoint 4M (passes G1-G10 there, bank 3.08 vs PID about 4.4): its mean v8 return exceeds the PID's
    (in-band tracking must still pay, so the new terms do not reward timidity);
  - reported only: the v7_s0 4M episodes below 0.4 g and their return gap to the PID.
v9_reference: all v8 checks (every policy evaluated with the 5 deg/s pitch reference active, which changes only the reward;
  policies keep their own observation contracts), plus (declared Nov 27, before the first v9 check run), on the 50-episode v8
  validation set (seed 20261210; a selection set, not a test set):
  - feasibility: the pitch RMSE of the 5 deg/s reference itself against the raw commands, averaged over the set, is <= 0.75 x the
    PID's pitch RMSE there (so following the reference leaves room under G2);
  - for ppo_v8_s0 checkpoint 3.25M and ppo_v8_s2 checkpoint 1.75M (the dipping policies): at least one episode below 0.4 g, and every
    such episode has a v9 return below the PID's on the same episode;
  - incentive removed: in each of those dip episodes, the dipping policy's summed v9 tracking terms (tracking + tracking_wide) over
    the 30 decisions starting at the last pitch step before the dip are at most the PID's plus 0.5 (the dipping manoeuvre no longer
    buys tracking reward over the PID's gentle one); the same sums under v8 are reported for comparison;
  - ppo_v8_s1 selected (the policy that passed the v8 test): its mean v9 return exceeds the PID's mean v9 return.
  Amended Nov 27 after the first v9 check (3 of 23 failed; kept as result_draft1.json), before any v9 training, with the
  user's approval: the two dip checks use the G9 floor (episodes below 0.3 g), as the v5-v8 violation checks did, instead of
  0.4 g; the ppo_v8_s1 check is reported only (it fails identically under v8, 783 vs 827, because that policy's pitch tracking
  is worse than the PID's, so it does not test what it was meant to). See configs/nominal_gate_v9_reference.json.
v10_throttle: all v9 checks (pitch reference active as for v9), plus (declared Nov 27, before the first v10 check run):
  - the PID's throttle rate costs (the throttle share of action_change + throttle_extra + throttle_rate_ramped) on the 6 nominal
    cases are <= 3% of its return;
  - on the 50-episode v9 validation set (seed 20261212; a selection set, not a test set), for each of ppo_v9_s0 selected,
    ppo_v9_s2 selected and ppo_v9_s1 checkpoint 2.25M (throttle 1.9, the G8 failure), a throttle-smoothed copy (the same policy
    with its throttle command passed through y += 0.3 (u - y), starting at trim) has a higher mean v10 return than the
    unsmoothed policy, and stays within 90-110 kt in every episode (the reward prefers less throttle work at the same tracking);
    the same comparison under v9 and the smoothed copies' throttle variation are reported;
  - ppo_v9_s2 selected (passed the v9 test with throttle 1.12) still scores above the PID's mean v10 return on that set (good
    in-band tracking still pays after the throttle cost).
Also reports the Spearman correlation between return and (bank RMSE + 2 x pitch RMSE) across all
nominal trajectories, and the per-term breakdown. Writes runs/reward_check/result.json.
"""
import json

import numpy as np

from common import ROOT, FixedGainPID, JitterPID, RandomPolicy, evaluate, summarize
from beyond_disconnect import scenarios as SC

OUT = ROOT / 'runs' / 'reward_check'
REF_RATE = 5.0  # deg/s, the v9 pitch reference rate (configs/nominal_gate_v9_reference.json)


class ThrottleSmoothed:
    """A policy with its throttle command low-pass filtered: y += 0.3 (u - y), starting at trim (normalized units)."""
    action_mode = 'normalized'

    def __init__(self, base, alpha=0.3):
        self.base, self.alpha, self.env_kwargs = base, alpha, base.env_kwargs

    def reset(self, info):
        self.base.reset(info)
        self.y = 2.0 * float(info['trim'][3]) - 1.0

    def act(self, obs, info):
        a = np.array(self.base.act(obs, info), dtype=np.float64).copy()
        self.y += self.alpha * (float(np.clip(a[3], -1, 1)) - self.y)
        a[3] = self.y
        return a


def rollout_steps(policy, sc, W):
    """Per-decision pitch target, reward terms and minimum load (pitch reference active for the reward only)."""
    from beyond_disconnect.env import C172AttitudeEnv
    kw = dict(getattr(policy, 'env_kwargs', {}), pitch_reference_rate_deg_s=REF_RATE)
    env = C172AttitudeEnv(action_mode=policy.action_mode, record=True, reward_weights=W, **kw)
    obs, info = env.reset(options={'scenario': sc})
    policy.reset(info)
    out, done = [], False
    while not done:
        obs, r, te, tr, info = env.step(policy.act(obs, info))
        done = te or tr
        st = env.log['steps'][-1]
        out.append(dict(tgt=float(st['target_deg'][1]), terms=info['reward_terms'], min_g=float(st['samples'][:, 5].min()),
                        ref=info['pitch_ref_deg']))
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    import argparse
    from common import load_run_policy
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--reward', default='v1', help="reward preset; v2_smooth adds the declared check: the v1 PPO pilot's "
                    "mean action-change cost on the nominal cases is >= 3x the PID's")
    args = ap.parse_args()
    W = args.reward
    global evaluate
    if W in ('v9_reference', 'v10_throttle'):  # the reward needs the pitch reference; it does not change any policy's observations
        _ev = evaluate
        evaluate = lambda pol, sc, reward_weights=None, env_kwargs=None: _ev(  # noqa: E731
            pol, sc, reward_weights, dict(env_kwargs or {}, pitch_reference_rate_deg_s=REF_RATE))
    if W != 'v1':
        OUT = ROOT / 'runs' / f'reward_check_{W}'
    OUT.mkdir(parents=True, exist_ok=True)
    nom = SC.baseline_regression_cases()
    nominal = [nom[k] for k in ['roll_steps', 'pitch_steps', 'combined_steps', 'heldout_00', 'heldout_01', 'heldout_02']]
    upsets = SC.robustness_regression_cases()[:10]
    g = FixedGainPID().G
    policies = {
        'pid': FixedGainPID(),
        'pid_half_gains': FixedGainPID(gains=[x * .5 for x in g]),
        'pid_chatter': JitterPID(),
        'trim_hold': FixedGainPID(frozen=True),
        'random': RandomPolicy(),
    }
    if W != 'v1':
        policies['ppo_v1_pilot'] = load_run_policy('ppo_nominal_s0')
    if W in ('v3_smooth_load', 'v5_load_speed_band', 'v6_balanced', 'v8_targeted', 'v9_reference', 'v10_throttle'):
        policies['ppo_v2_smooth'] = load_run_policy('ppo_smooth_s0')
    # handcrafted controllers use the env option of the preset under test; SB3 policies keep their own obs version
    ek = lambda pol: {} if hasattr(pol, 'model') else ({'initial_prev_action': 'trim'} if W in ('v3_smooth_load', 'v5_load_speed_band', 'v6_balanced', 'v8_targeted', 'v9_reference', 'v10_throttle') else {})  # noqa: E731
    res = {'nominal': {}, 'upset': {}}
    allm = []
    for name, p in policies.items():
        ms = evaluate(p, nominal, reward_weights=W, env_kwargs=ek(p))
        allm += ms
        s = summarize(ms)
        s['reward_terms_mean'] = {k: float(np.mean([m['reward_terms'][k] for m in ms])) for k in ms[0]['reward_terms']}
        res['nominal'][name] = s
    for name in ['pid', 'trim_hold']:
        ms = evaluate(policies[name], upsets, reward_weights=W, env_kwargs=ek(policies[name]))
        s = summarize(ms)
        s['strict_successes'] = sum(bool(m['strict_recovery_success']) for m in ms)
        s['reward_terms_mean'] = {k: float(np.mean([m['reward_terms'][k] for m in ms])) for k in ms[0]['reward_terms']}
        res['upset'][name] = s
    R = {k: v['episode_return'] for k, v in res['nominal'].items()}
    checks = dict(
        pid_gt_half=R['pid'] > R['pid_half_gains'],
        half_gt_trim=R['pid_half_gains'] > R['trim_hold'],
        trim_gt_random=R['trim_hold'] > R['random'],
        pid_gt_chatter=R['pid'] > R['pid_chatter'],
        upset_pid_gt_trim=res['upset']['pid']['episode_return'] > res['upset']['trim_hold']['episode_return'],
    )
    if W != 'v1':
        cost = lambda k: -res['nominal'][k]['reward_terms_mean']['action_change']  # noqa: E731
        checks['ppo_v1_cost_ge_3x_pid'] = cost('ppo_v1_pilot') >= 3 * cost('pid')
    if W == 'v3_smooth_load':
        load = lambda k: -res['nominal'][k]['reward_terms_mean'].get('load_soft', 0.0)  # noqa: E731
        checks['pid_load_cost_le_1pct_of_return'] = load('pid') <= 0.01 * R['pid']
        checks['ppo_v2_load_cost_gt_pid'] = load('ppo_v2_smooth') > load('pid')
    if W in ('v5_load_speed_band', 'v6_balanced', 'v8_targeted', 'v9_reference', 'v10_throttle'):
        import gate as GT
        del checks['upset_pid_gt_trim']
        res['upset_ordering_reported_only'] = res['upset']['pid']['episode_return'] > res['upset']['trim_hold']['episode_return']
        band = lambda m: -(m['reward_terms'].get('load_band', 0.0) + m['reward_terms'].get('speed_band', 0.0)  # noqa: E731
                           + m['reward_terms'].get('speed_edge', 0.0))
        pt = res['nominal']['pid']['reward_terms_mean']
        checks['pid_band_cost_le_2pct_of_return'] = -(pt.get('load_soft', 0) + pt['load_band'] + pt['speed_band'] + pt.get('speed_edge', 0)
                                                       + pt.get('throttle_limit', 0)) <= 0.02 * R['pid']
        GT.use('nominal_gate_v4_protocol')
        val = GT.scenario_set('validation')
        pid_v = evaluate(FixedGainPID(), val, reward_weights=W, env_kwargs={'initial_prev_action': 'trim'})
        res['v4_validation'] = {'pid': dict(mean_band_cost=float(np.mean([band(m) for m in pid_v])),
                                            mean_return=float(np.mean([m['episode_return'] for m in pid_v])))}
        for run in ('ppo_v4_s0', 'ppo_v4_s2'):
            ms = evaluate(load_run_policy(run), val, reward_weights=W)
            viol = [i for i, m in enumerate(ms) if m['min_g'] < 0.3 or m['min_cas_kt'] < 90 or m['max_cas_kt'] > 110]
            below = [i for i in viol if ms[i]['episode_return'] < pid_v[i]['episode_return']]
            res['v4_validation'][run] = dict(mean_band_cost=float(np.mean([band(m) for m in ms])),
                                             mean_return=float(np.mean([m['episode_return'] for m in ms])),
                                             violating_episodes=viol, violating_below_pid=below,
                                             violating_return_gap=[ms[i]['episode_return'] - pid_v[i]['episode_return'] for i in viol])
            checks[f'{run}_band_cost_ge_5x_pid'] = res['v4_validation'][run]['mean_band_cost'] >= 5 * res['v4_validation']['pid']['mean_band_cost']
            checks[f'{run}_violations_below_pid'] = len(viol) > 0 and below == viol
            print(run, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res['v4_validation'][run].items() if k != 'violating_return_gap'},
                  'gaps', [round(x, 1) for x in res['v4_validation'][run]['violating_return_gap']])
        if W in ('v6_balanced', 'v8_targeted', 'v9_reference', 'v10_throttle'):
            for run in ('ppo_v5_s0', 'ppo_v5_s1'):
                ms = evaluate(load_run_policy(run), val, reward_weights=W)
                res['v4_validation'][run] = dict(mean_return=float(np.mean([m['episode_return'] for m in ms])),
                                                 bank_rmse=float(np.mean([m['roll_rmse_deg'] for m in ms])))
                checks[f'{run}_timid_below_pid'] = res['v4_validation'][run]['mean_return'] < res['v4_validation']['pid']['mean_return']
                print(run, res['v4_validation'][run])
            checks['random_return_ge_half_v5'] = R['random'] >= 0.5 * -64105.5
        print('pid v4 validation', res['v4_validation']['pid'])
        if W in ('v8_targeted', 'v9_reference', 'v10_throttle'):
            GT.use('nominal_gate_v7_band_ramp')
            val7 = GT.scenario_set('validation')
            pid7 = evaluate(FixedGainPID(), val7, reward_weights=W, env_kwargs={'initial_prev_action': 'trim'})
            thr = lambda m: -(m['reward_terms'].get('throttle_extra', 0.0) + m['reward_terms'].get('throttle_limit', 0.0))  # noqa: E731
            out7 = res['v7_validation'] = {'pid': dict(mean_return=float(np.mean([m['episode_return'] for m in pid7])),
                                                      mean_throttle_cost=float(np.mean([thr(m) for m in pid7])),
                                                      bank_rmse=float(np.mean([m['roll_rmse_deg'] for m in pid7])))}
            pid7_extra = float(np.mean([-(m['reward_terms']['speed_edge'] + m['reward_terms']['throttle_limit']) for m in pid7]))
            out7['pid']['mean_speed_edge_plus_throttle_limit'] = pid7_extra
            for run, ck in (('ppo_v7_s2', 'checkpoints/ckpt_03250000.zip'), ('ppo_v7_s1', 'checkpoints/ckpt_04000000.zip'),
                            ('ppo_v7_s0', 'checkpoints/ckpt_04000000.zip')):
                ms = evaluate(load_run_policy(run, ck), val7, reward_weights=W)
                viol = [i for i, m in enumerate(ms) if m['min_cas_kt'] < 90 or m['max_cas_kt'] > 110]
                below = [i for i in viol if ms[i]['episode_return'] < pid7[i]['episode_return']]
                lowg = [i for i, m in enumerate(ms) if m['min_g'] < 0.4]
                out7[run] = dict(checkpoint=ck, mean_return=float(np.mean([m['episode_return'] for m in ms])),
                                 bank_rmse=float(np.mean([m['roll_rmse_deg'] for m in ms])),
                                 mean_throttle_cost=float(np.mean([thr(m) for m in ms])),
                                 cas_violating_episodes=viol, cas_violating_below_pid=below,
                                 cas_violating_return_gap=[ms[i]['episode_return'] - pid7[i]['episode_return'] for i in viol],
                                 below_0p4g_episodes=lowg,
                                 below_0p4g_return_gap=[ms[i]['episode_return'] - pid7[i]['episode_return'] for i in lowg],
                                 reward_terms_mean={k: float(np.mean([m['reward_terms'][k] for m in ms])) for k in ms[0]['reward_terms']})
                print(run, ck, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out7[run].items()
                                if k not in ('reward_terms_mean', 'cas_violating_return_gap', 'below_0p4g_return_gap')},
                      'cas gaps', [round(x, 1) for x in out7[run]['cas_violating_return_gap']],
                      'low-g gaps', [round(x, 1) for x in out7[run]['below_0p4g_return_gap']])
            r2, r1, r0 = out7['ppo_v7_s2'], out7['ppo_v7_s1'], out7['ppo_v7_s0']
            checks['ppo_v7_s2_cas_violations_below_pid'] = len(r2['cas_violating_episodes']) > 0 and r2['cas_violating_below_pid'] == r2['cas_violating_episodes']
            checks['ppo_v7_s1_throttle_cost_ge_3x_pid'] = r1['mean_throttle_cost'] >= 3 * out7['pid']['mean_throttle_cost']
            checks['ppo_v7_s1_cas_violations_below_pid'] = r1['cas_violating_below_pid'] == r1['cas_violating_episodes']
            checks['ppo_v7_s0_in_band_tracking_above_pid'] = r0['mean_return'] > out7['pid']['mean_return']
            print('pid v7 validation', out7['pid'])
    if W in ('v9_reference', 'v10_throttle'):
        import gate as GT
        GT.use('nominal_gate_v8_targeted')
        val8 = GT.scenario_set('validation')
        pid8 = [rollout_steps(FixedGainPID(), sc, W) for sc in val8]
        pid8_v8 = [rollout_steps(FixedGainPID(), sc, 'v8_targeted') for sc in val8]
        ret = lambda rows: sum(sum(r['terms'].values()) for r in rows)  # noqa: E731
        trk = lambda rows, a: sum(rows[k]['terms']['tracking'] + rows[k]['terms']['tracking_wide'] for k in range(a, min(a + 30, len(rows))))  # noqa: E731
        pm = evaluate(FixedGainPID(), val8, reward_weights=W, env_kwargs={'initial_prev_action': 'trim'})
        ref_rmse = float(np.mean([np.sqrt(np.mean([(r['ref'] - r['tgt']) ** 2 for r in rows])) for rows in pid8]))
        out8 = res['v8_validation'] = {'pid': dict(mean_return=float(np.mean([ret(r) for r in pid8])),
                                                  pitch_rmse=float(np.mean([m['pitch_rmse_deg'] for m in pm]))),
                                       'reference_vs_raw_pitch_rmse': ref_rmse}
        checks['reference_rmse_le_0p75x_pid_pitch'] = ref_rmse <= 0.75 * out8['pid']['pitch_rmse']
        print('v8 validation: reference-only pitch RMSE', round(ref_rmse, 3), 'PID pitch RMSE', round(out8['pid']['pitch_rmse'], 3))
        for run, ck in (('ppo_v8_s0', 'checkpoints/ckpt_03250000.zip'), ('ppo_v8_s2', 'checkpoints/ckpt_01750000.zip')):
            pol = load_run_policy(run, ck)
            eps = []
            for i, sc in enumerate(val8):
                rows = rollout_steps(pol, sc, W)
                k = int(np.argmin([r['min_g'] for r in rows]))
                if rows[k]['min_g'] >= 0.3:  # G9 floor (amendment 1; first check used 0.4)
                    continue
                a = max([j for j in range(1, k + 1) if rows[j]['tgt'] != rows[j - 1]['tgt']] or [0])
                rows8 = rollout_steps(pol, sc, 'v8_targeted')
                eps.append(dict(episode=i, min_g=rows[k]['min_g'], step_decision=a, return_v9=ret(rows), pid_return_v9=ret(pid8[i]),
                                tracking30_v9=trk(rows, a), pid_tracking30_v9=trk(pid8[i], a),
                                tracking30_v8=trk(rows8, a), pid_tracking30_v8=trk(pid8_v8[i], a)))
            out8[run] = dict(checkpoint=ck, dip_episodes=eps)
            checks[f'{run}_dips_below_pid'] = len(eps) > 0 and all(e['return_v9'] < e['pid_return_v9'] for e in eps)
            checks[f'{run}_dip_buys_no_tracking'] = len(eps) > 0 and all(e['tracking30_v9'] <= e['pid_tracking30_v9'] + 0.5 for e in eps)
            for e in eps:
                print(run, {k2: round(v, 2) if isinstance(v, float) else v for k2, v in e.items()})
        s1 = [rollout_steps(load_run_policy('ppo_v8_s1'), sc, W) for sc in val8]
        out8['ppo_v8_s1'] = dict(mean_return=float(np.mean([ret(r) for r in s1])))
        res['ppo_v8_s1_above_pid_reported_only'] = out8['ppo_v8_s1']['mean_return'] > out8['pid']['mean_return']  # amendment 2
        print('v8_s1 mean v9 return', round(out8['ppo_v8_s1']['mean_return'], 1), 'PID', round(out8['pid']['mean_return'], 1))
    if W == 'v10_throttle':
        import gate as GT
        pt = res['nominal']['pid']['reward_terms_mean']
        pid_thr_rate = 2.0 * res['nominal']['pid']['tv_throttle'] * 2.0  # v2 throttle weight 2 x normalized variation (2 x command)
        pid_thr = pid_thr_rate - pt.get('throttle_extra', 0.0) - pt.get('throttle_rate_ramped', 0.0)
        res['pid_throttle_rate_cost'] = pid_thr
        checks['pid_throttle_cost_le_3pct_of_return'] = pid_thr <= 0.03 * R['pid']
        GT.use('nominal_gate_v9_reference')
        val9 = GT.scenario_set('validation')
        pid9 = evaluate(FixedGainPID(), val9, reward_weights=W, env_kwargs={'initial_prev_action': 'trim'})
        out9 = res['v9_validation'] = {'pid': dict(mean_return=float(np.mean([m['episode_return'] for m in pid9])),
                                                  tv_throttle=float(np.mean([m['tv_throttle'] for m in pid9])))}
        for run, ck in (('ppo_v9_s0', 'selected_checkpoint.zip'), ('ppo_v9_s2', 'selected_checkpoint.zip'),
                        ('ppo_v9_s1', 'checkpoints/ckpt_02250000.zip')):
            base = load_run_policy(run, ck)
            row = {}
            for label, pol in (('raw', base), ('smoothed', ThrottleSmoothed(base))):
                for rw in (W, 'v9_reference'):
                    ms = evaluate(pol, val9, reward_weights=rw)
                    row[f'{label}_{rw}'] = dict(mean_return=float(np.mean([m['episode_return'] for m in ms])),
                                                tv_throttle=float(np.mean([m['tv_throttle'] for m in ms])),
                                                bank_rmse=float(np.mean([m['roll_rmse_deg'] for m in ms])),
                                                pitch_rmse=float(np.mean([m['pitch_rmse_deg'] for m in ms])),
                                                min_cas=float(min(m['min_cas_kt'] for m in ms)), max_cas=float(max(m['max_cas_kt'] for m in ms)))
            out9[f'{run}:{ck}'] = row
            sm, rw_ = row[f'smoothed_{W}'], row[f'raw_{W}']
            tag = run + ('_2p25M' if '0225' in ck else '_selected')
            checks[f'{tag}_smoothed_scores_higher'] = sm['mean_return'] > rw_['mean_return']
            checks[f'{tag}_smoothed_holds_cas'] = sm['min_cas'] >= 90 and sm['max_cas'] <= 110
            print(tag, {k: {a: round(b, 2) for a, b in v.items()} for k, v in row.items()})
        checks['ppo_v9_s2_selected_above_pid'] = out9['ppo_v9_s2:selected_checkpoint.zip'][f'raw_{W}']['mean_return'] > out9['pid']['mean_return']
        print('pid v9 validation', out9['pid'], 'pid throttle rate cost (nominal cases)', round(pid_thr, 2), 'return', round(R['pid'], 1))
    res['checks'] = checks
    res['spearman_return_vs_tracking_error'] = spearman([m['episode_return'] for m in allm],
                                                        [m['roll_rmse_deg'] + 2 * m['pitch_rmse_deg'] for m in allm])
    res['reward_preset'] = W
    res['passed'] = all(checks.values())
    (OUT / 'result.json').write_text(json.dumps(res, indent=2))
    for sec in ('nominal', 'upset'):
        for k, v in res[sec].items():
            print(f"{sec:8s} {k:15s} return {v['episode_return']:8.1f}  bank {v['roll_rmse_deg']:6.2f}  pitch {v['pitch_rmse_deg']:5.2f}"
                  f"  done {v['completed']}/{v['n']}  peak_g {v['worst_peak_g']:5.2f}  terms "
                  + ' '.join(f"{a}={b:.1f}" for a, b in v['reward_terms_mean'].items()))
    print('checks', checks, 'spearman', round(res['spearman_return_vs_tracking_error'], 3), 'PASSED' if res['passed'] else 'FAILED')


if __name__ == '__main__':
    main()
