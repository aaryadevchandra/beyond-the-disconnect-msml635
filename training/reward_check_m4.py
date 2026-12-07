"""Milestone 4 reward checks, run before any M4 training (declared Nov 27, ~17:45 EST, before the first run).

Check scenarios come from the M4 samplers with their own rng seeds (778 loading, 779 turbulence, 780 upset; 30/30/50 episodes),
not from any validation or test set.

--gate m4_robust_v1 (reward v9_reference, pitch reference 5 deg/s):
  R1  on loading and on turbulence episodes: mean return PID > trim hold > random actions;
  R2  the PID's band and soft-load costs (load_soft + load_band + speed_band + speed_edge + throttle_limit) are <= 2 % of its return on
      loading episodes and <= 5 % on turbulence episodes (unavoidable gust loads must not dominate the reward);
  reported only: the v9 seed 2 selected policy (nominal training only) on the same episodes.
--gate m4_upset_v1 (reward u1_upset):
  U1  mean return PID > trim hold > random actions on the upset episodes;
  U2  among the PID's episodes, the mean return of strict successes exceeds that of strict failures (if the PID has any
      failures; otherwise reported);
  U3  random actions score above -100,000 per episode on average (bounded outliers for the reward normaliser).
Amendment 1 (Nov 27, after the first m4_robust_v1 check failed R2 on turbulence, before any M4 training): the robust reward is
v9_robust (band and soft-load costs off in turbulence episodes); the checks are unchanged. First result kept as
runs/reward_check_m4_robust_v1/result_draft1.json.
--gate m4_robust_v2 (reward r2_robust; declared Nov 27 ~20:00 EST in configs/m4_robust_v2.json, before it runs; rng 783 loading,
784 turbulence, 100 episodes each):
  R1  as above; R2 as above, with the gust_load cost counted;
  R3  known-bad trajectories: every check episode in which an m4_robust_v1 selected policy (selected_checkpoint_amended.zip,
      seeds 0-2) breaks a v2 margin (loading: max CAS > 109 kt or min load < 0.35 g; turbulence: peak > the PID's peak on the same
      episode + 0.3 g). Pooled over seeds, at least 2/3 of these must score below the PID's return on the same episode under
      r2_robust (reported only for a family with fewer than 3 such episodes); the v9_robust fraction is reported for contrast.
  Amendment 1 (Nov 27 ~20:25 EST, after the first m4_robust_v2 check failed R3 on turbulence, before any m4_robust_v2 training;
  approved by the user): R3 on turbulence becomes like-for-like. In at least 2/3 of the known-bad turbulence episodes, the
  policy's extra gust_load cost over the PID's on the same episode must exceed its tracking gain over the PID (tracking +
  tracking_wide): load must not buy tracking. Reason: the PID's turbulence return is dominated by its own rate and throttle costs
  (action_change -72, throttle_extra -37, throttle_limit -28 per episode on average), unrelated to load, while PPO's tracking gain
  is only 8-17 per episode; whole-return ranking cannot isolate the load trade-off. The whole-return fraction stays reported.
  First result kept as runs/reward_check_m4_robust_v2/result_draft1.json.
  Amendment 2 (Nov 27 ~20:45 EST, before any m4_robust_v2 training): reward r2_robust strengthened in turbulence (gust_load from
  2.25 g, weight 5; throttle-limit cost 0.5); the amended-R3 result with the draft reward is kept as result_draft2.json.
--gate m4_robust_v3 (reward r3_robust; declared Nov 28 in configs/m4_robust_v3.json, before it runs; rng 786 loading, 787
turbulence, 100 episodes each):
  R1  as above;
  R2  the PID's outcome costs (load_soft + load_band + speed_band + speed_edge + gust_load + speed_tail) <= 2 % of its return on
      loading, <= 5 % on turbulence; the throttle-limit cost is reported, not counted (a control choice, like the rate costs);
  R3  known-bad trajectories from the m4_robust_v2 selected policies (seeds 0-2). Loading (max CAS > 109 kt or min load < 0.35 g):
      at least 2/3 below the PID's return on the same episode. Turbulence (peak > PID peak + 0.3 g on the same episode, or CAS more
      than 5 kt beyond the PID's same-episode range at a point beyond +/-25 kt from 100 kt): in at least 2/3, the extra
      gust_load + speed_tail cost over the PID exceeds the tracking gain over the PID. Reported only with fewer than 3 episodes.
--gate m4_robust_v4 (reward r3_robust unchanged; declared Nov 28 in configs/m4_robust_v4.json): the m4_robust_v3 checks on fresh
check episodes (rng 788 loading, 789 turbulence), known-bad trajectories from the m4_robust_v3 selected policies (ppo_m4r3_s0-2).
--gate m4_residual_v1 (reward r2_robust in residual mode; declared Nov 28 in configs/m4_residual_v1.json; rng 790 nominal, 791 loading,
792 turbulence, 100 each): R1 zero residual (= the PID) > uniform random residual; R2 the zero residual's outcome costs <= 2 % of its
return (nominal, loading) or 5 % (turbulence); R3 Gaussian residual noise (sigma 0.1) scores below the zero residual.
Writes runs/reward_check_<gate>/result.json.
"""
import argparse
import json

import numpy as np

from common import ROOT, FixedGainPID, RandomPolicy, evaluate_parallel, load_run_policy, close_pools, ZeroResidual, NoiseResidual
from beyond_disconnect.scenarios import FAMILY_SAMPLERS
from dataclasses import replace


def cases(fam, seed, n):
    rng = np.random.default_rng(seed)
    smp = FAMILY_SAMPLERS[fam]()
    return [replace(smp(rng), name=f'check_{fam}_{i:03d}') for i in range(n)]


def stats(ms):
    return dict(mean_return=float(np.mean([m['episode_return'] for m in ms])),
                bank_rmse=float(np.mean([m['roll_rmse_deg'] for m in ms])), pitch_rmse=float(np.mean([m['pitch_rmse_deg'] for m in ms])),
                completed=int(sum(m['termination'] == 'completed' for m in ms)), n=len(ms),
                strict=int(sum(bool(m['strict_recovery_success']) for m in ms if m['family'] == 'upset')),
                terms={k: float(np.mean([m['reward_terms'][k] for m in ms])) for k in ms[0]['reward_terms']})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', required=True, choices=['m4_robust_v1', 'm4_upset_v1', 'm4_robust_v2', 'm4_robust_v3', 'm4_robust_v4', 'm4_residual_v1', 'm4_residual_v2', 'm4_residual_v3', 'm4_upset_v2', 'm4_residual_v4'])
    a = ap.parse_args()
    out = ROOT / 'runs' / f'reward_check_{a.gate}'
    out.mkdir(parents=True, exist_ok=True)
    res, checks = {}, {}
    if a.gate == 'm4_upset_v2':  # declared in configs/m4_upset_v2.json; rng 799, 50 episodes
        from beyond_disconnect.classical import ScriptedRecovery
        W, kw = 'u2_upset', {'initial_prev_action': 'trim'}
        fr = json.loads((ROOT / 'runs' / 'm3_tuning' / 'scripted_recovery_a2' / 'frozen.json').read_text())
        sc = cases('upset', 799, 50)
        pid_ms = evaluate_parallel(FixedGainPID(), sc, reward_weights=W, env_kwargs=kw)
        r = {'pid': stats(pid_ms)}
        for name, pol in (('trim_hold', FixedGainPID(frozen=True)), ('random', RandomPolicy()),
                          ('scripted_recovery', ScriptedRecovery(fr['tracker'], **fr['rec']))):
            r[name] = stats(evaluate_parallel(pol, sc, reward_weights=W, env_kwargs=kw))
        succ = [m['episode_return'] for m in pid_ms if m['strict_recovery_success']]
        fail = [m['episode_return'] for m in pid_ms if not m['strict_recovery_success']]
        checks['U1_pid_gt_trim_gt_random'] = r['pid']['mean_return'] > r['trim_hold']['mean_return'] > r['random']['mean_return']
        if fail:
            checks['U2_pid_successes_above_failures'] = float(np.mean(succ)) > float(np.mean(fail))
        checks['U3_random_bounded'] = r['random']['mean_return'] > -100000
        checks['U4_scripted_above_october'] = r['scripted_recovery']['mean_return'] > r['pid']['mean_return']
        res['upset'] = r
    elif a.gate in ('m4_residual_v1', 'm4_residual_v2', 'm4_residual_v3', 'm4_residual_v4'):  # v2: res2_robust, command-unit rates, rng 793-795; v3: res3, 796-798
        v2 = a.gate != 'm4_residual_v1'
        W = {'m4_residual_v1': 'r2_robust', 'm4_residual_v2': 'res2_robust', 'm4_residual_v3': 'res3_robust',
             'm4_residual_v4': 'res4_robust'}[a.gate]
        kw = dict(initial_prev_action='trim', pitch_reference_rate_deg_s=5.0, obs_pitch_reference=True, residual_base='october',
                  residual_scale=[0.3, 0.3, 0.3, 0.2], **({'residual_rate_units': 'command'} if v2 else {}))
        for fam, seed in zip(('nominal', 'loading', 'turbulence'), {'m4_residual_v1': (790, 791, 792), 'm4_residual_v2': (793, 794, 795), 'm4_residual_v3': (796, 797, 798),
                                       'm4_residual_v4': (800, 801, 802)}[a.gate]):
            sc = cases(fam, seed, 100)
            r = {'pid': stats(evaluate_parallel(ZeroResidual(kw), sc, reward_weights=W)),
                 'random': stats(evaluate_parallel(RandomPolicy(), sc, reward_weights=W, env_kwargs=kw)),
                 'noise_0.1': stats(evaluate_parallel(NoiseResidual(0.1, seed=fam == 'turbulence', env_kwargs=kw), sc, reward_weights=W))}
            t = r['pid']['terms']
            band = -sum(t.get(k, 0) for k in ('load_soft', 'load_band', 'speed_band', 'speed_edge', 'gust_load'))
            r['pid_outcome_cost'] = band
            r['pid_throttle_limit_cost_reported'] = -t.get('throttle_limit', 0.0)
            checks[f'R1_{fam}_pid_gt_random'] = r['pid']['mean_return'] > r['random']['mean_return']
            checks[f'R2_{fam}_pid_outcome_cost_bounded'] = band <= (0.05 if fam == 'turbulence' else 0.02) * r['pid']['mean_return']
            checks[f'R3_{fam}_noise_below_pid'] = r['noise_0.1']['mean_return'] < r['pid']['mean_return']
            res[fam] = r
    elif a.gate in ('m4_robust_v3', 'm4_robust_v4'):
        rngs, bad_runs = ((786, 787), 'ppo_m4r2_s') if a.gate == 'm4_robust_v3' else ((788, 789), 'ppo_m4r3_s')
        W, W_old, kw = 'r3_robust', 'r2_robust', {'initial_prev_action': 'trim', 'pitch_reference_rate_deg_s': 5.0}
        trk = lambda m: m['reward_terms']['tracking'] + m['reward_terms'].get('tracking_wide', 0.0)  # noqa: E731
        cost = lambda m: -(m['reward_terms'].get('gust_load', 0.0) + m['reward_terms'].get('speed_tail', 0.0))  # noqa: E731
        for fam, seed in zip(('loading', 'turbulence'), rngs):
            sc = cases(fam, seed, 100)
            pid_ms = evaluate_parallel(FixedGainPID(), sc, reward_weights=W, env_kwargs=kw)
            r = {'pid': stats(pid_ms)}
            for name, pol in (('trim_hold', FixedGainPID(frozen=True)), ('random', RandomPolicy())):
                r[name] = stats(evaluate_parallel(pol, sc, reward_weights=W, env_kwargs=kw))
            t = r['pid']['terms']
            band = -sum(t.get(k, 0) for k in ('load_soft', 'load_band', 'speed_band', 'speed_edge', 'gust_load', 'speed_tail'))
            r['pid_outcome_cost'] = band
            r['pid_throttle_limit_cost_reported'] = -t.get('throttle_limit', 0.0)
            bad = []
            for s in range(3):
                pol = load_run_policy(f'{bad_runs}{s}')
                ms = evaluate_parallel(pol, sc, reward_weights=W)
                r[f'{bad_runs}{s}'] = stats(ms)
                for m, q in zip(ms, pid_ms):
                    if fam == 'loading':
                        why = [w for w, c in (('cas>109', m['max_cas_kt'] > 109), ('min_g<0.35', m['min_g'] < 0.35)) if c]
                    else:
                        why = [w for w, c in (('peak>pid+0.3', m['peak_g'] > q['peak_g'] + 0.3),
                                              ('cas>pid+5', m['max_cas_kt'] > q['max_cas_kt'] + 5 and m['max_cas_kt'] > 125),
                                              ('cas<pid-5', m['min_cas_kt'] < q['min_cas_kt'] - 5 and m['min_cas_kt'] < 75)) if c]
                    if why:
                        bad.append(dict(seed=s, name=m['name'], why=why, peak_g=m['peak_g'], min_g=m['min_g'], max_cas=m['max_cas_kt'],
                                        min_cas=m['min_cas_kt'], pid_peak_g=q['peak_g'], pid_max_cas=q['max_cas_kt'],
                                        pid_min_cas=q['min_cas_kt'], ret=m['episode_return'], pid_ret=q['episode_return'],
                                        extra_cost=cost(m) - cost(q), tracking_gain=trk(m) - trk(q)))
            frac = float(np.mean([b['ret'] < b['pid_ret'] for b in bad])) if bad else None
            frac_ll = float(np.mean([b['extra_cost'] > b['tracking_gain'] for b in bad])) if bad else None
            r['known_bad'] = dict(n=len(bad), fraction_below_pid=frac, fraction_cost_exceeds_tracking_gain=frac_ll, episodes=bad)
            r_old = stats(evaluate_parallel(FixedGainPID(), sc, reward_weights=W_old, env_kwargs=kw))
            r['pid_under_r2_robust_reported'] = r_old
            checks[f'R1_{fam}_pid_gt_trim_gt_random'] = r['pid']['mean_return'] > r['trim_hold']['mean_return'] > r['random']['mean_return']
            checks[f'R2_{fam}_pid_outcome_cost_bounded'] = band <= (0.02 if fam == 'loading' else 0.05) * r['pid']['mean_return']
            if len(bad) >= 3:
                if fam == 'loading':
                    checks['R3_loading_known_bad_below_pid'] = frac >= 2 / 3
                else:
                    checks['R3_turbulence_load_and_speed_do_not_buy_tracking'] = frac_ll >= 2 / 3
            res[fam] = r
    elif a.gate == 'm4_robust_v2':
        W, kw = 'r2_robust', {'initial_prev_action': 'trim', 'pitch_reference_rate_deg_s': 5.0}
        for fam, seed in (('loading', 783), ('turbulence', 784)):
            sc = cases(fam, seed, 100)
            pid_ms = evaluate_parallel(FixedGainPID(), sc, reward_weights=W, env_kwargs=kw)
            pid_v9 = evaluate_parallel(FixedGainPID(), sc, reward_weights='v9_robust', env_kwargs=kw)
            r = {'pid': stats(pid_ms)}
            for name, pol in (('trim_hold', FixedGainPID(frozen=True)), ('random', RandomPolicy())):
                r[name] = stats(evaluate_parallel(pol, sc, reward_weights=W, env_kwargs=kw))
            t = r['pid']['terms']
            band = -sum(t.get(k, 0) for k in ('load_soft', 'load_band', 'speed_band', 'speed_edge', 'throttle_limit', 'gust_load'))
            r['pid_band_cost'] = band
            bad = []
            for s in range(3):
                pol = load_run_policy(f'ppo_m4r_s{s}', 'selected_checkpoint_amended.zip')
                ms = evaluate_parallel(pol, sc, reward_weights=W)
                ms9 = evaluate_parallel(pol, sc, reward_weights='v9_robust')
                r[f'ppo_m4r_s{s}'] = stats(ms)
                for m, m9, q, q9 in zip(ms, ms9, pid_ms, pid_v9):
                    if fam == 'loading':
                        why = [w for w, c in (('cas>109', m['max_cas_kt'] > 109), ('min_g<0.35', m['min_g'] < 0.35)) if c]
                    else:
                        why = ['peak>pid+0.3'] if m['peak_g'] > q['peak_g'] + 0.3 else []
                    if why:
                        bad.append(dict(seed=s, name=m['name'], why=why, peak_g=m['peak_g'], min_g=m['min_g'], max_cas=m['max_cas_kt'],
                                        pid_peak_g=q['peak_g'], ret_r2=m['episode_return'], pid_ret_r2=q['episode_return'],
                                        ret_v9=m9['episode_return'], pid_ret_v9=q9['episode_return'],
                                        extra_gust_cost=q['reward_terms'].get('gust_load', 0.0) - m['reward_terms'].get('gust_load', 0.0),
                                        tracking_gain=(m['reward_terms']['tracking'] + m['reward_terms'].get('tracking_wide', 0.0))
                                        - (q['reward_terms']['tracking'] + q['reward_terms'].get('tracking_wide', 0.0))))
            frac = float(np.mean([b['ret_r2'] < b['pid_ret_r2'] for b in bad])) if bad else None
            frac_ll = float(np.mean([b['extra_gust_cost'] > b['tracking_gain'] for b in bad])) if bad else None
            r['known_bad'] = dict(n=len(bad), fraction_below_pid_r2=frac, fraction_load_cost_exceeds_tracking_gain=frac_ll,
                                  fraction_below_pid_v9=float(np.mean([b['ret_v9'] < b['pid_ret_v9'] for b in bad])) if bad else None,
                                  episodes=bad)
            checks[f'R1_{fam}_pid_gt_trim_gt_random'] = r['pid']['mean_return'] > r['trim_hold']['mean_return'] > r['random']['mean_return']
            checks[f'R2_{fam}_pid_band_cost_bounded'] = band <= (0.02 if fam == 'loading' else 0.05) * r['pid']['mean_return']
            if len(bad) >= 3:
                if fam == 'loading':
                    checks['R3_loading_known_bad_below_pid'] = frac >= 2 / 3
                else:  # amendment 1
                    checks['R3_turbulence_load_does_not_buy_tracking'] = frac_ll >= 2 / 3
            res[fam] = r
    elif a.gate == 'm4_robust_v1':
        W, kw = 'v9_robust', {'initial_prev_action': 'trim', 'pitch_reference_rate_deg_s': 5.0}  # amendment 1 (was v9_reference)
        for fam, seed in (('loading', 778), ('turbulence', 779)):
            sc = cases(fam, seed, 30)
            r = {name: stats(evaluate_parallel(pol, sc, reward_weights=W, env_kwargs=kw))
                 for name, pol in (('pid', FixedGainPID()), ('trim_hold', FixedGainPID(frozen=True)), ('random', RandomPolicy()))}
            r['ppo_v9_s2_reported_only'] = stats(evaluate_parallel(load_run_policy('ppo_v9_s2'), sc, reward_weights=W,
                                                                   env_kwargs={'pitch_reference_rate_deg_s': 5.0}))
            t = r['pid']['terms']
            band = -(t.get('load_soft', 0) + t.get('load_band', 0) + t.get('speed_band', 0) + t.get('speed_edge', 0) + t.get('throttle_limit', 0))
            r['pid_band_cost'] = band
            checks[f'R1_{fam}_pid_gt_trim_gt_random'] = r['pid']['mean_return'] > r['trim_hold']['mean_return'] > r['random']['mean_return']
            checks[f'R2_{fam}_pid_band_cost_bounded'] = band <= (0.02 if fam == 'loading' else 0.05) * r['pid']['mean_return']
            res[fam] = r
    else:
        W, kw = 'u1_upset', {'initial_prev_action': 'trim'}
        sc = cases('upset', 780, 50)
        pid_ms = evaluate_parallel(FixedGainPID(), sc, reward_weights=W, env_kwargs=kw)
        r = {'pid': stats(pid_ms)}
        for name, pol in (('trim_hold', FixedGainPID(frozen=True)), ('random', RandomPolicy())):
            r[name] = stats(evaluate_parallel(pol, sc, reward_weights=W, env_kwargs=kw))
        succ = [m['episode_return'] for m in pid_ms if m['strict_recovery_success']]
        fail = [m['episode_return'] for m in pid_ms if not m['strict_recovery_success']]
        r['pid_success_mean_return'] = float(np.mean(succ)) if succ else None
        r['pid_failure_mean_return'] = float(np.mean(fail)) if fail else None
        r['pid_failures'] = [dict(name=m['name'], peak_g=m['peak_g'], stall_s=m['stall_s'], ret=m['episode_return'])
                             for m in pid_ms if not m['strict_recovery_success']]
        checks['U1_pid_gt_trim_gt_random'] = r['pid']['mean_return'] > r['trim_hold']['mean_return'] > r['random']['mean_return']
        if fail:
            checks['U2_pid_successes_above_failures'] = r['pid_success_mean_return'] > r['pid_failure_mean_return']
        checks['U3_random_bounded'] = r['random']['mean_return'] > -100000
        res['upset'] = r
    close_pools()
    res.update(checks=checks, passed=all(checks.values()), gate=a.gate, reward=W)
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    for fam, r in res.items():
        if isinstance(r, dict) and 'pid' in r:
            for name, v in r.items():
                if isinstance(v, dict) and 'mean_return' in v:
                    print(f"{fam:10s} {name:24s} return {v['mean_return']:9.1f} bank {v['bank_rmse']:6.2f} pitch {v['pitch_rmse']:5.2f}"
                          f" done {v['completed']}/{v['n']} strict {v['strict']}")
            print(fam, {k: v for k, v in r.items() if not isinstance(v, dict)})
    print('checks', checks, 'PASSED' if res['passed'] else 'FAILED')


if __name__ == '__main__':
    main()
