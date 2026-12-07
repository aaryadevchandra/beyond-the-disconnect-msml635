"""Milestone 1 acceptance checks for the shared environment (everything except the PID regression,
which lives in reproduce_pid.py).

Tolerances (declared before running): replay/equivalence checks that use the same arithmetic must be
bit-exact (tolerance 0); the normalized-vs-absolute action-mode equivalence allows 1e-9 because the
throttle round trip (2t-1+1)/2 may change the last bit. Writes verification/env_checks/report.json.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True  # importing evidence runners below must not write into outputs/

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

import beyond_disconnect  # noqa: E402,F401  (registers the env id)
from beyond_disconnect import ENV_ID  # noqa: E402
from beyond_disconnect import evaluation as E  # noqa: E402
from beyond_disconnect import scenarios as SC  # noqa: E402
from beyond_disconnect import sim as S  # noqa: E402
from beyond_disconnect.controllers import ConstantPolicy, FixedGainPID  # noqa: E402
from beyond_disconnect.env import C172AttitudeEnv, run_episode  # noqa: E402
from beyond_disconnect.scenarios import Scenario  # noqa: E402

OUT = ROOT / 'verification' / 'env_checks'
R = {}


def check(name, ok, **detail):
    R[name] = dict(passed=bool(ok), **detail)
    print(('PASS ' if ok else 'FAIL ') + name, {k: v for k, v in detail.items() if not isinstance(v, (list, dict))} or '')


def rollout(env, actions_fn, seed=None, scenario=None):
    obs, info = env.reset(seed=seed, options={'scenario': scenario} if scenario else None)
    traj = dict(obs=[obs], rew=[], substeps=[], stop=None, info0=info)
    done = False
    k = 0
    while not done:
        obs, r, term, trunc, info = env.step(actions_fn(k, obs, info))
        traj['obs'].append(obs); traj['rew'].append(r); traj['substeps'].append(info['substeps'])
        k += 1
        done = term or trunc
    traj.update(stop=info['stop'], decisions=k, sim_time=info['sim_time_s'], terminated=term, truncated=trunc)
    return traj


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. API checkers ---------------------------------------------------------------
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check
    import stable_baselines3
    for mode in ('normalized', 'absolute'):
        try:
            gym_check(C172AttitudeEnv(action_mode=mode), skip_render_check=True)
            check(f'gymnasium_check_env[{mode}]', True, gymnasium=gym.__version__)
        except Exception as e:  # noqa: BLE001
            check(f'gymnasium_check_env[{mode}]', False, error=repr(e))
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            sb3_check(C172AttitudeEnv(), warn=True)
            check('sb3_check_env[normalized]', True, sb3=stable_baselines3.__version__, warnings=[str(x.message) for x in w])
        except Exception as e:  # noqa: BLE001
            check('sb3_check_env[normalized]', False, error=repr(e))
    env = gym.make(ENV_ID)
    o, _ = env.reset(seed=0)
    check('gym_make_registered_id', o.shape == (19,) and 'TimeLimit' not in str(env), env_id=ENV_ID, wrappers=str(env))
    env.close()

    # 2. Actuator signs through the env (positive aileron -> right roll; positive elevator -> nose down)
    env = C172AttitudeEnv(action_mode='absolute', record=True)
    signs = {}
    for idx, key in [(0, 'phi_deg'), (1, 'theta_deg')]:
        obs, info = env.reset(options={'scenario': Scenario(name='pulse', family='nominal')})
        trim = info['trim']
        ref = run_episode(env, ConstantPolicy([trim] * 20), Scenario(name='pulse', family='nominal'))
        cmd = trim.copy(); cmd[idx] += 0.2
        pul = run_episode(env, ConstantPolicy([cmd] * 5 + [trim] * 15), Scenario(name='pulse', family='nominal'))
        signs[S.ACTUATORS[idx]] = pul['steps'][9]['end_reads'][key] - ref['steps'][9]['end_reads'][key]
    check('actuator_signs', signs['aileron'] > 0 and signs['elevator'] < 0, change_after_1s_deg=signs)

    # 3. Seed reproducibility -----------------------------------------------------
    env = C172AttitudeEnv()
    def rand_actions(seed):
        rng = np.random.default_rng(seed)
        return lambda k, o, i: rng.uniform(-1, 1, 4).astype(np.float32)
    a = rollout(env, rand_actions(7), seed=123)
    b = rollout(env, rand_actions(7), seed=123)
    c = rollout(env, rand_actions(7), seed=124)
    same = all(np.array_equal(x, y) for x, y in zip(a['obs'], b['obs'])) and a['rew'] == b['rew']
    check('reset_seed_reproducible', same and a['decisions'] == b['decisions'])
    # every sampled episode starts with a level segment, so compare the sampled schedules, not obs[0]
    env.reset(seed=123); cmd_a = env.sim.scenario.commands
    env.reset(seed=124); cmd_c = env.sim.scenario.commands
    check('reset_seed_changes_scenario', cmd_a != cmd_c and not np.array_equal(a['obs'][150], c['obs'][150]),
          seed123_commands=[list(x) for x in cmd_a], seed124_commands=[list(x) for x in cmd_c])
    turb = lambda s: Scenario(name='t', family='turbulence', commands=SC.TURBULENCE_COMMANDS, turbulence_severity=7, sim_seed=s)
    envt = C172AttitudeEnv(action_mode='absolute', record=True)
    m1 = E.robustness_metrics(run_episode(envt, FixedGainPID(), turb(5)))
    m2 = E.robustness_metrics(run_episode(envt, FixedGainPID(), turb(5)))
    m3 = E.robustness_metrics(run_episode(envt, FixedGainPID(), turb(6)))
    check('turbulence_seed_reproducible', m1 == m2 and m1['pitch_rmse_deg'] != m3['pitch_rmse_deg'],
          seed5_pitch_rmse=m1['pitch_rmse_deg'], seed6_pitch_rmse=m3['pitch_rmse_deg'])
    # unseeded turbulence scenario draws its JSBSim seed from the env's seeded np_random
    e1 = C172AttitudeEnv(scenario_sampler=lambda rng: turb(None))
    t1 = rollout(e1, lambda k, o, i: np.zeros(4, np.float32), seed=11)
    t2 = rollout(e1, lambda k, o, i: np.zeros(4, np.float32), seed=11)
    check('unseeded_turbulence_uses_env_rng', all(np.array_equal(x, y) for x, y in zip(t1['obs'], t2['obs'])))

    # 4. Controller/integrator reset across episodes ------------------------------------
    cases = SC.robustness_regression_cases()
    pid = FixedGainPID()
    run_episode(envt, pid, cases[0])
    reused = E.robustness_metrics(run_episode(envt, pid, cases[150]))
    fresh = E.robustness_metrics(run_episode(envt, FixedGainPID(), cases[150]))
    check('controller_state_reset_between_episodes', reused == fresh)

    # 5. Old-vs-new fixed-action replay through the ORIGINAL runner code (all families) --------
    sys.path.insert(0, str(ROOT / 'outputs' / 'pid_robustness'))
    import run_robustness as old  # evidence module, imported read-only
    rng = np.random.default_rng(99)
    seq = np.column_stack([rng.uniform(-.3, .3, (600, 3)), rng.uniform(.4, .9, 600)])
    class Replay:
        def __init__(self, tr): self.k = 0
        def act(self, f, target):
            a = np.clip(seq[min(self.k, 599)], [-1, -1, -1, 0], [1, 1, 1, 1]); self.k += 1; return a
    orig_ctl = old.Controller
    old.Controller = Replay
    replay = {}
    try:
        # 2 upsets, loading control, +25% aft payload, pilot CG shift, payload step at 30 s, turbulence s0 and s7
        for idx in [0, 1, 100, 106, 107, 109, 110, 260]:
            sc = cases[idx]
            c = sc.extra['original_case']
            m_old, x_old = old.episode(c, save=False)
            log = run_episode(envt, ConstantPolicy(seq), sc)
            m_new = E.robustness_metrics(log)
            x_new = np.array(E.robustness_rows(log))
            replay[sc.name] = dict(metrics_equal=m_old == m_new, rows_equal=x_old.shape == x_new.shape and np.array_equal(x_old, x_new),
                                   termination=m_new['termination'], decisions=len(x_new))
    finally:
        old.Controller = orig_ctl
    check('fixed_action_replay_vs_original_runner', all(v['metrics_equal'] and v['rows_equal'] for v in replay.values()), cases=replay)

    # 6. Action-mode equivalence (normalized vs absolute) ------------------------------------
    sc = SC.baseline_regression_cases()['combined_steps']
    la = run_episode(C172AttitudeEnv(action_mode='absolute', record=True), FixedGainPID(), sc)
    en = C172AttitudeEnv(action_mode='normalized', record=True)
    class NormPID(FixedGainPID):
        action_mode = 'normalized'
        def act(self, obs, info):
            c = super().act(obs, info); return np.array([c[0], c[1], c[2], 2 * c[3] - 1])
    ln = run_episode(en, NormPID(), sc)
    ra, rn = np.array(E.baseline_rows(la)), np.array(E.baseline_rows(ln))
    diff = float(np.abs(ra - rn).max())
    check('normalized_vs_absolute_mode', ra.shape == rn.shape and diff <= 1e-9, max_abs_diff=diff)

    # 7. Random-action rollouts across families: validity, termination reasons, substep counts
    rng = np.random.default_rng(2026)
    env = C172AttitudeEnv(record=True)
    pool = ([('nominal_sampled', None)] * 10 + [(c.name, c) for c in cases[:20]] + [(c.name, c) for c in cases[100:110]]
            + [(c.name, c) for c in cases[250:270]])
    stops = Counter()
    problems = []
    clip_hits = Counter()
    n_steps = 0
    t0 = time.time()
    for k, (name, sc) in enumerate(pool):
        tr = rollout(env, lambda i, o, inf: rng.uniform(-1, 1, 4).astype(np.float32), seed=1000 + k, scenario=sc)
        stops[tr['stop']] += 1
        n_steps += tr['decisions']
        for o in tr['obs']:
            if not env.observation_space.contains(o) or not np.isfinite(o).all():
                problems.append((name, 'obs_invalid'))
                break
            for j in np.flatnonzero(np.abs(o) >= 10):
                clip_hits[beyond_disconnect.OBS_NAMES[j]] += 1
            if not 0 <= o[18] <= 1:
                problems.append((name, 'stall_warn_obs_out_of_[0,1]'))
                break
        if not np.isfinite(tr['rew']).all():
            problems.append((name, 'reward_nonfinite'))
        full = tr['substeps'][:-1] if tr['terminated'] else tr['substeps']
        if any(s != S.SUBSTEPS for s in full):
            problems.append((name, 'substep_count'))
        if tr['truncated'] and (tr['decisions'] != 600 or abs(tr['sim_time'] - 60) > 1e-9):
            problems.append((name, 'time_limit'))
        if tr['stop'] not in ('completed', 'ground_contact', 'nonfinite', 'simulator_failure', 'below_min_agl'):
            problems.append((name, 'unrecorded_stop'))
        if env.sim.fdm['simulation/sim-time-sec'] - tr['decisions'] * S.SUBSTEPS / S.PHYSICS_HZ > 1e-6 and not tr['terminated']:
            problems.append((name, 'sim_time_mismatch'))
    elapsed = time.time() - t0
    check('random_action_rollouts', not problems, episodes=len(pool), stop_reasons=dict(stops), problems=problems,
          obs_clip_hits=dict(clip_hits), decisions=n_steps)
    R['throughput'] = dict(decisions_per_s_single_env=round(n_steps / elapsed, 1),
                           physics_steps_per_s=round(n_steps * S.SUBSTEPS / elapsed, 1),
                           note='includes episode logging (record=True) and random-action generation')
    print('throughput', R['throughput'])

    # 8. Provisional reward discriminates a good from a bad trajectory (sanity only, not tuning)
    sc = SC.baseline_regression_cases()['heldout_00']
    def episode_return(policy, mode):
        e = C172AttitudeEnv(action_mode=mode)
        obs, info = e.reset(options={'scenario': sc}); policy.reset(info); tot = 0; done = False
        while not done:
            obs, r, te, trn, info = e.step(policy.act(obs, info)); tot += r; done = te or trn
        return tot
    class Rand:
        action_mode = 'normalized'
        def reset(self, info): self.g = np.random.default_rng(1)
        def act(self, o, i): return self.g.uniform(-1, 1, 4)
    pid_ret, rand_ret = episode_return(FixedGainPID(), 'absolute'), episode_return(Rand(), 'normalized')
    check('provisional_reward_prefers_pid_over_random', pid_ret > rand_ret, pid_return=round(pid_ret, 2), random_return=round(rand_ret, 2))

    R['all_passed'] = all(v['passed'] for v in R.values() if isinstance(v, dict) and 'passed' in v)
    (OUT / 'report.json').write_text(json.dumps(R, indent=2, default=str))
    print('ALL PASSED' if R['all_passed'] else 'SOME CHECKS FAILED')
    return 0 if R['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
