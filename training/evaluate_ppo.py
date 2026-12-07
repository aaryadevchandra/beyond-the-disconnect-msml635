"""Locked final assessment of a run's selected checkpoint (configs/nominal_gate_v1.json).

Runs once per run directory: the 50-episode test set (never used for selection), the matched PID on the
same instances, and the 24 recorded nominal cases for historical comparison. Writes
runs/<run>/test_assessment/ and refuses to overwrite it.

  .venv\\Scripts\\python.exe training\\evaluate_ppo.py --run ppo_nominal_s0
"""
import argparse
import csv
import json
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT, FixedGainPID, SB3Policy, evaluate, load_run_policy, summarize  # noqa: E402
import gate as GT  # noqa: E402
from beyond_disconnect import scenarios as SC  # noqa: E402
from beyond_disconnect.env import C172AttitudeEnv, run_episode  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

FIELDS = ['name', 'termination', 'roll_rmse_deg', 'pitch_rmse_deg', 'peak_g', 'min_g', 'stall_s', 'outside_envelope_s',
          'min_cas_kt', 'max_cas_kt', 'max_altitude_loss_ft', 'final_altitude_change_ft', 'surface_saturation_fraction',
          'action_total_variation', 'tv_aileron', 'tv_elevator', 'tv_rudder', 'tv_throttle',
          'throttle_at_limit_fraction', 'max_roll_rate_deg_s', 'episode_return']


def write_csv(path, ms):
    with path.open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(ms)


def paired(ms_a, ms_b, key):
    d = np.array([a[key] - b[key] for a, b in zip(ms_a, ms_b)])
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return dict(mean_diff=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                ppo_better_episodes=int((d < 0).sum()), n=len(d))


def plot_learning(run, out):
    log = [json.loads(l) for l in (run / 'validation_log.jsonl').read_text().splitlines()]
    pid = json.loads((run / 'config.json').read_text())['pid_validation_reference']
    x = [r['timesteps'] / 1e6 for r in log]
    mon = list(csv.reader(open(run / 'monitor.monitor.csv')))[2:]
    rew = np.array([float(r[0]) for r in mon])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    k = max(1, len(rew) // 100)
    ax[0].plot(np.arange(len(rew)) * 600 / 1e6, rew, alpha=.25, lw=.5)
    ax[0].plot(np.arange(len(rew))[k - 1:] * 600 / 1e6, np.convolve(rew, np.ones(k) / k, 'valid'))
    ax[0].set_title('Training episode return (stochastic policy)'); ax[0].set_xlabel('decisions (M)')
    for j, (key, lab) in enumerate([('roll_rmse_deg', 'bank'), ('pitch_rmse_deg', 'pitch')]):
        a = ax[j + 1]
        a.plot(x, [r['summary'][key] for r in log], 'o-', label='PPO (deterministic)')
        a.axhline(pid[key], color='k', ls='--', label='PID')
        a.axhline(1.25 * pid[key], color='r', ls=':', label='gate (1.25 x PID)')
        safe = [r['gate']['safety_ok'] for r in log]
        a.scatter([xx for xx, s in zip(x, safe) if not s], [r['summary'][key] for r, s in zip(log, safe) if not s],
                  marker='x', color='r', s=60, zorder=3, label='safety criteria failed')
        a.set_yscale('log'); a.set_title(f'Validation mean {lab} RMSE (deg)'); a.set_xlabel('decisions (M)'); a.legend(fontsize=7)
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / 'learning_curves.png', dpi=130)


def plot_traj(policy, scenarios, out):
    fig, axes = plt.subplots(len(scenarios), 4, figsize=(18, 3.2 * len(scenarios)))
    for row, sc in enumerate(scenarios):
        for pol, mode, lab in [(FixedGainPID(), 'absolute', 'PID'), (policy, 'normalized', 'PPO')]:
            log = run_episode(C172AttitudeEnv(action_mode=mode, record=True, **getattr(pol, 'env_kwargs', {})), pol, sc)
            t = np.array([s['end_time_s'] for s in log['steps']])
            tgt = np.array([s['target_deg'] for s in log['steps']])
            e = log['steps']
            phi = [s['end_reads']['phi_deg'] for s in e]; th = [s['end_reads']['theta_deg'] for s in e]
            cas = [s['end_reads']['cas_kt'] for s in e]; cmd = np.array([s['command'] for s in e])
            if lab == 'PID':
                axes[row, 0].plot(t, tgt[:, 0], 'k--', lw=1, label='target'); axes[row, 1].plot(t, tgt[:, 1], 'k--', lw=1)
            axes[row, 0].plot(t, phi, label=lab); axes[row, 1].plot(t, th, label=lab); axes[row, 2].plot(t, cas, label=lab)
            for j, n in enumerate(['ail', 'elev', 'rud', 'thr']):
                axes[row, 3].plot(t, cmd[:, j], lw=.8, ls='-' if lab == 'PPO' else ':', label=f'{lab} {n}')
        for j, l in enumerate(['bank (deg)', 'pitch (deg)', 'CAS (kt)', 'commands']):
            axes[row, j].set_ylabel(l); axes[row, j].grid(alpha=.3)
        axes[row, 0].set_title(sc.name); axes[row, 0].legend(fontsize=7); axes[row, 3].legend(fontsize=6, ncol=2)
    for a in axes[-1]:
        a.set_xlabel('time (s)')
    fig.tight_layout(); fig.savefig(out / 'test_trajectories.png', dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--dry-run', action='store_true', help='debug the script on the validation set; test set untouched')
    ap.add_argument('--compare', nargs='*', default=[], help='other run names whose selected checkpoints are evaluated on the same set')
    a = ap.parse_args()
    run_cfg = json.loads((ROOT / 'runs' / a.run / 'config.json').read_text())
    GT.use(run_cfg.get('gate', 'nominal_gate_v1'))
    run = ROOT / 'runs' / a.run
    out = run / ('test_assessment_DRYRUN_validation' if a.dry_run else 'test_assessment')
    if out.exists():
        sys.exit(f'{out} exists: the locked test assessment has already been run for this checkpoint')
    out.mkdir()
    summ = json.loads((run / 'summary.json').read_text())
    policy = load_run_policy(a.run)

    test = GT.scenario_set('validation' if a.dry_run else 'test')
    ppo_t, pid_t = evaluate(policy, test), evaluate(FixedGainPID(), test)
    s_ppo, s_pid = summarize(ppo_t), summarize(pid_t)
    others = {}
    for other in a.compare:
        om = evaluate(load_run_policy(other), test)
        others[other] = dict(summary=summarize(om), gate_criteria=GT.gate(summarize(om), om, s_pid))
        write_csv(out / f'test_{other}.csv', om)
    reg = list(SC.baseline_regression_cases().values())
    ppo_r, pid_r = evaluate(policy, reg), evaluate(FixedGainPID(), reg)
    res = dict(run=a.run, selected_checkpoint=summ['selected']['checkpoint'], selected_timesteps=summ['selected']['timesteps'],
               validation_gate=summ['selected']['gate'],
               selection_status=summ.get('selection_status', 'selected'),
               test=dict(ppo=s_ppo, pid=s_pid, gate_criteria_on_test=GT.gate(s_ppo, ppo_t, s_pid),
                         paired_bank_rmse=paired(ppo_t, pid_t, 'roll_rmse_deg'),
                         paired_pitch_rmse=paired(ppo_t, pid_t, 'pitch_rmse_deg')),
               recorded_nominal_regression=dict(ppo=summarize(ppo_r), pid=summarize(pid_r)),
               gate_version=GT.GATE['version'], test_set_seed=GT.GATE['test_set']['rng_seed'], compared_runs=others,
               note='single training seed: pilot result; bootstrap CIs cover scenario sampling only, not training-seed variation')
    (out / 'assessment.json').write_text(json.dumps(res, indent=2))
    write_csv(out / 'test_ppo.csv', ppo_t); write_csv(out / 'test_pid.csv', pid_t)
    write_csv(out / 'regression_ppo.csv', ppo_r); write_csv(out / 'regression_pid.csv', pid_r)
    plot_learning(run, out)
    plot_traj(policy, [test[0], test[1], SC.baseline_regression_cases()['combined_steps']], out)
    for lab, s in [('PPO', s_ppo), ('PID', s_pid)] + [(k, v['summary']) for k, v in others.items()]:
        print(f"test {lab}: TV ail/elev/rud/thr {s['tv_aileron']:.2f}/{s['tv_elevator']:.2f}/{s['tv_rudder']:.2f}/{s['tv_throttle']:.2f}"
              f"  thr@limit {s['throttle_at_limit_fraction']:.3f}  max roll rate {s['max_roll_rate_deg_s']:.0f} deg/s")
        print(f"test {lab}: bank {s['roll_rmse_deg']:.3f}  pitch {s['pitch_rmse_deg']:.3f}  done {s['completed']}/{s['n']}  "
              f"peak_g {s['worst_peak_g']:.2f}  stall {s['total_stall_s']:.2f}  env {s['total_outside_envelope_s']:.2f}  "
              f"cas {s['min_cas_kt']:.1f}-{s['max_cas_kt']:.1f}  alt_loss {s['max_altitude_loss_ft']:.0f}  TV {s['action_total_variation']:.1f}  sat {s['surface_saturation_fraction']:.3f}")
    print('gate criteria on test', res['test']['gate_criteria_on_test'])
    print('paired bank', res['test']['paired_bank_rmse']); print('paired pitch', res['test']['paired_pitch_rmse'])
    r = res['recorded_nominal_regression']
    print('recorded 24 cases: PPO bank/pitch', round(r['ppo']['roll_rmse_deg'], 3), round(r['ppo']['pitch_rmse_deg'], 3),
          ' PID', round(r['pid']['roll_rmse_deg'], 3), round(r['pid']['pitch_rmse_deg'], 3))


if __name__ == '__main__':
    main()
