"""Milestone 2: nominal PPO (SB3) on the shared C172P env, with periodic validation and the predeclared
checkpoint-selection rule from configs/nominal_gate_v1.json.

  .venv\\Scripts\\python.exe training\\train_ppo.py --seed 0 --timesteps 3000000 --run-name ppo_nominal_s0
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import sys
import time

import numpy as np
import torch

from common import ROOT, SB3Policy, close_pools, evaluate, evaluate_parallel, summarize
import gate as GT
from beyond_disconnect.env import REWARD_PRESETS, C172AttitudeEnv
from beyond_disconnect.scenarios import SAMPLERS
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

HP = dict(n_steps=1024, batch_size=512, n_epochs=10, gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
          clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5)
POLICY_KW = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.0)
ENV_KW = dict(action_mode='normalized')


def make_env(rank, reward, env_kw, sampler='nominal'):
    def _f():
        return C172AttitudeEnv(scenario_sampler=SAMPLERS[sampler](), reward_weights=reward, **env_kw)
    return _f


def source_hashes():
    files = sorted(list((ROOT / 'beyond_disconnect').glob('*.py')) + list((ROOT / 'training').glob('*.py'))
                   + sorted((ROOT / 'configs').glob('*.json')))
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


class RolloutThreadsCallback(BaseCallback):
    """One torch thread for rollout inference (batches of n_envs observations), the configured count for the update.
    Measured: rollout about 7% faster, and the trained parameters are bit-identical to 4 threads throughout."""

    def __init__(self, update_threads):
        super().__init__()
        self.update_threads = update_threads

    def _on_rollout_start(self):
        torch.set_num_threads(1)

    def _on_rollout_end(self):
        torch.set_num_threads(self.update_threads)

    def _on_step(self):
        return True


class BandRampCallback(BaseCallback):
    """Scale the v5+ band costs linearly from 0 to 1 over the first ramp_steps (set in every env before each rollout)."""

    def __init__(self, ramp_steps):
        super().__init__()
        self.ramp_steps = ramp_steps

    def _on_rollout_start(self):
        f = min(1.0, self.num_timesteps / self.ramp_steps)
        self.training_env.env_method('set_band_ramp', f)
        self.logger.record('train/band_ramp', f)

    def _on_step(self):
        return True


class ValidationCallback(BaseCallback):
    def __init__(self, run_dir, every, pid_val, env_kw, val_workers=0):
        super().__init__()
        self.val_workers = val_workers
        self.env_kw = env_kw
        self.run_dir, self.every, self.pid = run_dir, every, pid_val
        self.val_set = GT.scenario_set('validation')
        self.next_eval = every
        self.best = None
        self.status = None
        self.records = []
        self.last_eval = 0
        self.t0 = time.time()

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.evaluate_now()
        return True

    def evaluate_now(self):
        steps = self.num_timesteps
        self.last_eval = steps
        ck = self.run_dir / 'checkpoints' / f'ckpt_{steps:08d}.zip'
        self.model.save(ck)
        self.training_env.save(str(self.run_dir / 'checkpoints' / f'vecnormalize_{steps:08d}.pkl'))
        ms = evaluate_parallel(SB3Policy(self.model, env_kwargs=self.env_kw), self.val_set, processes=self.val_workers)
        s = summarize(ms)
        g = GT.gate(s, ms, self.pid)
        rec = dict(timesteps=steps, elapsed_s=round(time.time() - self.t0, 1), checkpoint=str(ck.relative_to(ROOT)),
                   summary=s, gate=g)
        with (self.run_dir / 'validation_log.jsonl').open('a') as h:
            h.write(json.dumps(rec) + '\n')
        self.records.append(rec)
        sel, self.status = GT.select(self.records)  # the active gate's declared selection rule
        better = self.best is None or sel['timesteps'] != self.best['timesteps']
        if better:
            self.best = sel
            shutil.copy(ROOT / sel['checkpoint'], self.run_dir / 'selected_checkpoint.zip')
        if 'families' in g:  # Milestone 4 gates: one line per family
            fam = '  '.join(f"{f}: bank {v['roll_rmse_deg']:.2f} pitch {v['pitch_rmse_deg']:.2f} g {v['worst_min_g']:.2f}-{v['worst_peak_g']:.2f}"
                            f" cas {v['min_cas_kt']:.0f}-{v['max_cas_kt']:.0f} thr {v['tv_throttle']:.2f}"
                            + (f" strict {v['strict_successes']}/{v['n']} (PID {self.pid[f]['strict_successes']})" if f == 'upset' else '')
                            for f, v in g['families'].items())
            fails = [k.split('_')[0] for k, v in g['criteria'].items() if not v]
            print(f"[val] {steps:>9d} steps {rec['elapsed_s']:7.0f}s  {fam}  done {s['completed']}/{s['n']}  fails {fails}"
                  f"  gate {'PASS' if g['passed'] else 'fail'}{'  *selected (' + self.status + ')' if better else ''}", flush=True)
            return
        print(f"[val] {steps:>9d} steps {rec['elapsed_s']:7.0f}s  bank {s['roll_rmse_deg']:6.2f} (PID {self.pid['roll_rmse_deg']:.2f})"
              f"  pitch {s['pitch_rmse_deg']:5.2f} (PID {self.pid['pitch_rmse_deg']:.2f})  done {s['completed']}/{s['n']}"
              f"  peak_g {s['worst_peak_g']:4.2f}  env_s {s['total_outside_envelope_s']:5.1f}  cas {s['min_cas_kt']:.0f}-{s['max_cas_kt']:.0f}"
              f"  min_g {g['worst_min_g']:4.2f}  margin {'ok' if g.get('margin_ok', True) else 'no'}  safety {'ok' if g['safety_ok'] else 'NO'}  gate {'PASS' if g['passed'] else 'fail'}{'  *selected (' + self.status + ')' if better else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timesteps', type=int, default=3_000_000)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--eval-every', type=int, default=250_000)
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--torch-threads', type=int, default=4)
    ap.add_argument('--reward', default='v1', choices=sorted(REWARD_PRESETS))
    ap.add_argument('--gate', default='nominal_gate_v1')
    ap.add_argument('--initial-prev-action', default='zeros', choices=['zeros', 'trim'])
    ap.add_argument('--lr-schedule', default='constant', choices=['constant', 'linear'])
    ap.add_argument('--band-ramp-steps', type=int, default=0,
                    help='if > 0: the v5+ band costs ramp linearly from 0 to full over this many steps (0: full from the start)')
    ap.add_argument('--sampler', default='nominal', choices=sorted(SAMPLERS),
                    help='training scenario distribution (nominal; robust = nominal/loading/turbulence mixture; upset)')
    ap.add_argument('--val-workers', type=int, default=10,
                    help='processes for the periodic validation (results identical to serial; 0 or 1 = serial)')
    ap.add_argument('--pitch-reference-rate', type=float, default=0.0,
                    help='if > 0: rate-limited pitch reference (deg/s) in the env and observation contract btd-obs-v3')
    ap.add_argument('--obs-load-trend', action='store_true',
                    help='observation contract btd-obs-v4 (btd-obs-v3 plus five load-trend values; needs --pitch-reference-rate)')
    ap.add_argument('--residual-base', default=None, choices=['october'],
                    help='residual mode: the action is a bounded correction to the October PID command (btd-obs-r1)')
    ap.add_argument('--residual-scale', type=float, nargs=4, default=[0.3, 0.3, 0.3, 0.2])
    ap.add_argument('--residual-rate-units', default='residual', choices=['residual', 'command'])
    a = ap.parse_args()
    env_kw = dict(ENV_KW, initial_prev_action=a.initial_prev_action)
    if a.pitch_reference_rate > 0:
        env_kw.update(pitch_reference_rate_deg_s=a.pitch_reference_rate, obs_pitch_reference=True)
    if a.obs_load_trend:
        env_kw.update(obs_load_trend=True)
    if a.residual_base:
        env_kw.update(residual_base=a.residual_base, residual_scale=list(a.residual_scale))
        if a.residual_rate_units != 'residual':
            env_kw.update(residual_rate_units=a.residual_rate_units)
    policy_env_kw = {k: v for k, v in env_kw.items() if k != 'action_mode'}
    GT.use(a.gate)
    torch.set_num_threads(a.torch_threads)
    run_dir = ROOT / 'runs' / (a.run_name or f'ppo_nominal_s{a.seed}')
    if run_dir.exists():
        sys.exit(f'{run_dir} exists; choose a new --run-name (runs are never overwritten)')
    (run_dir / 'checkpoints').mkdir(parents=True)
    pid_val = GT.pid_reference('validation')
    cfg = dict(algorithm='PPO (stable-baselines3)', seed=a.seed, total_timesteps=a.timesteps, n_envs=a.n_envs,
               eval_every=a.eval_every, hyperparameters=dict(HP, learning_rate=HP['learning_rate'] if a.lr_schedule == 'constant'
                                                             else f"linear {HP['learning_rate']} -> 0"), policy_kwargs=POLICY_KW, env_kwargs=env_kw,
               band_ramp_steps=a.band_ramp_steps, val_workers=a.val_workers,
               speedups='cached JSBSim property nodes; parallel validation; lean step info in training workers; 1 torch thread during '
                        'rollouts (all verified bit-identical to the serial/full-info/4-thread code)',
               scenario_sampler='NominalCommandSampler(bank_deg=30, pitch_deg=5, segments=4)' if a.sampler == 'nominal' else a.sampler,
               obs_version=C172AttitudeEnv(**env_kw).obs_version, obs_names=C172AttitudeEnv(**env_kw).obs_names, reward_preset=a.reward, reward_weights=REWARD_PRESETS[a.reward],
               vecnormalize=dict(norm_obs=False, norm_reward=True, gamma=HP['gamma']), gate=GT.GATE['version'],
               pid_validation_reference=pid_val, source_sha256=source_hashes(),
               versions={p: md.version(p) for p in ['stable-baselines3', 'gymnasium', 'torch', 'numpy', 'jsbsim']},
               python=platform.python_version(), torch_threads=a.torch_threads, device='cpu',
               started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (run_dir / 'config.json').write_text(json.dumps(cfg, indent=2))

    venv = SubprocVecEnv([make_env(i, a.reward, dict(env_kw, lean_info=True), a.sampler) for i in range(a.n_envs)])
    venv.seed(a.seed)
    venv = VecNormalize(VecMonitor(venv, str(run_dir / 'monitor')), norm_obs=False, norm_reward=True, gamma=HP['gamma'])
    hp = dict(HP)
    if a.lr_schedule == 'linear':
        lr0 = HP['learning_rate']
        hp['learning_rate'] = lambda progress_remaining: lr0 * progress_remaining
    model = PPO('MlpPolicy', venv, seed=a.seed, device='cpu', verbose=0, policy_kwargs=POLICY_KW, **hp)
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(str(run_dir / 'sb3_log'), ['csv', 'tensorboard']))
    cb = ValidationCallback(run_dir, a.eval_every, pid_val, policy_env_kw, val_workers=a.val_workers)
    t0 = time.time()
    callbacks = ([BandRampCallback(a.band_ramp_steps)] if a.band_ramp_steps > 0 else []) + [cb, RolloutThreadsCallback(a.torch_threads)]
    model.learn(a.timesteps, callback=callbacks)
    if model.num_timesteps - cb.last_eval > 100_000:  # evaluate the final policy unless an evaluation just ran
        cb.evaluate_now()
    elapsed = time.time() - t0
    model.save(run_dir / 'final_model.zip')
    venv.save(str(run_dir / 'vecnormalize_final.pkl'))
    venv.close()
    close_pools()

    # reload the selected checkpoint and confirm it reproduces its validation metrics exactly
    loaded = PPO.load(run_dir / 'selected_checkpoint.zip', device='cpu')
    s2 = summarize(evaluate(SB3Policy(loaded, env_kwargs=cb.env_kw), GT.scenario_set('validation')))
    reload_ok = all(s2[k] == cb.best['summary'][k] for k in ['roll_rmse_deg', 'pitch_rmse_deg', 'worst_peak_g'])
    out = dict(total_timesteps=model.num_timesteps, total_decisions=model.num_timesteps,
               simulated_hours=round(model.num_timesteps / 10 / 3600, 2), elapsed_s=round(elapsed, 1),
               decisions_per_s=round(model.num_timesteps / elapsed, 1), selected=cb.best, selection_status=cb.status,
               selected_reload_reproduces_validation=reload_ok, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (run_dir / 'summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != 'selected'}, indent=2))
    print('selected', cb.best['timesteps'], cb.status, 'gate', cb.best['gate'])


if __name__ == '__main__':
    main()
