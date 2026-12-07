"""Shared helpers for Milestone 2: policy adapters and matched evaluation on scenario lists."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from beyond_disconnect import evaluation as E  # noqa: E402
from beyond_disconnect.controllers import FixedGainPID  # noqa: E402
from beyond_disconnect.env import C172AttitudeEnv  # noqa: E402


class SB3Policy:
    """Deterministic SB3 policy behind the shared controller interface (normalized actions)."""
    action_mode = 'normalized'

    def __init__(self, model, deterministic=True, env_kwargs=None):
        self.model, self.deterministic = model, deterministic
        self.env_kwargs = dict(env_kwargs or {})  # env options the policy was trained with (e.g. obs version)

    def reset(self, info):
        pass

    def act(self, obs, info):
        return self.model.predict(obs, deterministic=self.deterministic)[0]


class RandomPolicy:
    action_mode = 'normalized'

    def __init__(self, seed=0):
        self.seed = seed

    def reset(self, info):
        self.rng = np.random.default_rng(self.seed)

    def act(self, obs, info):
        return self.rng.uniform(-1, 1, 4)


class JitterPID(FixedGainPID):
    """PID plus alternating +/-amp aileron/elevator chatter: same tracking intent, rougher actions."""

    def __init__(self, amp=0.15, **kw):
        super().__init__(**kw)
        self.amp = amp

    def reset(self, info):
        super().reset(info)
        self.k = 0

    def act(self, obs, info):
        a = super().act(obs, info).copy()
        s = self.amp if self.k % 2 == 0 else -self.amp
        self.k += 1
        a[:2] = np.clip(a[:2] + s, -1, 1)
        return a


def load_run_policy(run_name, checkpoint='selected_checkpoint.zip'):
    """SB3 policy of a training run with the env options it was trained under."""
    import json
    from stable_baselines3 import PPO
    run = ROOT / 'runs' / run_name
    cfg = json.loads((run / 'config.json').read_text())
    kw = {k: v for k, v in cfg.get('env_kwargs', {}).items()
          if k in ('initial_prev_action', 'pitch_reference_rate_deg_s', 'obs_pitch_reference', 'obs_load_trend', 'residual_base',
                   'residual_scale', 'residual_rate_units')}
    return SB3Policy(PPO.load(run / checkpoint, device='cpu'), env_kwargs=kw)


def evaluate(policy, scenarios, reward_weights=None, env_kwargs=None):
    """Run each scenario once; return list of (robustness-convention metrics + episode return + reward terms)."""
    kw = dict(getattr(policy, 'env_kwargs', {}), **(env_kwargs or {}))
    env = C172AttitudeEnv(action_mode=policy.action_mode, record=True, reward_weights=reward_weights, **kw)
    out = []
    for sc in scenarios:
        obs, info = env.reset(options={'scenario': sc})
        policy.reset(info)
        ret, terms, done = 0.0, {}, False
        while not done:
            obs, r, te, tr, info = env.step(policy.act(obs, info))
            ret += r
            for k, v in info['reward_terms'].items():
                terms[k] = terms.get(k, 0.0) + v
            done = te or tr
        m = E.robustness_metrics(env.log)
        cas = np.concatenate([st['samples'][:, 3] for st in env.log['steps']])
        cmds = np.array([st['command'] for st in env.log['steps']])
        tv = np.abs(np.diff(cmds, axis=0)).sum(0)  # command units: surfaces [-1,1], throttle [0,1]
        phi = np.concatenate([st['samples'][:, 1] for st in env.log['steps']])
        m.update(episode_return=ret, reward_terms=terms, min_cas_kt=float(cas.min()), max_cas_kt=float(cas.max()),
                 surface_saturation_fraction=float(np.mean(np.abs(cmds[:, :3]) >= .999)),
                 tv_aileron=float(tv[0]), tv_elevator=float(tv[1]), tv_rudder=float(tv[2]), tv_throttle=float(tv[3]),
                 throttle_at_limit_fraction=float(np.mean((cmds[:, 3] <= .001) | (cmds[:, 3] >= .999))),
                 max_roll_rate_deg_s=float(np.abs(np.diff(phi)).max() * 120) if len(phi) > 1 else 0.0)
        out.append(m)
    return out


# ---------------------------------------------------------------- parallel evaluation
# Episodes are independent and deterministic, so evaluating them in worker processes gives the same per-episode results
# as evaluate(); results come back in scenario order. Workers use one torch thread each.
_POOL = {}


def _worker_init():
    import torch
    torch.set_num_threads(1)


def get_pool(processes):
    if processes not in _POOL:
        import multiprocessing as mp
        _POOL[processes] = mp.get_context('spawn').Pool(processes, initializer=_worker_init)
    return _POOL[processes]


def close_pools():
    for p in _POOL.values():
        p.close()
        p.join()
    _POOL.clear()


def _pack(policy):
    if isinstance(policy, SB3Policy):
        import io
        buf = io.BytesIO()
        policy.model.save(buf)
        return ('sb3', buf.getvalue(), policy.deterministic, policy.env_kwargs)
    return ('obj', policy)


_UNPACKED = {}


def _unpack(packed):
    if packed[0] == 'obj':
        return packed[1]
    import hashlib
    import io
    key = hashlib.sha256(packed[1]).hexdigest()
    if key not in _UNPACKED:
        from stable_baselines3 import PPO
        _UNPACKED.clear()
        _UNPACKED[key] = PPO.load(io.BytesIO(packed[1]), device='cpu')
    return SB3Policy(_UNPACKED[key], deterministic=packed[2], env_kwargs=packed[3])


def _eval_chunk(args):
    packed, scenarios, reward_weights, env_kwargs = args
    return evaluate(_unpack(packed), scenarios, reward_weights=reward_weights, env_kwargs=env_kwargs)


def evaluate_parallel(policy, scenarios, reward_weights=None, env_kwargs=None, processes=10):
    """Same results as evaluate(policy, scenarios, ...), computed in a pool of worker processes."""
    if processes <= 1 or len(scenarios) < 2:
        return evaluate(policy, scenarios, reward_weights, env_kwargs)
    scenarios = list(scenarios)
    n = min(processes, len(scenarios))
    bounds = [round(i * len(scenarios) / n) for i in range(n + 1)]
    packed = _pack(policy)
    jobs = [(packed, scenarios[a:b], reward_weights, env_kwargs) for a, b in zip(bounds, bounds[1:])]
    return [m for chunk in get_pool(processes).map(_eval_chunk, jobs) for m in chunk]


def summarize(ms):
    keys = ['roll_rmse_deg', 'pitch_rmse_deg', 'episode_return', 'peak_g', 'stall_s', 'outside_envelope_s',
            'max_altitude_loss_ft', 'action_total_variation', 'surface_saturation_fraction',
            'tv_aileron', 'tv_elevator', 'tv_rudder', 'tv_throttle', 'throttle_at_limit_fraction', 'max_roll_rate_deg_s']
    s = {k: float(np.mean([m[k] for m in ms])) for k in keys}
    s.update(n=len(ms), completed=sum(m['termination'] == 'completed' for m in ms),
             worst_peak_g=float(max(m['peak_g'] for m in ms)), total_stall_s=float(sum(m['stall_s'] for m in ms)),
             total_outside_envelope_s=float(sum(m['outside_envelope_s'] for m in ms)),
             min_cas_kt=float(min(m['min_cas_kt'] for m in ms)), max_cas_kt=float(max(m['max_cas_kt'] for m in ms)))
    return s


class ZeroResidual:
    """Residual-mode policy that adds nothing: the October PID itself, run through the residual env (reward checks)."""
    action_mode = 'normalized'

    def __init__(self, env_kwargs=None):
        self.env_kwargs = dict(env_kwargs or {})

    def reset(self, info):
        pass

    def act(self, obs, info):
        return np.zeros(4)


class NoiseResidual(ZeroResidual):
    """Residual-mode policy adding small independent Gaussian noise (sigma, in residual units) each decision."""

    def __init__(self, sigma, seed=0, env_kwargs=None):
        super().__init__(env_kwargs)
        self.sigma, self.seed, self.k = sigma, seed, 0

    def reset(self, info):
        self.k += 1
        self.rng = np.random.default_rng([self.seed, self.k])

    def act(self, obs, info):
        return np.clip(self.rng.normal(0, self.sigma, 4), -1, 1)
