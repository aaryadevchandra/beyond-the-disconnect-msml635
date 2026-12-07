"""Fast regression tests (about 10 s). The full 331-episode reproduction is scripts/reproduce_pid.py."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from beyond_disconnect import evaluation as E  # noqa: E402
from beyond_disconnect import scenarios as SC  # noqa: E402
from beyond_disconnect.controllers import FixedGainPID  # noqa: E402
from beyond_disconnect.env import OBS_NAMES, C172AttitudeEnv, run_episode  # noqa: E402

EVID = ROOT / 'outputs'


def _ref(path, name):
    return next(r for r in csv.DictReader(open(path, newline='')) if r['name'] == name)


def _same(ref: dict, new: dict):
    for k, v in ref.items():
        n = new[k]
        if v in ('', 'True', 'False') or k in ('name', 'family', 'termination'):
            assert ('' if n is None else str(n)) == v, k
        else:
            assert float(n) == float(v), (k, n, v)


@pytest.mark.parametrize('name', ['trim_hold', 'roll_steps', 'heldout_07'])
def test_nominal_pid_reproduces_exactly(name):
    env = C172AttitudeEnv(action_mode='absolute', record=True, terminate_below_agl_ft=100)
    log = run_episode(env, FixedGainPID(), SC.baseline_regression_cases()[name])
    _same(_ref(EVID / 'pid_baseline/metrics.csv', name), E.baseline_metrics(log, name))


@pytest.mark.parametrize('name', ['upset_000', 'upset_042', 'loading_plus25_x140', 'payload_step250', 'turb_s7_19'])
def test_offnominal_pid_reproduces_exactly(name):
    sc = next(c for c in SC.robustness_regression_cases() if c.name == name)
    env = C172AttitudeEnv(action_mode='absolute', record=True)
    log = run_episode(env, FixedGainPID(), sc)
    _same(_ref(EVID / 'pid_robustness/metrics.csv', name), E.robustness_metrics(log))


def test_case_generators_match_evidence():
    import json
    cfg = json.loads((EVID / 'pid_robustness/configuration.json').read_text())
    assert json.loads(json.dumps(SC.generate_robustness_cases())) == cfg['cases']
    cfg = json.loads((EVID / 'pid_baseline/configuration.json').read_text())
    assert {k: [list(x) for x in v] for k, v in SC.generate_baseline_commands().items()} == cfg['commands']


def test_spaces_and_episode_contract():
    env = C172AttitudeEnv()
    obs, info = env.reset(seed=3)
    assert obs.shape == (len(OBS_NAMES),) and env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    n = 0
    while True:
        obs, r, term, trunc, info = env.step(rng.uniform(-.2, .2, 4).astype(np.float32))
        n += 1
        assert env.observation_space.contains(obs) and np.isfinite(r)
        if term or trunc:
            break
        assert info['substeps'] == 12
    assert (trunc and n == 600 and info['stop'] == 'completed') or (term and info['stop'] != 'completed')


def test_seeded_reset_is_deterministic():
    env = C172AttitudeEnv()
    out = []
    for _ in range(2):
        o, _ = env.reset(seed=42)
        traj = [o]
        for k in range(150):
            traj.append(env.step(np.full(4, .1 * np.sin(k), np.float32))[0])
        out.append(np.array(traj))
    assert np.array_equal(out[0], out[1])

def test_pitch_reference_obs_v3():
    """btd-obs-v3: 20 values; the reference moves at most rate x 0.1 s per decision toward the pitch target; the option does
    not change the flight (identical PID trajectory with and without it); v9 reward scores pitch against the reference."""
    sc = SC.baseline_regression_cases()['pitch_steps']
    base = C172AttitudeEnv(action_mode='absolute', record=True, initial_prev_action='trim')
    v3 = C172AttitudeEnv(action_mode='absolute', record=True, initial_prev_action='trim', pitch_reference_rate_deg_s=5.0,
                         obs_pitch_reference=True, reward_weights='v9_reference')
    assert v3.obs_version == 'btd-obs-v3' and v3.observation_space.shape == (20,)
    a, b = run_episode(base, FixedGainPID(), sc), run_episode(v3, FixedGainPID(), sc)
    assert all(np.array_equal(x['samples'], y['samples']) for x, y in zip(a['steps'], b['steps']))
    obs, info = v3.reset(options={'scenario': sc})
    pid = FixedGainPID(); pid.reset(info)
    assert obs.shape == (20,) and info['state'] is not None
    ref, done = v3.pitch_ref, False
    while not done:
        obs, r, te, tr, info = v3.step(pid.act(obs, info)); done = te or tr
        assert abs(info['pitch_ref_deg'] - ref) <= 0.5 + 1e-12
        ref = info['pitch_ref_deg']
        assert np.isclose(obs[19], (np.radians(ref) - info['state']['theta_rad']) / (np.pi / 2), atol=1e-6)
    with pytest.raises(AssertionError):
        C172AttitudeEnv(reward_weights='v9_reference')

