"""Milestone 3 acceptance check: ParamPID with the October parameters (every feature off) must reproduce FixedGainPID bit for
bit, on the 24 recorded nominal cases, the 270 recorded off-nominal cases and 40 sampled turbulence/loading/upset episodes;
ScriptedRecovery must equal its tracker on every nominal case (no trigger). Writes verification/m3_checks/result.json."""
import json
import sys
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def commands(args):
    from beyond_disconnect.env import C172AttitudeEnv
    from beyond_disconnect.controllers import FixedGainPID
    from beyond_disconnect.classical import ParamPID, ScriptedRecovery
    which, sc = args
    pol = {'fixed': FixedGainPID, 'param': ParamPID, 'scripted': ScriptedRecovery}[which]()
    env = C172AttitudeEnv(action_mode='absolute', record=True)
    obs, info = env.reset(options={'scenario': sc})
    pol.reset(info)
    out, done = [], False
    while not done:
        a = pol.act(obs, info)
        out.append(np.asarray(a, float))
        obs, r, te, tr, info = env.step(a)
        done = te or tr
    trig = getattr(pol, 'n_recoveries', 0)
    return np.array(out), trig


def main():
    from beyond_disconnect.scenarios import baseline_regression_cases, robustness_regression_cases, FAMILY_SAMPLERS
    cases = list(baseline_regression_cases().values()) + list(robustness_regression_cases())
    rng = np.random.default_rng(424242)
    for fam in ('turbulence', 'loading', 'upset'):
        smp = FAMILY_SAMPLERS[fam]()
        cases += [replace(smp(rng), name=f'm3check_{fam}_{i}') for i in range(14 if fam != 'upset' else 12)]
    with get_context('spawn').Pool(11) as pool:
        A = pool.map(commands, [('fixed', c) for c in cases])
        B = pool.map(commands, [('param', c) for c in cases])
        nominal = [c for c in cases if c.family in ("nominal", "loading", "turbulence")]
        C = pool.map(commands, [('scripted', c) for c in nominal])
    diffs = [float(np.abs(a[0] - b[0]).max()) if a[0].shape == b[0].shape else float('inf') for a, b in zip(A, B)]
    nom_idx = [cases.index(c) for c in nominal]
    sdiff = [float(np.abs(A[i][0] - c[0]).max()) if A[i][0].shape == c[0].shape else float('inf') for i, c in zip(nom_idx, C)]
    res = dict(n_cases=len(cases), param_vs_fixed_max_abs_diff=max(diffs), n_nominal_scripted=len(nominal),
               scripted_vs_fixed_on_nominal_max_abs_diff=max(sdiff) if sdiff else None,
               scripted_triggers_on_nominal=int(sum(c[1] for c in C)),
               passed=max(diffs) == 0.0 and (not sdiff or max(sdiff) == 0.0))
    out = ROOT / 'verification' / 'm3_checks'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == '__main__':
    main()
