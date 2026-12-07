"""Beyond the Disconnect: live visual demo server.

  .venv\\Scripts\\python.exe demo\\server.py            (then open http://localhost:8765)

Each request simulates a fresh episode in the shared JSBSim environment (the same code, scenarios and frozen controllers as the
reported results) and returns its trajectory; the page plays it back in real time. Nothing here trains or re-selects anything.
"""
import json
import sys
import threading
import time
from dataclasses import replace
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'training'))
import numpy as np  # noqa: E402

from beyond_disconnect.env import C172AttitudeEnv  # noqa: E402
from beyond_disconnect.controllers import FixedGainPID  # noqa: E402
from beyond_disconnect.classical import ScriptedRecovery  # noqa: E402
from beyond_disconnect.scenarios import FAMILY_SAMPLERS  # noqa: E402

PORT = 8765
CONFIG = json.loads((Path(__file__).with_name('controllers.json')).read_text())
_CACHE, _LOCK = {}, threading.Lock()


def controller(key):
    spec = CONFIG['controllers'][key]
    if spec['kind'] == 'october':
        return FixedGainPID()
    if spec['kind'] == 'scripted':
        fr = json.loads((ROOT / spec['frozen']).read_text())
        return ScriptedRecovery(fr['tracker'], **fr['rec'])
    with _LOCK:
        if spec['run'] not in _CACHE:
            from common import load_run_policy
            rd = ROOT / 'runs' / spec['run']
            resel = rd / 'reselection.json'
            _CACHE[spec['run']] = (load_run_policy(spec['run'], json.loads(resel.read_text())['checkpoint'])
                                   if resel.exists() else load_run_policy(spec['run']))
        return _CACHE[spec['run']]


def scenario(family, seed, severity=None):
    rng = np.random.default_rng(int(seed))
    sc = FAMILY_SAMPLERS[family]()(rng)
    if family == 'turbulence' and severity is not None:
        sc = replace(sc, turbulence_severity=int(severity))
    return replace(sc, name=f'demo_{family}_{seed}')


def describe(sc):
    d = dict(family=sc.family)
    if sc.family == 'upset':
        d['start'] = f'bank {sc.upset_bank_deg:+.0f} deg, pitch {sc.upset_pitch_deg:+.0f} deg'
    if sc.family == 'turbulence':
        d['start'] = f'MIL-spec turbulence severity {sc.turbulence_severity}'
    if sc.family == 'loading':
        if sc.event_s and sc.event_s > 0:
            d['start'] = f'{sc.payload_lb:.0f} lb payload added at x={sc.payload_x_in:.0f} in at t={sc.event_s:.0f} s'
        elif sc.pilot_x_in is not None:
            d['start'] = f'pilot mass moved to x={sc.pilot_x_in:.0f} in (CG shift)'
        else:
            d['start'] = f'{sc.payload_lb:.0f} lb payload at x={sc.payload_x_in:.0f} in'
    if sc.family == 'nominal':
        d['start'] = 'calm air, bank and pitch command steps'
    return d


def fly(key, sc):
    pol = controller(key)
    env = C172AttitudeEnv(action_mode=pol.action_mode, record=True, **getattr(pol, 'env_kwargs', {}))
    obs, info = env.reset(options={'scenario': sc})
    pol.reset(info)
    tgt, done, t0 = [], False, time.time()
    while not done:
        tgt.append([float(x) for x in info['target_deg']])
        obs, r, te, tr, info = env.step(pol.act(obs, info))
        done = te or tr
    from beyond_disconnect.evaluation import robustness_metrics
    m = robustness_metrics(env.log)
    st = env.log['steps']
    smp = [s['samples'] for s in st]
    out = dict(
        t=[round(float(x[-1, 0]), 2) for x in smp],
        phi=[round(float(x[-1, 1]), 2) for x in smp], theta=[round(float(x[-1, 2]), 2) for x in smp],
        cas=[round(float(x[-1, 3]), 1) for x in smp], alt=[round(float(x[-1, 4]), 1) for x in smp],
        nz_max=[round(float(x[:, 5].max()), 3) for x in smp], nz_min=[round(float(x[:, 5].min()), 3) for x in smp],
        stall=[int(bool((x[:, 6] > 0).any() or (x[:, 7] > 0).any())) for x in smp],
        tb=[round(a[0], 2) for a in tgt], tp=[round(a[1], 2) for a in tgt],
        cmd=[[round(float(v), 3) for v in s['command']] for s in st],
        metrics={k: (None if v is None else bool(v) if isinstance(v, (bool, np.bool_)) else v if isinstance(v, str) else round(float(v), 3))
                 for k, v in m.items() if k in ('roll_rmse_deg', 'pitch_rmse_deg', 'peak_g', 'min_g', 'stall_s', 'outside_envelope_s',
                                                 'min_cas_kt', 'max_cas_kt', 'attitude_recovery_time_s', 'strict_recovery_success',
                                                 'max_altitude_loss_ft', 'termination')},
        compute_s=round(time.time() - t0, 2))
    cas = np.concatenate([x[:, 3] for x in smp])
    out['metrics'].update(min_cas_kt=round(float(cas.min()), 1), max_cas_kt=round(float(cas.max()), 1))
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(Path(__file__).parent), **k)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == '/api/config':
            return self._json(dict(controllers={k: dict(label=v['label'], note=v.get('note', ''), families=v['families'])
                                                for k, v in CONFIG['controllers'].items()}, defaults=CONFIG['defaults']))
        if u.path == '/api/run':
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                fam = q.get('family', 'nominal')
                sev = q.get('severity')
                sc = scenario(fam, int(q.get('seed', 1)), None if sev in (None, '') else int(sev))
                res = dict(scenario=describe(sc), seed=int(q.get('seed', 1)))
                for side in ('a', 'b'):
                    if q.get(side):
                        res[side] = dict(key=q[side], label=CONFIG['controllers'][q[side]]['label'], **fly(q[side], sc))
                return self._json(res)
            except Exception as e:  # report to the page instead of crashing the server
                return self._json(dict(error=f'{type(e).__name__}: {e}'), 500)
        return super().do_GET()


if __name__ == '__main__':
    print(f'Beyond the Disconnect demo on http://localhost:{PORT}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
