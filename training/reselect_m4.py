"""Re-apply a run's (unchanged) checkpoint-selection rule after a gate amendment, by re-evaluating every saved validation
checkpoint on the validation set. Each re-evaluation must reproduce the logged validation summary exactly. Writes
runs/<run>/reselection.json and selected_checkpoint_amended.zip; the original summary.json and selected_checkpoint.zip are kept.

  .venv\\Scripts\\python.exe training\\reselect_m4.py --runs ppo_m4r_s0 ppo_m4r_s1 ppo_m4r_s2 --reason "m4_robust_v1 amendment 2"
"""
import argparse
import json
import shutil
import sys

from common import ROOT, close_pools, evaluate_parallel, load_run_policy, summarize
import gate as GT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--reason', required=True)
    a = ap.parse_args()
    for run in a.runs:
        rd = ROOT / 'runs' / run
        if (rd / 'reselection.json').exists():
            sys.exit(f'{rd / "reselection.json"} exists')
        if (rd / 'test_assessment_m4').exists():
            sys.exit(f'{run} already has a locked test; reselection must come before it')
        cfg = json.loads((rd / 'config.json').read_text())
        GT.use(cfg['gate'])
        val, pid = GT.scenario_set('validation'), GT.pid_reference('validation')
        recs = [json.loads(l) for l in open(rd / 'validation_log.jsonl')]
        new = []
        for r in recs:
            ck = r['checkpoint'].replace('\\', '/').split(f'runs/{run}/')[-1]
            ms = evaluate_parallel(load_run_policy(run, ck), val, processes=10)
            s = summarize(ms)
            assert s == r['summary'], f'{run} {r["timesteps"]}: re-evaluation does not reproduce the logged summary'
            new.append(dict(r, gate=GT.gate(s, ms, pid), original_gate_passed=r['gate']['passed']))
            print(run, r['timesteps'], 'reproduced; fails now', [k.split('_')[0] for k, v in new[-1]['gate']['criteria'].items() if not v], flush=True)
        sel, status = GT.select(new)
        orig = json.loads((rd / 'summary.json').read_text())
        shutil.copy(ROOT / sel['checkpoint'].replace('\\', '/'), rd / 'selected_checkpoint_amended.zip')
        out = dict(reason=a.reason, gate=cfg['gate'], original_selection=dict(timesteps=orig['selected']['timesteps'], status=orig['selection_status']),
                   selected_timesteps=sel['timesteps'], selection_status=status, checkpoint='selected_checkpoint_amended.zip',
                   all_evaluations_reproduced=True, records=[dict(timesteps=r['timesteps'], gate=r['gate']) for r in new])
        (rd / 'reselection.json').write_text(json.dumps(out, indent=2, default=float))
        print(run, 'reselected', sel['timesteps'], status, '(originally', orig['selected']['timesteps'], orig['selection_status'] + ')', flush=True)
    close_pools()


if __name__ == '__main__':
    main()
