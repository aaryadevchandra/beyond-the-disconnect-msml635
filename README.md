# Beyond the Disconnect

Reinforcement learning (PPO) for Cessna 172P attitude control beyond an autopilot-disconnect envelope, in JSBSim, compared
with classical controllers under pre-declared, multi-seed test rules.

Aaryadev Chandra and Amogh Rajendra. The full write-up is [`report/RL_report.tex`](report/RL_report.tex) (pdfLaTeX, no BibTeX
needed); [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) is a plain-language explainer.

## Results (locked test, 100 fresh episodes per family, 3 training seeds)

| Family | Our controller | Reference | Seeds that win |
|---|---|---|---|
| Normal flight | Residual PPO + PID | October PID (strongest classical tracker found) | 3/3 |
| Mass/CG change | Residual PPO + PID | October PID | 3/3 |
| Turbulence | Residual PPO + PID | October PID | 2/3 (seed 0: throttle at a limit 1.23 % vs the 1 % rule) |
| Upsets (bank 90-135 deg) | Pure PPO | Scripted recovery state machine | 2/3 (all seeds recover 100/100) |

The residual controller lowers bank error by 0.32-0.57 deg and pitch error by 0.18-0.46 deg, with lower bank error in
every one of the 900 paired test episodes. Recorded summaries: `runs/m4_residual_v3_aggregate.json`,
`runs/m4_upset_v2_aggregate.json`.

## Layout

| Path | Contents |
|---|---|
| `beyond_disconnect/` | Simulator wrapper (`sim.py`), scenario generators, Gymnasium environment and reward presets (`env.py`), October PID (`controllers.py`), tuned PID and scripted recovery (`classical.py`), metrics (`evaluation.py`) |
| `training/` | PPO training (`train_ppo.py`), gates and selection (`gate.py`), locked tests (`evaluate_ppo.py`, `evaluate_m4.py`, `evaluate_m3.py`), classical tuning (`tune_m3.py`), reward checks, seed aggregation |
| `configs/` | The 22 gate files: criteria, data splits, seeds and selection rules, each written before its training runs |
| `runs/` | Final models only: residual v3 (`ppo_res3_s0..2`), upset v2 (`ppo_u2_s0..2`), two pure-PPO models used by the demo (`ppo_v9_s1`, `ppo_m4r2_s1`), and the frozen classical parameters (`m3_tuning/*/frozen.json`) |
| `outputs/pid_baseline`, `outputs/pid_robustness` | The October 26 classical-controller evidence (configs, runners, recorded trajectories) that the environment reproduces bit-exactly. Read-only; `outputs/SHA256SUMS.txt` holds its hashes |
| `scripts/` | `reproduce_results.py` (re-flies the six final models on their locked test sets and checks every recorded number and pass/fail verdict), `reproduce_pid.py` (bit-exact reproduction of all 331 recorded episodes), `check_env.py`, `check_m3.py` |
| `tests/` | Fast regression tests |
| `demo/` | Browser demo (`server.py`, `index.html`) and the FlightGear 3D bridge (`flightgear_bridge.py`) |
| `report/` | Final report (LaTeX) and its figures |

## Setup

Python 3.10, then:

```
pip install jsbsim==1.3.1 numpy==2.2.6 "gymnasium==1.2.3" stable_baselines3==2.9.2 torch matplotlib pytest
```

Exact versions used: `requirements-lock.txt`. Results were produced on Windows with JSBSim 1.3.1; bit-exactness on other
platforms is untested.

## Reproduce

```
python -m pytest -q tests                  # fast regression suite
python scripts/reproduce_pid.py            # all 331 recorded PID episodes, bit-exact (writes verification/)
python scripts/check_env.py                # environment checks
python scripts/reproduce_results.py        # final locked-test results from the shipped models (no retraining)
python training/train_ppo.py --seed 0 --timesteps 4000000 --reward res3_robust --gate m4_residual_v3 \
    --sampler robust2 --initial-prev-action trim --lr-schedule linear --band-ramp-steps 1500000 \
    --pitch-reference-rate 5 --residual-base october --residual-rate-units command --run-name my_res3_s0
python training/evaluate_m4.py --run my_res3_s0   # one-time locked test of that run
python demo/server.py                      # browser demo at http://localhost:8765
python demo/flightgear_bridge.py --launch --fgfs "<path to fgfs>"   # 3D demo in FlightGear
```

Evidence check (from `outputs/`): `sha256sum -c --quiet SHA256SUMS.txt`.

Rules the code enforces: training refuses to overwrite a run directory, and each locked test runs once per run.

This repository holds only what is needed to run, verify and demo the project. The full research history (every training
run, validation log, locked-test record and milestone report) is kept in the original project repository.
