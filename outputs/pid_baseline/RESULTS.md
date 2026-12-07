# JSBSim PID baseline results

Executed October 26, 2026 with JSBSim 1.3.1. These are actual simulator measurements, not projected results.

## Protocol

C172P, calm atmosphere, default model loading, initial trim at 5000 ft MSL and 100 kt calibrated airspeed. Physics 120 Hz; control 10 Hz with 12 physics steps per action; 60 s per episode. Pitch targets are offsets from the computed trim pitch (0.38597 deg), not absolute level pitch. Each command segment lasts 10 s.

18 gain combinations were each tested on two tuning sequences (36 tuning episodes). The minimum training objective (roll RMSE + 2 times pitch RMSE + envelope time + early-termination penalty) selected outer attitude P gain 1.8 /s, roll rate P gain 1.5 and pitch rate P gain 1.2. Inner rate I gains are 0.25 times P and D gains 0.015 times P; D uses a low-pass filtered measurement derivative. Integrators use conditional anti-windup and clipping at +/-0.4. Desired rates are limited to 0.6 rad/s roll and 0.25 rad/s pitch. Surface commands are clipped to [-1,1]; throttle to [0,1]. Trim offsets remain in place.

Auxiliary controls: sideslip feedback plus yaw damping for rudder; speed PI for 100 kt throttle. The pitch-rate mapping uses cos(bank) with zero commanded Euler heading rate. No heading or altitude hold is implemented. This simplified mapping is intended for nominal attitudes, not inverted recovery.

Evaluation uses four named sequences plus 20 independently generated nominal command sequences (seed 20261026; bank uniform +/-30 deg, pitch offset uniform +/-5 deg). These sequences were not used to select gains. There is also one open-loop trim check and one repeated combined test for determinism. This is a nominal baseline experiment, not the planned 1000-episode robustness protocol.

## Measured results

| Test | Bank RMSE (deg) | Pitch RMSE (deg) | Altitude change (ft) | Peak g |
|---|---:|---:|---:|---:|
| trim_hold | 0.0028 | 0.0003 | 0.2 | 0.997 |
| roll_steps | 10.2434 | 1.2817 | -232.3 | 1.202 |
| pitch_steps | 0.1130 | 1.2965 | -9.6 | 1.466 |
| combined_steps | 7.5242 | 1.3798 | -156.5 | 1.484 |
| open_loop_trim | 0.0328 | 0.0015 | 0.3 | 0.997 |

Across the 20 random command episodes, mean episode bank RMSE was 4.283 deg and mean episode pitch RMSE was 1.032 deg. These are averages across command sequences, not independent training seeds.

RMSE includes every step transient. In the roll-steps test, bank RMSE over only the last 5 s of each segment was 0.656 deg; corresponding pitch RMSE was 1.483 deg.

All 24 controlled evaluation episodes lasted 60 s, with zero sampled stall warnings, zero envelope time and no surface-command saturation. Envelope time and peak g are checked at each physics step; stall-warning duration is conservatively counted in 0.1 s intervals containing any warning. Actuator histories are commands, not measured surface positions. Control total variation is the sum of absolute successive changes over all four command channels, without dividing by episode length.

## Verification and limitations

Positive +0.1 command pulses for 1 s changed bank by 5.506 deg and pitch by -4.120 deg respectively, confirming actuator signs. The repeated combined episode reproduced bank RMSE exactly.

Pitch tracking degrades in banked turns and the roll-steps case loses about 232 ft. This controller tracks attitude rather than altitude; these errors should remain visible in any RL comparison. Gain search selected the upper tested roll and outer gains; the tuning grid is a recorded initial budget, not evidence of optimal PID tuning. Do not tune further on these evaluation sequences.

Upsets, altered mass/CG, MIL-spec turbulence, gain scheduling and scripted recovery were not evaluated in this batch. Gymnasium check_env and the RL observation/action contract are also not implemented here. The runner is a direct JSBSim experiment, so future RL comparisons must reproduce this timing, initial trim, targets and scoring through a common interface. No RL superiority or aircraft safety conclusions follow.

## Reproduce

Run `run_baseline.py` using a Python environment with jsbsim, numpy and matplotlib installed. This overwrites the generated CSVs/configuration/plot in its own directory. The script records every tuning score, selected gains and evaluation command sequence. `verification.json` contains the separate actuator-sign and settled-window checks.

Files: metrics.csv contains per-episode summaries; each test CSV contains 10 Hz histories and 120 Hz interval safety summaries; configuration.json contains the exact commands and tuning budget; tracking.png contains the four named evaluations.
