"""Gymnasium attitude-control environment on the shared C172P simulator core.

Observation contract `btd-obs-v1` / `btd-obs-v2` (float32, 19 values, each clipped to [-10, 10]).
The two versions differ only in the previous-action entries at reset (env option initial_prev_action):
v1 = zeros, which is not a real previous command; v2 = the trim command that JSBSim actually holds after
trim (added November 26 after the v2_smooth policy started below trim throttle and sagged to ~90 kt).
Policies trained on one version must be evaluated with the same version.
  idx name                    raw source (info['state'] / target)       scaling
  0   bank_error              wrap(target_bank - phi) [rad]            / pi
  1   pitch_error             target_pitch - theta [rad]               / (pi/2)
  2   sin_phi                 sin(phi)                                  -
  3   cos_phi                 cos(phi)                                  -
  4   theta                   theta [rad]                               / (pi/2)
  5   p                       roll rate [rad/s]                         / 1
  6   q                       pitch rate [rad/s]                        / 1
  7   r                       yaw rate [rad/s]                          / 1
  8   alpha                   angle of attack [rad]                     / 0.35
  9   beta                    sideslip [rad]                            / 0.35
  10  cas_error               cas - 100 [kt]                            / 50
  11  nz                      load factor - 1 [g]                       / 3
  12  target_bank             [rad]                                     / pi
  13  target_pitch            [rad]                                     / (pi/2)
  14-17 previous_action       last applied command, normalized units    -  (at reset: zeros in btd-obs-v1;
                                (throttle 2t-1)                              trim command in btd-obs-v2)
  18  stall_warn              systems/stall-warn-norm                   clipped to [0, 1]
      (the raw JSBSim property is not bounded: values up to ~46 were seen in random-action tumbling;
       metrics only use stall_warn > 0, so the clip loses no scored information)
Contract `btd-obs-v3` (added Nov 27 for reward v9; env options obs_pitch_reference=True, pitch_reference_rate_deg_s set,
initial_prev_action='trim'): the 19 btd-obs-v2 values plus
  19  pitch_ref_error         pitch_ref - theta [rad]                   / (pi/2)
where pitch_ref is a rate-limited pitch reference: at reset it equals the pitch target; each decision it moves toward that
decision's pitch target by at most pitch_reference_rate_deg_s x 0.1 s. The raw target entries (1, 13) are unchanged, and task
metrics are still scored against the raw targets.
Contract `btd-obs-v4` (added Nov 28 for gate m4_robust_v4; env option obs_load_trend=True on top of btd-obs-v3): the 20
btd-obs-v3 values plus five load-trend values from the aircraft's own sensors (accelerometer, alpha vane, airspeed), so that a
memoryless policy sees how a gust is developing:
  20  nz_rate                 Nz now - Nz at the previous decision [g]  / 1
  21  alpha_rate              alpha now - alpha at the previous decision [rad] / 0.05
  22  cas_rate                CAS now - CAS at the previous decision [kt] / 5
  23  nz_peak_last            max Nz over the last decision's 12 physics steps - 1 [g] / 3
  24  nz_min_last             min Nz over the last decision's 12 physics steps - 1 [g] / 3
At reset the three rates are 0 and the peak/min entries equal the current Nz entry.
Residual mode (added Nov 28 for gate m4_residual_v1; env options residual_base='october', residual_scale=(sa, se, sr, st)):
the policy's action a in [-1, 1]^4 is a correction added to the October PID's absolute command at the same decision:
command = clip(PID command + residual_scale * a) to the actuator limits (throttle in absolute units). The PID runs inside the env on
the same per-decision info it gets as a stand-alone controller, so a = 0 reproduces the PID exactly. Observation contract
`btd-obs-r1` = the 20 btd-obs-v3 values plus the PID's command at this decision (normalized units, throttle 2t-1). The previous-
action entries stay the applied total command. Reward rate costs are charged on the residual a (not on the total command), so the
reward never pays the policy to cancel the PID's own control activity; the throttle-limit cost uses the applied throttle.
All values are additionally clipped to [-10, 10]; in random-action checks this happened only in
tumbling/ground-impact states (|r| up to ~20 rad/s, Nz down to ~-39 g), never under the PID.

Action modes:
  'normalized' (default, for RL): Box(-1, 1, (4,)). Surfaces pass through; throttle = (a + 1) / 2.
  'absolute' (classical/regression): Box([-1,-1,-1,0], [1,1,1,1]) commands as sent to JSBSim.
Both are clipped to the same actuator limits by the simulator core. Commands are absolute, not offsets
from trim; nominal trim is reported in info['trim'] at reset (it is the same for every episode).

Episode semantics: truncated=True after 600 decisions (administrative time limit). terminated=True on
simulator failure, nonfinite state, ground contact, or the optional below-AGL rule. Load-factor and
stall exceedances are logged, never terminal, so evaluation stays comparable to the PID evidence.

Reward (`provisional_reward`) is a starting point only: weights are untested and will change during
Milestone 2. Task metrics (beyond_disconnect.evaluation) never depend on it.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import sim as S
from .scenarios import NominalCommandSampler, Scenario

OBS_VERSION = 'btd-obs-v1'
OBS_NAMES = ('bank_error', 'pitch_error', 'sin_phi', 'cos_phi', 'theta', 'p', 'q', 'r', 'alpha', 'beta',
             'cas_error', 'nz', 'target_bank', 'target_pitch',
             'prev_aileron', 'prev_elevator', 'prev_rudder', 'prev_throttle', 'stall_warn')
OBS_NAMES_V3 = OBS_NAMES + ('pitch_ref_error',)
OBS_NAMES_V4 = OBS_NAMES_V3 + ('nz_rate', 'alpha_rate', 'cas_rate', 'nz_peak_last', 'nz_min_last')
OBS_NAMES_R1 = OBS_NAMES_V3 + ('pid_aileron', 'pid_elevator', 'pid_rudder', 'pid_throttle')
OBS_CLIP = 10.0

DEFAULT_REWARD = dict(
    bank_scale_deg=10.0,       # tracking term exp(-(e_bank/scale)^2 - (e_pitch/scale)^2), in [0, 1]
    pitch_scale_deg=5.0,
    action_change_weight=0.05,  # x sum |a_t - a_{t-1}| in normalized units
    stall_weight=1.0,           # x fraction of physics steps with stall warning/hysteresis
    overload_weight=1.0,        # x max(0, peak Nz - 3.8) [g]
    # Speed term strengthened after the Nov 26 smoke run (0.1 with a 30 kt scale let PPO trade airspeed for
    # tracking: CAS fell to 66 kt after 65k steps). Gate criteria were not changed.
    speed_weight=0.5,           # x min(1, (|cas - 100| / speed_scale_kt)^2)
    speed_scale_kt=15.0,
    termination_penalty=10.0,   # once, on terminated (not on truncation)
)

# Reward presets. 'v1' is exactly what runs/ppo_nominal_s0 trained on. 'v2_smooth' replaces the uniform
# action-change cost with per-actuator L1 rate costs, because the v1 pilot moved rudder about 20x and throttle
# about 15x as much as the PID. L1 rewards holding a control still, then moving it decisively. Rate costs
# skip the first decision, where prev_action is the zero vector by the observation contract, not a real
# previous command.
SMOOTH_REWARD_V2 = dict(
    DEFAULT_REWARD,
    action_change_weight=0.0,
    action_rate_weights=(0.3, 1.0, 2.0, 2.0),  # aileron, elevator, rudder, throttle; x |a_t - a_{t-1}| (normalized units)
)
# 'v3_smooth_load' adds a soft load-factor cost well inside the 3.8 g limit: the v2_smooth policy's brief
# elevator spikes at command steps reached 2.17 g on test (gate ceiling 2.0 g), and nothing below 3.8 g was
# penalised. Per decision: load_soft_weight x [max(0, peak Nz - high) + max(0, low - min Nz)] over the 12
# physics steps. Nominal-flight preset only: upset recovery legitimately needs ~3 g and will need its own.
SMOOTH_LOAD_REWARD_V3 = dict(SMOOTH_REWARD_V2, load_soft_weight=5.0, load_soft_high_g=1.5, load_soft_low_g=0.5)
# 'v5_load_speed_band' keeps v3 and adds two quadratic band costs, because under v3 all three v4 seeds dipped below
# the 0.3 g floor (to 0.08 g) as they learned to track, and seed 2 crept to 118 kt. The v3 costs are too weak to stop this:
# a 0.2 g dip costs 1.5 for one decision, while the old speed term saturates at 0.5 beyond 15 kt. Per decision:
#   load_band_weight x [(max(0, low_g - min Nz) / scale)^2 + (max(0, peak Nz - high_g) / scale)^2]
#     with low 0.6 g and high 1.7 g, just outside the reference PID (min 0.53-0.55 g, peak <= 1.61 g on the v4 sets);
#     a 0.3 g dip costs 22.5 and a 0.2 g dip 40, against at most 1 for tracking per decision;
#   speed_band_weight x (max(0, |CAS - 100| - deadband) / scale)^2: 110 kt costs 1, 115 kt 4.
# Each band term is capped at 100 per decision (load beyond ~0 g / 2.3 g, speed beyond +/-21 kt), so that
# exploration excursions (random actions scored about -1e6 uncapped) do not swamp the reward normaliser.
# Nominal-flight preset only (like v3): upset recovery needs ~3 g.
LOAD_SPEED_BAND_REWARD_V5 = dict(SMOOTH_LOAD_REWARD_V3, load_band_weight=10.0, load_band_low_g=0.6, load_band_high_g=1.7,
                                 load_band_scale_g=0.2, speed_band_weight=1.0, speed_band_deadband_kt=5.0,
                                 speed_band_scale_kt=5.0, band_cap=100.0)
# 'v6_balanced' sits between v4 (v3 reward: tracks well, dips to 0.08 g, creeps to 118 kt) and v5 (no dips, but all three
# seeds settled on banking about a quarter of the command). Changes from v5:
#   - the load band starts later but rises more steeply, capped at 30 (v5: 0.6-1.7 g, scale 0.2, cap 100): 0.45-1.8 g, weight 6,
#     scale 0.1 g. Ordinary pushovers to 0.5-0.6 g cost nothing; 0.35 g costs 6, 0.3 g 13.5, 0.25 g 24, below ~0.23 g 30 (cap);
#     1.9 g costs 6, 2.0 g 24.
#   - speed band beyond +/-6 kt, weight 1, scale 5 kt (108 kt costs 0.16, 110 kt 0.64, 115 kt 3.24);
#   (Two earlier v6 drafts failed the reward check because v4's low-g or overspeed episodes still outscored the PID: see the
#   amendments in configs/nominal_gate_v6_balanced.json.)
#   - a second, wide tracking term 0.5 x exp(-(e_bank/30 deg)^2 - (e_pitch/15 deg)^2), so the reward still pulls toward the
#     command at large errors (the v1 term is nearly flat there: 0.11 at 15 deg bank error).
BALANCED_REWARD_V6 = dict(SMOOTH_LOAD_REWARD_V3, load_band_weight=6.0, load_band_low_g=0.45, load_band_high_g=1.8,
                          load_band_scale_g=0.1, speed_band_weight=1.0, speed_band_deadband_kt=6.0, speed_band_scale_kt=5.0,
                          band_cap=30.0, track_wide_weight=0.5, track_wide_bank_deg=30.0, track_wide_pitch_deg=15.0)
# 'v8_targeted' keeps v6 and targets the narrow v7 failures (v7 = v6 with the band costs ramped in during training): late
# checkpoints of every v7 seed dipped to 0.30-0.39 g (selection margin 0.4 g), one seed moved the throttle about 2.8x the
# PID's and held it at a limit 4-7% of decisions, and two seeds left 90-110 kt on both sides (80.5-113.3 kt). Changes:
#   - load band starts at 0.5 g (v6: 0.45): 0.4 g costs 6, 0.35 g 13.5, 0.3 g 24;
#   - speed_edge: speed_edge_weight x (max(0, |CAS - 100| - 7 kt) / 2 kt)^2, ramped like the band terms
#     (91/109 kt cost 3, 90/110 kt 6.75, 88/112 kt 18.75), on top of the v6 speed band; speed_band + speed_edge share one
#     band_cap of 30 per decision (amended after the first v8 reward check, before any v8 training: with separate caps
#     random actions scored -36,823, below the declared -32,053 bound);
#   - throttle_extra: 2 x |throttle change| (normalized units; total throttle rate weight 4, was 2), not ramped;
#   - throttle_limit: 1 per decision while the applied throttle is <= 0.001 or >= 0.999 (the G8 definition), not ramped.
TARGETED_REWARD_V8 = dict(BALANCED_REWARD_V6, load_band_low_g=0.5, speed_edge_weight=3.0, speed_edge_deadband_kt=7.0,
                          speed_edge_scale_kt=2.0, throttle_extra_rate_weight=2.0, throttle_limit_weight=1.0)
# 'v9_reference' is v8_targeted with both tracking terms scoring pitch against a rate-limited pitch reference (env option
# pitch_reference_rate_deg_s; 5 deg/s in gate v9) instead of the raw step command. Diagnosis after v8: every dip below 0.4 g
# followed a ~9 deg pitch step down, flown at up to -15 deg/s (min 0.17 g) because the tracking term rewards reaching the step
# at once; at 100 kt staying above ~0.5 g limits the pitch-down rate to roughly 5 deg/s (the PID flies about -5 deg/s, min 0.50 g).
# Following the reference exactly costs about 0.53 deg pitch RMSE against the raw commands (PID 1.04 deg). Bank is unchanged.
REFERENCE_REWARD_V9 = dict(TARGETED_REWARD_V8, track_pitch_reference=True)
# 'v10_throttle' is v9_reference plus a strong throttle rate cost, ramped in with the band costs: ramp x 16 x |throttle change|
# (normalized units; total throttle rate weight 20 at full strength, v8/v9: 4). Under v9 the selected policies moved the throttle
# about 1.0 per episode (PID 0.55; G8 allows 2x PID) with medium-sized corrections at every manoeuvre, and that cost only about
# 8 of about 850 reward points. Ramped because a strong rate cost on exploration noise would dominate early learning.
THROTTLE_REWARD_V10 = dict(REFERENCE_REWARD_V9, throttle_rate_ramped_weight=16.0)
# 'u1_upset' (Milestone 4, upset recovery to wings level). Strict success needs 5 s within +/-10 deg, no stall, peak <= 3.8 g
# and no ground contact, and a recovery legitimately needs about 3 g, so the nominal load band (0.5-1.8 g) is not used.
# Terms: v1 tracking plus the 30/15 deg wide term and a 90/45 deg extra-wide term (a gradient from 135 deg bank); v2 rate
# costs; stall x5; soft load cost 10 x (peak - 3.3 g)+ and overload 20 x (peak - 3.8 g)+; no low-g cost (unloading is part
# of recovering from inverted flight); speed band beyond +/-40 kt (dives); crash -50.
# 'v9_robust' (Milestone 4 loading/turbulence training): v9_reference, but in turbulence episodes the load-band, soft-load,
# speed-band, speed-edge and throttle-limit terms are off. Gust loads and airspeed swings are not controllable: on 30 check
# episodes (severity 0-7) they cost the PID about 2,500 per episode under v9 (return -1,831). The turbulence criteria compare load
# and airspeed with the PID's own range instead. Tracking, rate, stall and 3.8 g overload costs still apply.
ROBUST_REWARD_V9R = dict(REFERENCE_REWARD_V9, family_overrides={'turbulence': dict(
    load_band_weight=0.0, load_soft_weight=0.0, speed_band_weight=0.0, speed_edge_weight=0.0, throttle_limit_weight=0.0)})
# 'r2_robust' (Milestone 4 loading/turbulence, second iteration; gate m4_robust_v2). Diagnosis of the m4_robust_v1 seeds on
# 100 fresh episodes per family (rng 781/782, not validation or test):
#   - turbulence: PPO's worst peaks 3.83-4.09 g against the PID's 3.60 g. The PID moves the elevator more (total variation 22.6
#     against 14) and damps gust loads better; PPO pulls harder just before its peaks. Under v9_robust nothing below 3.8 g is
#     penalised in turbulence. New turbulence-only term gust_load = 3 x ((peak Nz - 2.5 g)+ / 0.5 g)^2 per decision, ramped,
#     capped at 30 (3.0 g costs 3, 3.5 g 12, 4.0 g 27). The throttle-limit cost is restored in turbulence (it is controllable;
#     one v1 seed failed T8 on test).
#   - loading: two seeds crept to 110.4-110.6 kt with heavy forward payloads (throttle 0.83-0.93 against the PID's 0.72-0.75)
#     and one dipped to 0.276 g after a pitch step with the pilot mass aft. The speed edge starts at +/-6 kt (v8/v9: 7;
#     108 kt costs 3, 110 kt 12) and the load band at 0.55 g (v8/v9: 0.5; 0.45 g costs 6, 0.4 g 13.5, 0.35 g 24).
ROBUST_REWARD_R2_DRAFT1 = dict(REFERENCE_REWARD_V9, load_band_low_g=0.55, speed_edge_deadband_kt=6.0, family_overrides={'turbulence': dict(
    load_band_weight=0.0, load_soft_weight=0.0, speed_band_weight=0.0, speed_edge_weight=0.0,
    gust_load_weight=3.0, gust_load_high_g=2.5, gust_load_scale_g=0.5)})
# Amendment 2 to m4_robust_v2 (before any m4_robust_v2 training; the draft above is kept for the first reward check's
# reproducibility): the draft failed the amended R3 (0.525) and no gust-load strength passed both R2 and R3 while the full
# throttle-limit cost stayed on in turbulence (the PID saturates the throttle in severe gusts: -27.8 of its 32.5 R2 budget).
# r2_robust: gust_load from 2.25 g, weight 5 (2.75 g costs 5, 3.0 g 11.25, 3.25 g 20, cap 30 from ~3.47 g); throttle-limit
# cost 0.5 in turbulence (1 elsewhere).
ROBUST_REWARD_R2 = dict(REFERENCE_REWARD_V9, load_band_low_g=0.55, speed_edge_deadband_kt=6.0, family_overrides={'turbulence': dict(
    load_band_weight=0.0, load_soft_weight=0.0, speed_band_weight=0.0, speed_edge_weight=0.0, throttle_limit_weight=0.5,
    gust_load_weight=5.0, gust_load_high_g=2.25, gust_load_scale_g=0.5)})
# 'r3_robust' (Milestone 4 loading/turbulence, third iteration; gate m4_robust_v3). Loading terms are r2_robust's unchanged.
# Diagnosis of the m4_robust_v2 seeds on 300 fresh turbulence episodes (rng 785, not validation, test or check):
#   - PPO's peak exceeds the PID's on the same episode by more than 0.3 g in 6-19/300 episodes (up to +0.9 g), all at severity 7.
#     Its peaks lie between the PID's and a trim hold's (e.g. 4.27 g against PID 3.36 g and trim hold 4.79 g on one episode), and
#     in the second before its peak it moves the elevator about half as much as the PID: it does not pull harder, it damps less.
#     Elevator variation 12-15 per episode against the PID's 24. Under r2 the gust-load saving from damping like the PID (about
#     9-13 per episode) is roughly what the extra elevator rate cost would be, so the policy stops at a compromise.
#   - Airspeed tails: in PPO's worst overspeed episodes it holds throttle 0.4-0.6 where the PID has cut to 0.2-0.3 (throttle
#     variation 3 against the PID's 11). In turbulence nothing beyond the saturating base speed term (15 kt) is penalised.
# Changes, turbulence episodes only: elevator rate cost 0.3 (was 1.0; aileron 0.3), the extra throttle rate cost off (total
# throttle rate weight 2, was 4), and speed_tail = (max(0, |CAS - 100| - 25 kt) / 5 kt)^2 per decision, ramped, capped at 30
# (130/70 kt cost 1, 140 kt 9, 148 kt 23). gust_load and the 0.5 throttle-limit cost are unchanged.
ROBUST_REWARD_R3 = dict(ROBUST_REWARD_R2, family_overrides={'turbulence': dict(
    ROBUST_REWARD_R2['family_overrides']['turbulence'], action_rate_weights=(0.3, 0.3, 2.0, 2.0), throttle_extra_rate_weight=0.0,
    speed_tail_weight=1.0, speed_tail_deadband_kt=25.0, speed_tail_scale_kt=5.0)})
# 'res2_robust' (residual PPO, gate m4_residual_v2): r3_robust, plus in turbulence episodes a throttle-limit cost of 2 (r3: 0.5) and a
# stall cost of 5 (default 1). Residual v1 (r2_robust) inherited the PID's throttle saturation (T8: PID at a limit ~5 % of turbulence
# decisions, the rule allows 1 %), had more stall-warning time than the PID in turbulence (T4) and crept past the PID's airspeed range
# on validation (T6/T10; r3 adds the airspeed-tail cost).
RESIDUAL_REWARD_RES2 = dict(ROBUST_REWARD_R3, family_overrides={'turbulence': dict(
    ROBUST_REWARD_R3['family_overrides']['turbulence'], throttle_limit_weight=2.0, stall_weight=5.0)})
# 'res3_robust' (residual PPO, gate m4_residual_v3): res2_robust with, in turbulence episodes, the airspeed-tail weight 2 (res2: 1)
# and the stall cost 10 (res2: 5). Residual v2's misses were airspeed (validation margin by ~1.5 kt; one test episode 0.2 kt past
# T6), stall-warning time on validation (T4/T5), and one test gust episode at 4.23 g.
RESIDUAL_REWARD_RES3 = dict(RESIDUAL_REWARD_RES2, family_overrides={'turbulence': dict(
    RESIDUAL_REWARD_RES2['family_overrides']['turbulence'], speed_tail_weight=2.0, stall_weight=10.0)})
# 'res4_robust' (residual PPO, gate m4_residual_v4): res3_robust with the turbulence throttle-limit cost 4 (res3: 2). Residual v3 passed
# nominal 3/3 and loading 3/3; turbulence 2/3, seed 0 failing only T8 (throttle at a limit 1.23 % of decisions against the 1 % rule).
RESIDUAL_REWARD_RES4 = dict(RESIDUAL_REWARD_RES3, family_overrides={'turbulence': dict(
    RESIDUAL_REWARD_RES3['family_overrides']['turbulence'], throttle_limit_weight=4.0)})
UPSET_REWARD_U1 = dict(SMOOTH_REWARD_V2, stall_weight=5.0, overload_weight=20.0, termination_penalty=50.0,
                       load_soft_weight=10.0, load_soft_high_g=3.3, load_soft_low_g=-100.0,
                       track_wide_weight=0.5, track_wide_bank_deg=30.0, track_wide_pitch_deg=15.0,
                       track_xwide_weight=0.5, track_xwide_bank_deg=90.0, track_xwide_pitch_deg=45.0,
                       speed_band_weight=1.0, speed_band_deadband_kt=40.0, speed_band_scale_kt=10.0, band_cap=30.0)
# 'u2_upset' (gate m4_upset_v2; reference: the Milestone 3 scripted recovery): u1 plus a recovery-urgency cost of 0.5 per decision while
# bank or pitch is more than 10 deg from level, and a stronger soft load cost (20 x (peak - 3.2 g)+, u1: 10 x (peak - 3.3 g)+). The
# u1 policies matched the scripted recovery's strict successes (99-100/100 against 100) at about the same median recovery time
# (6.7-7.0 s against 6.74 s) with peaks of 3.78-3.92 g (the strict limit is 3.8 g; the scripted recovery peaked at 3.44 g).
UPSET_REWARD_U2 = dict(UPSET_REWARD_U1, load_soft_weight=20.0, load_soft_high_g=3.2, unrecovered_weight=0.5)
REWARD_PRESETS = {'v1': DEFAULT_REWARD, 'v2_smooth': SMOOTH_REWARD_V2, 'v3_smooth_load': SMOOTH_LOAD_REWARD_V3,
                  'v5_load_speed_band': LOAD_SPEED_BAND_REWARD_V5, 'v6_balanced': BALANCED_REWARD_V6,
                  'v8_targeted': TARGETED_REWARD_V8, 'v9_reference': REFERENCE_REWARD_V9,
                  'v10_throttle': THROTTLE_REWARD_V10, 'u1_upset': UPSET_REWARD_U1,
                  'v9_robust': ROBUST_REWARD_V9R, 'r2_robust': ROBUST_REWARD_R2,
                  'r2_robust_draft1': ROBUST_REWARD_R2_DRAFT1, 'r3_robust': ROBUST_REWARD_R3, 'res2_robust': RESIDUAL_REWARD_RES2,
                  'res3_robust': RESIDUAL_REWARD_RES3, 'u2_upset': UPSET_REWARD_U2,
                  'res4_robust': RESIDUAL_REWARD_RES4}
OBS_VERSIONS = {'zeros': 'btd-obs-v1', 'trim': 'btd-obs-v2'}


def wrap_pi(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def provisional_reward(step, state, action_norm, prev_action_norm, terminated, w, skip_first_rate_cost=True, band_factor=1.0,
                       pitch_ref_deg=None, rate_now=None, rate_prev=None):
    e_bank, e_pitch = (step['end_reads']['phi_deg'] - step['target_deg'][0] + 180) % 360 - 180, \
        step['end_reads']['theta_deg'] - (step['target_deg'][1] if pitch_ref_deg is None else pitch_ref_deg)
    track = math.exp(-(e_bank / w['bank_scale_deg']) ** 2 - (e_pitch / w['pitch_scale_deg']) ** 2)
    smp = step['samples']
    stall_frac = float(np.mean((smp[:, 6] > 0) | (smp[:, 7] > 0))) if len(smp) else 0.0
    peak = float(smp[:, 5].max()) if len(smp) else 0.0
    low = float(smp[:, 5].min()) if len(smp) else 1.0
    delta = np.abs(action_norm - prev_action_norm) if rate_now is None else np.abs(rate_now - rate_prev)  # residual mode: residual a
    if w.get('action_rate_weights') is not None:
        # with zeros as the reset prev_action (btd-obs-v1) the first delta is not a real command change
        change = 0.0 if (step['decision'] == 0 and skip_first_rate_cost) else float(np.dot(w['action_rate_weights'], delta))
    else:
        change = w['action_change_weight'] * float(delta.sum())
    terms = dict(
        tracking=track,
        action_change=-change,
        stall=-w['stall_weight'] * stall_frac,
        overload=-w['overload_weight'] * max(0.0, peak - S.LOAD_LIMIT_G),
        speed=-w['speed_weight'] * min(1.0, (abs(state['cas_kt'] - S.NOMINAL_CAS_KT) / w['speed_scale_kt']) ** 2),
        termination=-w['termination_penalty'] if terminated else 0.0,
    )
    if w.get('load_soft_weight'):
        terms['load_soft'] = -w['load_soft_weight'] * (max(0.0, peak - w['load_soft_high_g']) + max(0.0, w['load_soft_low_g'] - low))
    if w.get('track_wide_weight'):  # v6 onward
        terms['tracking_wide'] = w['track_wide_weight'] * math.exp(-(e_bank / w['track_wide_bank_deg']) ** 2
                                                                   - (e_pitch / w['track_wide_pitch_deg']) ** 2)
    if w.get('track_xwide_weight'):  # u1 onward
        terms['tracking_xwide'] = w['track_xwide_weight'] * math.exp(-(e_bank / w['track_xwide_bank_deg']) ** 2
                                                                     - (e_pitch / w['track_xwide_pitch_deg']) ** 2)
    if w.get('load_band_weight'):  # v5 onward; earlier presets never reach these lines
        sc = w['load_band_scale_g']
        terms['load_band'] = -band_factor * min(w['band_cap'], w['load_band_weight'] * ((max(0.0, w['load_band_low_g'] - low) / sc) ** 2
                                                                         + (max(0.0, peak - w['load_band_high_g']) / sc) ** 2))
    if w.get('speed_band_weight'):
        dv = max(0.0, abs(state['cas_kt'] - S.NOMINAL_CAS_KT) - w['speed_band_deadband_kt'])
        terms['speed_band'] = -band_factor * min(w['band_cap'], w['speed_band_weight'] * (dv / w['speed_band_scale_kt']) ** 2)
    if w.get('speed_edge_weight'):  # v8 onward
        # shares band_cap with speed_band: speed_band + speed_edge <= band_cap per decision (amendment before any v8 training)
        de = max(0.0, abs(state['cas_kt'] - S.NOMINAL_CAS_KT) - w['speed_edge_deadband_kt'])
        sb_raw = min(w['band_cap'], w['speed_band_weight'] * (dv / w['speed_band_scale_kt']) ** 2)
        terms['speed_edge'] = -band_factor * min(w['band_cap'] - sb_raw, w['speed_edge_weight'] * (de / w['speed_edge_scale_kt']) ** 2)
    if w.get('throttle_extra_rate_weight'):  # v8 onward
        terms['throttle_extra'] = 0.0 if (step['decision'] == 0 and skip_first_rate_cost) else \
            -w['throttle_extra_rate_weight'] * float(delta[3])
    if w.get('throttle_rate_ramped_weight'):  # v10 onward; ramped like the band terms
        terms['throttle_rate_ramped'] = 0.0 if (step['decision'] == 0 and skip_first_rate_cost) else \
            -band_factor * w['throttle_rate_ramped_weight'] * float(delta[3])
    if w.get('throttle_limit_weight'):  # v8 onward; applied throttle (a + 1) / 2 at a limit, as in the G8 metric
        t = (float(action_norm[3]) + 1.0) / 2.0
        terms['throttle_limit'] = -w['throttle_limit_weight'] * float(t <= .001 or t >= .999)
    if w.get('gust_load_weight'):  # r2 onward (turbulence episodes); ramped like the band terms, capped at band_cap
        terms['gust_load'] = -band_factor * min(w['band_cap'], w['gust_load_weight'] * (max(0.0, peak - w['gust_load_high_g'])
                                                                                      / w['gust_load_scale_g']) ** 2)
    if w.get('unrecovered_weight'):  # u2 onward: a cost per decision until bank and pitch are both within +/-10 deg of the target
        terms['unrecovered'] = -w['unrecovered_weight'] * float(abs(e_bank) > 10.0 or abs(e_pitch) > 10.0)
    if w.get('speed_tail_weight'):  # r3 onward (turbulence episodes); independent of speed_band/speed_edge; ramped, capped at band_cap
        dt = max(0.0, abs(state['cas_kt'] - S.NOMINAL_CAS_KT) - w['speed_tail_deadband_kt'])
        terms['speed_tail'] = -band_factor * min(w['band_cap'], w['speed_tail_weight'] * (dt / w['speed_tail_scale_kt']) ** 2)
    return sum(terms.values()), terms


class C172AttitudeEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, scenario_sampler=None, action_mode='normalized', reward_weights=None,
                 terminate_below_agl_ft=None, record=False, initial_prev_action='zeros', pitch_reference_rate_deg_s=None,
                 obs_pitch_reference=False, lean_info=False, obs_load_trend=False, residual_base=None, residual_scale=None,
                 residual_rate_units='residual'):
        assert action_mode in ('normalized', 'absolute')
        assert initial_prev_action in OBS_VERSIONS
        self.initial_prev_action = initial_prev_action
        self.obs_version = OBS_VERSIONS[initial_prev_action]
        self.pitch_reference_rate_deg_s = pitch_reference_rate_deg_s
        self.obs_pitch_reference = bool(obs_pitch_reference)
        if self.obs_pitch_reference:
            assert pitch_reference_rate_deg_s and initial_prev_action == 'trim', 'btd-obs-v3 needs a reference rate and trim prev_action'
            self.obs_version = 'btd-obs-v3'
        self.obs_names = OBS_NAMES_V3 if self.obs_pitch_reference else OBS_NAMES
        self.obs_load_trend = bool(obs_load_trend)
        if self.obs_load_trend:
            assert self.obs_pitch_reference, 'btd-obs-v4 extends btd-obs-v3'
            self.obs_version, self.obs_names = 'btd-obs-v4', OBS_NAMES_V4
        self._trend = None
        self.residual_base = residual_base
        if residual_base:
            assert residual_base == 'october' and action_mode == 'normalized' and self.obs_pitch_reference and not self.obs_load_trend
            from .controllers import FixedGainPID
            self.base = FixedGainPID()
            self.res_scale = np.asarray(residual_scale if residual_scale is not None else (0.3, 0.3, 0.3, 0.2), dtype=float)
            self.obs_version, self.obs_names = 'btd-obs-r1', OBS_NAMES_R1
            # 'residual' (m4_residual_v1): rate costs on a; 'command' (m4_residual_v2): on residual_scale x a, i.e. on the command change
            # the correction makes, so a correction costs what the same command change costs pure PPO
            assert residual_rate_units in ('residual', 'command')
            self.res_rate_k = np.ones(4) if residual_rate_units == 'residual' else self.res_scale
        self.pitch_ref = None
        # lean_info: step() returns an empty info dict (training workers only; nothing in training reads it, and pickling it
        # for every step was a measurable share of the rollout). Observations, rewards and dynamics are unchanged.
        self.lean_info = bool(lean_info)
        self.action_mode = action_mode
        self.sampler = scenario_sampler or NominalCommandSampler()
        if isinstance(reward_weights, str):
            reward_weights = REWARD_PRESETS[reward_weights]
        self.w = dict(DEFAULT_REWARD, **(reward_weights or {}))
        if self.w.get('track_pitch_reference'):
            assert pitch_reference_rate_deg_s, 'this reward preset needs env option pitch_reference_rate_deg_s'
        self.record = record
        self.sim = S.C172Simulator(terminate_below_agl_ft=terminate_below_agl_ft)
        if action_mode == 'normalized':
            self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(S.COMMAND_LOW.astype(np.float32), S.COMMAND_HIGH.astype(np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(len(self.obs_names),), dtype=np.float32)
        self.log = None
        self.band_ramp = 1.0  # training-time factor on the v5+ band terms (train_ppo.py --band-ramp-steps)

    def set_band_ramp(self, factor):
        self.band_ramp = float(factor)

    # ---------------------------------------------------------------- conversions
    def to_command(self, action):
        a = np.asarray(action, dtype=float)
        if self.action_mode == 'absolute':
            return a
        return np.array([a[0], a[1], a[2], (a[3] + 1) / 2])

    def to_normalized(self, command):
        c = np.asarray(command, dtype=float)
        return np.array([c[0], c[1], c[2], 2 * c[3] - 1])

    def _obs(self, state, target_deg, prev_action):
        tb, tp = math.radians(target_deg[0]), math.radians(target_deg[1])
        phi, th = state['phi_rad'], state['theta_rad']
        v = [wrap_pi(tb - phi) / math.pi, (tp - th) / (math.pi / 2), math.sin(phi), math.cos(phi), th / (math.pi / 2),
             state['p_rad_s'], state['q_rad_s'], state['r_rad_s'], state['alpha_rad'] / 0.35, state['beta_rad'] / 0.35,
             (state['cas_kt'] - S.NOMINAL_CAS_KT) / 50, (state['nz_g'] - 1) / 3, tb / math.pi, tp / (math.pi / 2),
             *prev_action, min(max(state['stall_warn'], 0.0), 1.0)]
        if self.obs_pitch_reference:
            v.append((math.radians(self.pitch_ref) - th) / (math.pi / 2))
        if self.obs_load_trend:
            v.extend(self._trend)
        if self.residual_base:
            v.extend(self.to_normalized(self._base_cmd))
        o = np.nan_to_num(np.array(v, dtype=np.float64), nan=0.0, posinf=OBS_CLIP, neginf=-OBS_CLIP)
        return np.clip(o, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def _info(self, state, target_deg):
        return dict(state=state, target_deg=target_deg, decision=self.sim.decision,
                    sim_time_s=self.sim.decision * S.DECISION_DT, trim=self.sim.trim.copy(),
                    scenario=self.sim.scenario.name, family=self.sim.scenario.family)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = (options or {}).get('scenario')
        if scenario is None:
            scenario = self.sampler(self.np_random)
        if scenario.family == 'turbulence' and scenario.sim_seed is None:
            from dataclasses import replace
            scenario = replace(scenario, sim_seed=int(self.np_random.integers(0, 2 ** 31 - 1)))
        assert isinstance(scenario, Scenario)
        self.reset_info = self.sim.reset(scenario)
        self.prev_action = np.zeros(4) if self.initial_prev_action == 'zeros' else self.to_normalized(self.sim.trim)
        state = self.sim.state()
        target = self.sim.target_deg()
        self.pitch_ref = float(target[1]) if self.pitch_reference_rate_deg_s else None
        if self.obs_load_trend:
            self._last = state
            self._trend = [0.0, 0.0, 0.0, (state['nz_g'] - 1) / 3, (state['nz_g'] - 1) / 3]
        if self.residual_base:
            binfo = self._info(state, target)
            self.base.reset(binfo)
            self._base_cmd = np.asarray(self.base.act(None, binfo), dtype=float)
            self.prev_res = np.zeros(4)
        # per-family reward overrides (v9_robust); presets without them use self.w unchanged
        ov = self.w.get('family_overrides', {}).get(scenario.family)
        self.w_ep = dict(self.w, **ov) if ov else self.w
        if self.record:
            self.log = dict(scenario=scenario, reset=self.reset_info, steps=[])
        info = self._info(state, target)
        info.update(initial=self.reset_info['initial'], nominal_weight_lb=self.reset_info['nominal_weight_lb'],
                    nominal_cg_in=self.reset_info['nominal_cg_in'], obs_version=self.obs_version)
        return self._obs(state, target, self.prev_action), info

    def step(self, action):
        if self.residual_base:
            res = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
            command = np.clip(self._base_cmd + self.res_scale * res, S.COMMAND_LOW, S.COMMAND_HIGH)
        else:
            command = self.to_command(action)
        step = self.sim.step(command)
        applied_norm = self.to_normalized(step['command'])
        state = self.sim.state()
        terminated = step['stop'] not in ('running', 'completed')
        truncated = step['stop'] == 'completed'
        if self.pitch_reference_rate_deg_s:  # move toward this decision's pitch target by at most rate x 0.1 s
            lim = self.pitch_reference_rate_deg_s * 0.1
            self.pitch_ref += min(lim, max(-lim, float(step['target_deg'][1]) - self.pitch_ref))
        reward, terms = provisional_reward(step, state, applied_norm, self.prev_action, terminated, self.w_ep,
                                           skip_first_rate_cost=self.initial_prev_action == 'zeros', band_factor=self.band_ramp,
                                           pitch_ref_deg=self.pitch_ref if self.w.get('track_pitch_reference') else None,
                                           rate_now=res * self.res_rate_k if self.residual_base else None,
                                           rate_prev=self.prev_res * self.res_rate_k if self.residual_base else None)
        self.prev_action = applied_norm
        if self.obs_load_trend:
            smp, lst = step['samples'], self._last
            pk, lo = (float(smp[:, 5].max()), float(smp[:, 5].min())) if len(smp) else (state['nz_g'], state['nz_g'])
            self._trend = [state['nz_g'] - lst['nz_g'], (state['alpha_rad'] - lst['alpha_rad']) / 0.05,
                           (state['cas_kt'] - lst['cas_kt']) / 5, (pk - 1) / 3, (lo - 1) / 3]
            self._last = state
        if self.record:
            self.log['steps'].append(step)
        target = self.sim.target_deg() if not (terminated or truncated) else step['target_deg']
        if self.residual_base:
            self.prev_res = res
            if not (terminated or truncated):
                self._base_cmd = np.asarray(self.base.act(None, self._info(state, target)), dtype=float)
        if self.lean_info:
            return self._obs(state, target, applied_norm), float(reward), terminated, truncated, {}
        info = self._info(state, target)
        info.update(reward_terms=terms, substeps=step['substeps_run'], stop=step['stop'], command=step['command'],
                    pitch_ref_deg=self.pitch_ref)
        return self._obs(state, target, applied_norm), float(reward), terminated, truncated, info


def run_episode(env, policy, scenario=None, seed=None):
    """Roll out one episode with a controller exposing reset(info)/act(obs, info). Returns the env log."""
    assert getattr(policy, 'action_mode', env.action_mode) == env.action_mode, 'policy/env action mode mismatch'
    obs, info = env.reset(seed=seed, options={'scenario': scenario} if scenario is not None else None)
    policy.reset(info)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy.act(obs, info))
        done = term or trunc
    return env.log
