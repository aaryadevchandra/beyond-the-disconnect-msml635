# How Beyond the Disconnect works

A plain-language walk through the whole project, from the physics up to the live demo. It explains what each piece does, why it is
built that way, and where it lives in the repo. Final numbers are in the README and in
`report/RL_report.tex`.

---

## 1. The idea in one minute

A normal autopilot only works inside a "safe" envelope. If the aircraft rolls past about 45°, pitches too far, or starts to stall,
the autopilot **disconnects** and hands a possibly upset aircraft back to the pilot. We asked whether a controller trained with
**reinforcement learning (RL)** can keep flying, or recover the aircraft, beyond that point. We also asked whether it beats classical
controllers when both are tested under identical conditions.

The whole project is one loop that runs ten times per simulated second:

```mermaid
flowchart LR
    S["Scenario<br/>(start state, commands,<br/>payload, turbulence)"] --> J["JSBSim Cessna 172P<br/>120 Hz physics"]
    J -->|"state every 0.1 s"| E["C172AttitudeEnv<br/>(Gymnasium)"]
    E -->|"observation<br/>(19-24 numbers)"| C["Controller<br/>PID / scripted / PPO / PPO+PID"]
    C -->|"aileron, elevator,<br/>rudder, throttle"| E
    E -->|"control command<br/>held for 12 physics steps"| J
    E --> L["Episode log"] --> M["Metrics<br/>(RMSE, g, airspeed, recovery)"]
```

Everything else is about deciding what goes in the **Controller** box and testing it fairly.

---

## 2. The simulator: JSBSim and the Cessna 172P

- **JSBSim 1.3.1** is an open-source flight-dynamics engine (FlightGear uses the same one). It computes forces, moments and motion
  from the aircraft's aerodynamic tables. We use its **Cessna 172P** model.
- **Timing:** the physics runs at **120 Hz**. The controller decides every **0.1 s (10 Hz)**, so each command is held for 12 physics
  steps. An episode lasts **60 s = 600 decisions**.
- **Start:** the aircraft is **trimmed** at 5,000 ft and 100 kt, meaning the control positions are set so that it flies straight and
  level with no input. Those trim positions are also the PID's neutral point.
- **Wrapper:** `beyond_disconnect/sim.py` (`C172Simulator`) owns one JSBSim instance. `reset(scenario)` trims, then applies
  the scenario: the upset attitude, payload and CG, and the turbulence settings. `step(command)` clips the command to the valid
  ranges, runs the 12 physics steps and records every physics sample (bank, pitch, airspeed, altitude, load factor, stall warning).
- **Bit-exact reproduction (Milestone 1).** In October the classical PID was evaluated with its own standalone scripts. The new
  shared code replays all **331** of those recorded episodes and gets **identical numbers (max difference 0.0)**. This proves the RL
  environment is the same physics the October evidence came from, so the comparisons are fair. Check it with
  `scripts/reproduce_pid.py` and `scripts/check_env.py`.

### The disconnect envelope (our study thresholds)
| Limit | Value |
|---|---|
| Bank | beyond ±45° |
| Pitch | above +25° or below −20° |
| Stall | stall warning active |

Leaving the envelope does **not** end the episode: the controller keeps flying. "Time outside the envelope" is just measured.

---

## 3. Scenarios: what each episode asks the aircraft to do

`beyond_disconnect/scenarios.py`. Every scenario is generated from a **seed**, so the same seed always gives the same episode.

| Family | What happens | The task |
|---|---|---|
| **Normal flight** | Calm air | Follow 6 bank/pitch commands of 10 s each (bank up to ±30°, pitch ±5° from trim); the first and last are level |
| **Mass/CG change** | One of: a static payload of 0-25 % of 1,880 lb anywhere along the cabin; the pilot moved fore or aft; or a 100-300 lb payload added mid-flight (at 10-40 s) | Same command tracking |
| **Turbulence** | MIL-spec (Dryden-type) turbulence, severity 0-7 (7 = severe) | Same command tracking |
| **Upset** | Starts at **90-135° bank** and **±35° pitch**, far outside the envelope | Get back to wings level and hold it |

Seeds are kept in a registry so that **test episodes are never seen in training or selection** (see §7).

---

## 4. The RL environment (the interface every controller uses)

`beyond_disconnect/env.py`, class `C172AttitudeEnv`, a standard **Gymnasium** environment.

### Observation: what the controller sees each 0.1 s
The base contract (`btd-obs-v1/v2`) has **19 numbers**, each scaled to roughly ±1 and clipped to ±10:

1. bank error and pitch error (target minus actual);
2. sin and cos of bank, and the pitch angle;
3. roll, pitch and yaw rates (p, q, r);
4. angle of attack and sideslip;
5. airspeed deviation from 100 kt, and load factor minus 1 g;
6. the current bank and pitch targets;
7. the previous action (4 values);
8. the stall warning (0-1).

Later versions add inputs:
- `btd-obs-v3` (20) adds a **smoothed pitch target**: the pitch command limited to change at 5°/s.
- `btd-obs-r1` (**24**, the final tracking controller) is v3 plus the **PID's own command** at this step, so PPO can see what the PID
  is about to do.

Each observation change is a new **contract version**, so old policies still load and run exactly as trained.

### Action: what the controller outputs
Four numbers in [−1, 1]: **aileron, elevator, rudder, throttle** (throttle is mapped to 0-1). Classical controllers can also
output the native ranges directly. Both modes give identical trajectories (tested).

### Episode end
- **Truncated** at 600 decisions (normal end).
- **Terminated** only on a real failure: hitting the ground, the simulator failing, or non-finite numbers.
- High loads and stalls are **penalised and logged, never terminal**, so the controller has to deal with them.

---

## 5. The controllers

### 5.1 October PID (classical baseline and tracking reference)
`beyond_disconnect/controllers.py`, `FixedGainPID`. A **cascade**:

1. An **outer loop** turns the attitude error into a desired roll or pitch *rate* (gain 1.8).
2. An **inner loop** (PID: proportional, integral, derivative) turns the rate error into aileron or elevator.
3. The rates are **limited** to 0.6 rad/s (roll) and 0.25 rad/s (pitch), like a real autopilot that refuses to manoeuvre hard.
4. The rudder damps sideslip and yaw (0.6·β − 0.08·r).
5. A speed **PI** loop on the throttle holds 100 kt.

It is deliberately gentle, which is why we built stronger baselines too.

### 5.2 Milestone 3: stronger classical baselines
`beyond_disconnect/classical.py`.
- **ParamPID:** the same structure with tunable gains, relaxed rate limits and **gain scheduling** (gains that change with airspeed
  and load). A declared random search (about 600 trials per variant) under the same pass rules as PPO found **nothing better** than
  the October PID. So the October PID stays the tracking reference.
- **Scripted recovery** (`ScriptedRecovery`): a hand-written state machine, tuned in Milestone 3, that follows standard upset-recovery
  technique:
  1. If bank or pitch is beyond a trigger (60° bank, +30°/−25° pitch), switch from tracking to **recover**.
  2. **Unload** while steeply banked (hold about 0.5 g; don't pull while inverted).
  3. **Roll** toward wings level by the shortest way.
  4. **Pull or push** the nose to level, with a **load limiter** above 3 g.
  5. Power: **idle** when nose-low or fast, **full** when nose-high or slow.
  6. Within 10° of level for 0.5 s, hand back to the tracking PID.

  It recovers **100/100** test upsets, so it is the **upset reference** PPO must beat.

### 5.3 PPO (the RL method)
PPO (**Proximal Policy Optimization**, from Stable-Baselines3) trains two small neural networks (2 layers of 64 units each):
- the **policy** (actor) maps an observation to a probability distribution over actions;
- the **value function** (critic) predicts how much future reward to expect from a state.

The training loop (`training/train_ppo.py`):
1. **8 simulators** run in parallel (`SubprocVecEnv`). Each flies 1,024 decisions with the current policy, which adds some random
   exploration to its actions. That gives 8,192 decisions per update.
2. For each decision the **reward** says how good it was (§6). The critic's estimates turn the rewards into an **advantage**: how
   much better an action was than expected (GAE, γ = 0.99, λ = 0.95).
3. The policy is updated for 10 passes over that batch (mini-batches of 512). PPO **clips** each update (0.2), so the policy never
   changes too much at once. That clipping is what makes PPO stable.
4. Rewards are normalised (`VecNormalize`), and the learning rate decays linearly from 3e-4 to 0, so late training settles down.
5. A run is **4 million decisions** (about 6,700 episodes, or about 111 hours of simulated flight). That takes about 12 minutes on the
   12-thread CPU.
6. Every **250k decisions** the current policy is saved as a **checkpoint** and flown on the **validation set**. The declared
   selection rule picks the final checkpoint (§7).

Two ways of using PPO:

| | **Pure PPO** (used for upsets) | **Residual PPO + PID** (used for normal, mass/CG, turbulence) |
|---|---|---|
| Output | The 4 controls directly | A **correction** added to the PID's command |
| Formula | command = PPO action | command = PID command + (0.3, 0.3, 0.3, 0.2) × PPO action |
| If PPO outputs 0 | Controls at neutral | **Exactly the October PID** |
| Why | Recovery needs aggressive, non-PID-like moves | Pure PPO tracked better than the PID but could not match its gust damping in 4 iterations; starting from the PID keeps that damping and lets PPO improve tracking |
| Final runs | `runs/ppo_u2_s{0,1,2}` | `runs/ppo_res3_s{0,1,2}` (one policy covers all three families) |

The residual is honestly a **hybrid** (RL plus classical), and we say so.

---

## 6. The reward: what PPO is actually optimising

PPO knows nothing about flying. It only maximises the sum of rewards, so the reward has to say **exactly** what we want, including
"don't do the bad things." Each reward is a named **preset** in `env.py` (`REWARD_PRESETS`). Each change is a new preset, so old runs
stay reproducible. Before training, every new reward is checked on known good and bad trajectories (`training/reward_check*.py`):
for example, a good controller must score higher than random actions and than a controller that ignores the commands.

Per decision, the reward is roughly **tracking reward minus costs**:

- **Tracking:** exp(−(bank error / 10°)² − (pitch error / 5°)²). It is 1 when on target and falls off quickly. A wider second term
  (30° / 15°) keeps a pull toward the command at large errors. Pitch is scored against the 5°/s smoothed target, so the policy isn't
  rewarded for jerking the nose.
- **Smoothness:** a cost per unit of control movement for each actuator (rudder and throttle cost most). Without it, v1 chattered
  the throttle and used 20× the PID's rudder.
- **Load:** costs that grow quadratically outside a comfortable band (about 0.55-1.8 g in calm air). Without them PPO pushed the
  nose down hard enough to reach negative g.
- **Airspeed:** costs beyond ±6-7 kt of 100 kt, and a tail cost for large excursions in turbulence.
- **Stall** time, throttle held **at a limit**, and a big penalty for crashing.
- **Ramping:** the strict band costs are ramped in over the first 1.5M decisions. If they start at full strength, they drown the
  tracking signal and the policy learns to barely bank (we saw exactly that in v5).

The **final presets**:
- **`res3_robust`** (residual): the above, with turbulence-specific settings. Gust loads and airspeed swings can't be fully
  controlled, so in turbulence it charges for **gust loads above 2.25 g**, **airspeed tails**, **stalls** (weight 10) and **throttle
  at a limit** (weight 2).
- **`u2_upset`** (pure PPO, upsets): tracking toward wings level with extra-wide terms (it must feel a gradient from 135° bank),
  plus:
  - a cost of 0.5 for every 0.1 s **not yet recovered**;
  - a load cost above **3.2 g** (recovery needs about 3 g, but the strict limit is 3.8 g);
  - a stall cost;
  - **no** low-g cost, because unloading is part of recovering from inverted flight;
  - −50 for crashing.

We trained 9 nominal versions (v1-v9), 4 robust, 4 residual and 2 upset versions. Each change fixed a specific measured failure; the
comments above each preset in `env.py` record the diagnosis.

---

## 7. How we test fairly (the "honesty protocol")

This is the part that makes the results believable.

1. **Gate file first.** Before a training configuration runs, `configs/<gate>.json` declares:
   - the **pass criteria** (tracking better than the reference, plus limits on load, airspeed, stall, crashes, control activity and
     throttle saturation);
   - the **validation set** (seed, number of episodes);
   - a **fresh test seed** that has never been used;
   - the **checkpoint selection rule**;
   - the **multi-seed decision rule**.

   Any later change goes in an `amendments` list with the reason and the time.
2. **Three data splits, never mixed:**
   - **training** uses randomly sampled scenarios;
   - **validation** (fresh seed, 50-100 episodes per family) is used to pick the checkpoint;
   - **test** (fresh seed, **100 episodes per family**) is used **once per run**, after selection is final.
     `evaluate_ppo.py` / `evaluate_m4.py` refuse to run twice.
3. **Checkpoint selection** (`training/gate.py`). A checkpoint is **eligible** only if it passes every rule on validation **and**
   so did the one before it, which guards against a lucky snapshot. Among eligible checkpoints, the lowest **bank RMSE + 2 × pitch
   RMSE** wins. If none is eligible, the seed is reported as a failure.
4. **Paired comparison.** PPO and the reference fly the **same** test episodes (same seed, same gusts), so each episode is a direct
   head-to-head.
5. **Three training seeds.** A configuration "wins" a family only if **3/3 seeds** are eligible and pass on test. Any single seed is
   just a pilot.
6. **Runs are never overwritten**, the October evidence files are hash-checked, and failures are reported with numbers.

### Metrics (`beyond_disconnect/evaluation.py`; computed from the logs, independent of the reward)
| Metric | Meaning |
|---|---|
| Bank / pitch RMSE | Root-mean-square tracking error against the raw command, over all 120 Hz samples |
| Peak / min load (g) | Highest and lowest load factor in the episode |
| Airspeed range | Min and max calibrated airspeed (kt) |
| Stall time | Seconds with the stall warning or stall hysteresis on |
| Control effort | Total variation of each command; % of decisions with the throttle at 0 or 1 |
| Strict recovery (upsets) | Within ±10° bank and pitch **for 5 s**, no stall, peak ≤ 3.8 g, no crash |
| Recovery time (upsets) | The moment that 5 s hold is complete. It includes the hold, so "wings level in about 2 s" shows as about 6.5 s |

### Pass rules for tracking (normal, mass/CG, turbulence; G1-G10)
1. Bank and pitch RMSE each ≤ 1.25× the reference's (a sanity floor; the win rule below needs strictly better).
2. No crashes.
3. Stall time ≤ the reference's.
4. Peak load ≤ 3.8 g.
5. Airspeed within 85-115 kt.
6. Control effort ≤ 1.5× the reference's; throttle variation ≤ 2× and at a limit ≤ 1 % of decisions.
7. **Every** episode stays within 0.3-2.0 g and 90-110 kt.

In turbulence, the load and airspeed limits are relative to the PID's own worst case on the same episodes, since nobody can fully
control gusts.

To **win**, a seed must pass all of these **and** have a lower bank + 2 × pitch RMSE than the reference.

### Pass rules for upsets (U1-U4)
1. At least as many strict recoveries as the scripted recovery.
2. No crashes.
3. At least as many attitude recoveries.
4. A faster median recovery **or** better bank + 2 × pitch RMSE.

---

## 8. What came out (locked tests, 100 fresh episodes per family)

| Family | Our controller | Reference | Seeds that win | Key numbers |
|---|---|---|---|---|
| Normal flight | PPO + PID | October PID | **3/3** | Bank 3.81° vs 4.26°, pitch 0.83° vs 1.03° (mean of seeds) |
| Mass/CG | PPO + PID | October PID | **3/3** | 3.68° vs 4.12°, 0.84° vs 1.05° |
| Turbulence | PPO + PID | October PID | **2/3** | 3.61° vs 4.12°, 1.10° vs 1.54°; seed 0 failed only the throttle rule (1.23 % at a limit vs 1 %) |
| Upsets | Pure PPO | Scripted recovery | **2/3** | All 100/100 strict; median 6.53 / 6.68 / 7.01 s vs 6.59 s |

Every residual seed tracks better than the PID on both bank and pitch in **99-100 of 100** paired episodes in every family.

What this does **not** show:
- that RL beats classical control in general (the tracking winner is a hybrid; a better-tuned PID may exist);
- that the upset win is large (it is small, on 2/3 seeds);
- anything about a real aircraft (one simulator model, one JSBSim version).

---

## 9. The live demo

### 9.1 Web dashboard (`demo/`)
- `demo/server.py` is a small Python web server on **http://localhost:8765**. `demo/controllers.json` maps names to frozen models:
  | Name | Controller |
  |---|---|
  | `ppo_res` | `ppo_res3_s2` |
  | `ppo_upset` | `ppo_u2_s0` |
  | `scripted` | the scripted recovery |
  | `october` | the October PID |
- The page (`index.html`) calls `/api/run?family=…&seed=…&a=…&b=…`. The server builds **one scenario** from the seed, flies it with
  **both** controllers through the same `C172AttitudeEnv`, and returns the time series and metrics.
- The browser then **animates** the two flights side by side:
  - attitude indicators;
  - a red warning when outside the disconnect envelope;
  - live bank, pitch, load and airspeed charts;
  - a comparison table.
- It is the same code path as the tests. The demo just picks one episode instead of 100, so a single episode can go either way.

### 9.2 FlightGear (partner's part)
- **JSBSim stays the physics.** A bridge script steps our environment with a chosen controller and streams the aircraft state to
  FlightGear over **UDP**, using FlightGear's **native FDM** packet format, at simulation rate.
- **FlightGear only draws.** Its own flight model is off, so it renders the 3D Cessna exactly where our JSBSim run puts it.
- The bridge is your partner's script and is **not in this repo**; bring it on the demo machine.

---

## 10. Where things are in the repo

| Path | What it is |
|---|---|
| `beyond_disconnect/sim.py` | JSBSim wrapper: trim, scenario setup, 12-step decisions, logging |
| `beyond_disconnect/scenarios.py` | Scenario definitions and seeded samplers for each family |
| `beyond_disconnect/env.py` | Gymnasium environment, observation contracts, residual mode, **reward presets** |
| `beyond_disconnect/controllers.py` | October PID (bit-exact) |
| `beyond_disconnect/classical.py` | Milestone 3 tunable PID and scripted recovery |
| `beyond_disconnect/evaluation.py` | Metrics from episode logs |
| `training/train_ppo.py` | PPO training, periodic validation, checkpoint selection |
| `training/gate.py` | Gate loading, pass rules, selection rule |
| `training/evaluate_ppo.py`, `evaluate_m4.py` | One-time locked test (PPO vs reference, paired, with CIs and plots) |
| `training/aggregate_seeds.py` | Multi-seed decision |
| `training/reward_check*.py` | Reward sanity checks before training |
| `configs/*.json` | Pre-declared gates, seeds and amendments |
| `runs/<run>/` | `config.json`, `selected_checkpoint.zip`, `summary.json` (this repository keeps the final models only) |
| `outputs/pid_baseline`, `outputs/pid_robustness` | October evidence (read-only, hash-checked) |
| `demo/` | Web dashboard and FlightGear bridge |
| `report/RL_report.tex` | Final report, including every failed configuration |

### Reproduce the key pieces (PowerShell, from the repo root)
Check the environment against the October evidence (about 36 s):

```powershell
.\.venv\Scripts\python.exe scripts\reproduce_pid.py
```

Run the fast tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests
```

Start the demo (only if it isn't already running):

```powershell
.\.venv\Scripts\python.exe demo\server.py
```

Regenerate the slide figures:

```powershell
.\.venv\Scripts\python.exe docs\presentation\make_figures.py
```

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Bank / pitch** | Roll angle (wing tilt) / nose angle above the horizon |
| **Trim** | Control positions that hold steady level flight with no input |
| **Load factor (g)** | Lift relative to weight; 1 g in level flight, higher in pull-ups and turns, below 1 when pushing over |
| **CAS** | Calibrated airspeed (kt) |
| **CG** | Centre of gravity; moving it changes how the aircraft responds in pitch |
| **RMSE** | Root-mean-square error; the typical tracking error in degrees |
| **PID** | Proportional-integral-derivative controller, the standard classical feedback law |
| **PPO** | Proximal Policy Optimization, an RL algorithm that improves a policy in small, clipped steps |
| **Policy / checkpoint** | The trained network / a saved copy of it at some point in training |
| **Residual policy** | An RL policy that adds a bounded correction to an existing controller |
| **Gate** | The pre-declared pass rules, data splits and selection rule for a configuration |
| **Seed** | The number that fixes the randomness: of a scenario set, or of a training run |
| **Locked test** | The single, final evaluation on never-seen test episodes |
| **Envelope** | The region (±45° bank, +25/−20° pitch, no stall warning) where a normal autopilot stays engaged |
