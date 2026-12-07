"""Classical flight controllers for the Milestone 3 baseline.

ParamPID implements cascaded attitude and rate control with optional
pitch-reference limiting, turn compensation, and gain scheduling.

ScriptedRecovery overrides the tracking controller during an upset
and returns control once the aircraft stabilizes.

Both controllers use absolute actuator commands at 10 Hz.
Scripted recovery is experimental, not a certified pilot procedure.
"""

from __future__ import annotations

import math

import numpy as np


DT = 0.1
G0 = 9.80665
KT = 0.514444

OCTOBER = dict(
    k_phi=1.8,
    k_theta=1.8,
    p_max=0.6,
    q_max=0.25,
    kp_p=1.5,
    kp_q=1.2,
    ki=0.25,
    kd=0.015,
    df=0.7,
    dfn=0.3,
    ilim=0.4,
    k_beta=0.6,
    k_r=0.08,
    k_v=0.025,
    ki_v=0.003,
    si_lim=30.0,
    pitch_ref_rate_deg_s=0.0,
    turn_comp=0.0,
    sched_n=0.0,
    k_load=0.0,
)


class ParamPID:
    action_mode = "absolute"

    def __init__(self, **params):
        unknown = set(params) - OCTOBER.keys()
        assert not unknown, unknown
        self.P = dict(OCTOBER, **params)

    def reset(self, info):
        gains = self.P

        self.tr = np.asarray(info["trim"], dtype=float).copy()
        self.integ = np.zeros(2)
        self.deriv = np.zeros(2)
        self.prev = None
        self.si = 0

        self.pref = float(info["target_deg"][1])
        self.elev_avg = 0.0

        self.Kout = np.array([gains["k_phi"], gains["k_theta"]])
        self.lim = np.array([gains["p_max"], gains["q_max"]])
        self.kp0 = np.array([gains["kp_p"], gains["kp_q"]])

    def act(self, obs, info):
        gains = self.P
        state = info["state"]
        target = info["target_deg"]

        if gains["pitch_ref_rate_deg_s"] > 0:
            max_step = gains["pitch_ref_rate_deg_s"] * DT
            pitch_error = float(target[1]) - self.pref
            self.pref += min(max_step, max(-max_step, pitch_error))
            target = np.array([target[0], self.pref])

        attitude = np.array([state["phi_rad"], state["theta_rad"]])
        rates = np.array([state["p_rad_s"], state["q_rad_s"]])

        desired_rates = np.clip(
            self.Kout * (np.radians(target) - attitude),
            -self.lim,
            self.lim,
        )
        desired_rates[1] *= math.cos(attitude[0])

        if gains["turn_comp"]:
            speed = max(state["cas_kt"], 40.0) * KT
            cos_bank = max(math.cos(attitude[0]), 0.3)

            desired_rates[1] += (
                gains["turn_comp"] * G0 / speed
                * math.sin(attitude[0]) ** 2 / cos_bank
            )

        rate_error = desired_rates - rates

        rate_change = (
            np.zeros(2)
            if self.prev is None
            else (rates - self.prev) / DT
        )

        self.deriv = (
            gains["df"] * self.deriv + gains["dfn"] * rate_change
        )
        self.prev = rates.copy()

        kp = self.kp0

        if gains["sched_n"] or gains["k_load"]:
            speed_factor = min(
                2.0,
                max(
                    0.5,
                    (100.0 / max(state["cas_kt"], 40.0))
                    ** gains["sched_n"],
                ),
            )

            load_factor = min(
                2.0,
                max(0.5, 1.0 + gains["k_load"] * self.elev_avg),
            )

            kp = self.kp0 * np.array(
                [speed_factor, speed_factor * load_factor]
            )

        candidate = np.clip(
            self.integ + DT * rate_error,
            -gains["ilim"],
            gains["ilim"],
        )

        correction = kp * (
            rate_error
            + gains["ki"] * candidate
            - gains["kd"] * self.deriv
        )

        # Prevent integral windup when the correction approaches saturation.
        self.integ = np.where(
            (abs(correction) < 0.95) | (correction * rate_error < 0),
            candidate,
            self.integ,
        )

        correction = kp * (
            rate_error
            + gains["ki"] * self.integ
            - gains["kd"] * self.deriv
        )

        speed_error = 100 - state["cas_kt"]
        self.si = np.clip(
            self.si + speed_error * DT,
            -gains["si_lim"],
            gains["si_lim"],
        )

        rudder = (
            gains["k_beta"] * state["beta_rad"]
            - gains["k_r"] * state["r_rad_s"]
        )
        throttle = gains["k_v"] * speed_error + gains["ki_v"] * self.si

        commands = np.clip(
            self.tr + np.array([
                correction[0],
                -correction[1],
                rudder,
                throttle,
            ]),
            [-1, -1, -1, 0],
            [1, 1, 1, 1],
        )

        # Elevator trim offset serves as a proxy for loading changes.
        if gains["k_load"]:
            self.elev_avg += (
                commands[1] - self.tr[1] - self.elev_avg
            ) * (DT / 5.0)

        return commands


RECOVERY_DEFAULT = dict(
    trig_bank_deg=60.0,
    trig_pitch_up_deg=30.0,
    trig_pitch_down_deg=-25.0,
    unload_bank_deg=90.0,
    p_rec=1.2,
    k_roll=2.5,
    kp_p_rec=1.5,
    q_rec=0.5,
    k_pitch=2.0,
    kp_q_rec=1.2,
    nz_max=3.0,
    k_nz=0.25,
    nz_unload=0.5,
    exit_tol_deg=10.0,
    exit_hold_s=0.5,
    nose_low_deg=-5.0,
    nose_high_deg=10.0,
)


class ScriptedRecovery:
    """Unload, level the wings, and recover pitch before resuming tracking."""

    action_mode = "absolute"

    def __init__(self, tracker_params=None, **rec):
        unknown = set(rec) - RECOVERY_DEFAULT.keys()
        assert not unknown, unknown

        self.R = dict(RECOVERY_DEFAULT, **rec)
        self.tracker = ParamPID(**(tracker_params or {}))

    def reset(self, info):
        self.info0 = info
        self.tracker.reset(info)
        self.tr = np.asarray(info["trim"], dtype=float).copy()

        self.mode = "track"
        self.hold = 0.0
        self.n_recoveries = 0

    def _triggered(self, state):
        gains = self.R
        bank = math.degrees(state["phi_rad"])
        pitch = math.degrees(state["theta_rad"])

        return (
            abs(bank) > gains["trig_bank_deg"]
            or pitch > gains["trig_pitch_up_deg"]
            or pitch < gains["trig_pitch_down_deg"]
        )

    def act(self, obs, info):
        state = info["state"]
        gains = self.R

        if self.mode == "track" and not self._triggered(state):
            return self.tracker.act(obs, info)

        if self.mode == "track":
            self.mode = "recover"
            self.hold = 0.0
            self.n_recoveries += 1

        # Wrap bank angle to recover by the shortest rotation.
        bank = math.atan2(
            math.sin(state["phi_rad"]),
            math.cos(state["phi_rad"]),
        )
        pitch = state["theta_rad"]

        bank_deg = math.degrees(bank)

        roll_rate = min(
            gains["p_rec"],
            max(-gains["p_rec"], -gains["k_roll"] * bank),
        )

        aileron = (
            self.tr[0]
            + gains["kp_p_rec"] * (roll_rate - state["p_rad_s"])
        )

        # Avoid pulling while inverted or heavily banked.
        if abs(bank_deg) > gains["unload_bank_deg"]:
            elevator = self.tr[1] + gains["k_nz"] * (
                state["nz_g"] - gains["nz_unload"]
            )
        else:
            pitch_rate = min(
                gains["q_rec"],
                max(-gains["q_rec"], gains["k_pitch"] * (0.0 - pitch)),
            ) * math.cos(bank)

            elevator = (
                self.tr[1]
                - gains["kp_q_rec"] * (pitch_rate - state["q_rad_s"])
            )

            if state["nz_g"] > gains["nz_max"]:
                elevator += gains["k_nz"] * (
                    state["nz_g"] - gains["nz_max"]
                )

        rudder = (
            self.tr[2]
            + 0.6 * state["beta_rad"]
            - 0.08 * state["r_rad_s"]
        )

        pitch_deg = math.degrees(pitch)
        cas = state["cas_kt"]

        if pitch_deg < gains["nose_low_deg"] or cas > 120:
            throttle = 0.0
        elif pitch_deg > gains["nose_high_deg"] or cas < 75:
            throttle = 1.0
        else:
            throttle = self.tr[3] + 0.025 * (100 - cas)

        commands = np.clip(
            np.array([aileron, elevator, rudder, throttle]),
            [-1, -1, -1, 0],
            [1, 1, 1, 1],
        )

        if (
            abs(bank_deg) >= gains["exit_tol_deg"]
            or abs(pitch_deg) >= gains["exit_tol_deg"]
            or not (
                abs(bank_deg) < gains["exit_tol_deg"]
                and abs(pitch_deg) < gains["exit_tol_deg"]
            )
        ):
            self.hold = 0.0
            return commands

        self.hold += DT

        if self.hold >= gains["exit_hold_s"] - 1e-9:
            self.mode = "track"
            self.tracker.reset(
                dict(self.info0, target_deg=info["target_deg"])
            )

        return commands
