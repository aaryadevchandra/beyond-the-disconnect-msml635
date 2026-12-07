"""Resettable classical controllers using the shared environment interface.

Controllers operate on state, target and trim information supplied by the
environment, without accessing the simulator directly.
"""

from __future__ import annotations

import json
import math

import numpy as np

from .scenarios import EVIDENCE_DIR


DT = 0.1


def recorded_gains():
    config_path = EVIDENCE_DIR / "pid_baseline" / "configuration.json"
    return json.loads(config_path.read_text())["gains"]


class FixedGainPID:
    """Fixed-gain attitude and rate PID with yaw damping and speed control.

    Arithmetic order matches the October 26 evidence controller to
    preserve bit-for-bit reproducibility.
    """

    action_mode = "absolute"

    def __init__(self, gains=None, frozen=False):
        self.G = list(recorded_gains() if gains is None else gains)
        self.frozen = frozen
        self.tr = None

    def reset(self, info):
        self.tr = np.asarray(info["trim"], dtype=float).copy()
        self.integ = np.zeros(2)
        self.deriv = np.zeros(2)
        self.prev = None
        self.si = 0

    def act(self, obs, info):
        state = info["state"]
        target = info["target_deg"]
        gains = self.G

        attitude = np.array([state["phi_rad"], state["theta_rad"]])
        rates = np.array([state["p_rad_s"], state["q_rad_s"]])

        desired_rates = np.clip(
            gains[0] * (np.radians(target) - attitude),
            [-0.6, -0.25],
            [0.6, 0.25],
        )
        desired_rates[1] *= math.cos(attitude[0])
        rate_error = desired_rates - rates

        rate_change = (
            np.zeros(2) if self.prev is None else (rates - self.prev) / DT
        )
        self.deriv = 0.7 * self.deriv + 0.3 * rate_change
        self.prev = rates.copy()

        kp = np.array(gains[1:])
        candidate = np.clip(self.integ + DT * rate_error, -0.4, 0.4)
        correction = kp * (
            rate_error + 0.25 * candidate - 0.015 * self.deriv
        )

        # Limit integral windup near actuator saturation.
        self.integ = np.where(
            (abs(correction) < 0.95) | (correction * rate_error < 0),
            candidate,
            self.integ,
        )
        correction = kp * (
            rate_error + 0.25 * self.integ - 0.015 * self.deriv
        )

        speed_error = 100 - state["cas_kt"]
        self.si = np.clip(self.si + speed_error * DT, -30, 30)

        rudder = 0.6 * state["beta_rad"] - 0.08 * state["r_rad_s"]
        throttle = 0.025 * speed_error + 0.003 * self.si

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

        # Open-loop checks still require the controller state to update.
        if self.frozen:
            return self.tr.copy()

        return commands


class ConstantPolicy:
    """Replay absolute commands, holding the final command once exhausted."""

    action_mode = "absolute"

    def __init__(self, commands):
        self.commands = np.asarray(commands, dtype=float)

    def reset(self, info):
        self.k = 0

    def act(self, obs, info):
        command = self.commands[min(self.k, len(self.commands) - 1)]
        self.k += 1
        return command
