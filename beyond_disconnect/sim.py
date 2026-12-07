"""Shared JSBSim C172P simulator for classical and RL controllers.

Reset and stepping order follow the October 26, 2026 evidence runners
to preserve recorded PID results. Changes to property write order
require a new regression run.

Physics: 120 Hz. Control: 10 Hz. Episode duration: 60 seconds.
"""

from __future__ import annotations

import os

# JSBSim reads this setting during import.
os.environ["JSBSIM_DEBUG"] = "0"

import jsbsim  # noqa: E402
import numpy as np  # noqa: E402
from math import isfinite  # noqa: E402

from .scenarios import Scenario  # noqa: E402


PHYSICS_HZ = 120
CONTROL_HZ = 10
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ
DECISION_DT = 0.1
EPISODE_DECISIONS = 600

NOMINAL_ALTITUDE_FT = 5000.0
NOMINAL_CAS_KT = 100.0

ACTUATORS = ("aileron", "elevator", "rudder", "throttle")
COMMAND_LOW = np.array([-1.0, -1.0, -1.0, 0.0])
COMMAND_HIGH = np.array([1.0, 1.0, 1.0, 1.0])

# Experimental study thresholds, not certified autopilot limits.
ENVELOPE_BANK_DEG = 45.0
ENVELOPE_PITCH_UP_DEG = 25.0
ENVELOPE_PITCH_DOWN_DEG = -20.0
LOAD_LIMIT_G = 3.8

SUBSTEP_FIELDS = (
    "time_s",
    "phi_deg",
    "theta_deg",
    "cas_kt",
    "altitude_ft",
    "nz_g",
    "stall_warn",
    "stall_hyst",
)

_SUBSTEP_PROPS = (
    "attitude/phi-deg",
    "attitude/theta-deg",
    "velocities/vc-kts",
    "position/h-sl-ft",
    "accelerations/Nz",
    "systems/stall-warn-norm",
    "aero/stall-hyst-norm",
)

STATE_PROPS = {
    "phi_rad": "attitude/phi-rad",
    "theta_rad": "attitude/theta-rad",
    "p_rad_s": "velocities/p-rad_sec",
    "q_rad_s": "velocities/q-rad_sec",
    "r_rad_s": "velocities/r-rad_sec",
    "alpha_rad": "aero/alpha-rad",
    "beta_rad": "aero/beta-rad",
    "cas_kt": "velocities/vc-kts",
    "nz_g": "accelerations/Nz",
    "stall_warn": "systems/stall-warn-norm",
}


def _payload(fdm, weight_lb, x_in):
    fdm["inertia/pointmass-weight-lbs[2]"] = weight_lb

    for axis, position in (("X", x_in), ("Y", 0), ("Z", 24)):
        fdm[f"inertia/pointmass-location-{axis}-inches[2]"] = position


class C172Simulator:
    """Independent JSBSim instance for one environment worker."""

    def __init__(self, terminate_below_agl_ft: float | None = None):
        # Only the nominal-baseline runner used the minimum AGL rule.
        self.terminate_below_agl_ft = terminate_below_agl_ft
        self.fdm = None

    def reset(self, scenario: Scenario) -> dict:
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)

        assert fdm.load_model("c172p")

        fdm.set_dt(1 / PHYSICS_HZ)
        fdm["ic/h-sl-ft"] = NOMINAL_ALTITUDE_FT
        fdm["ic/vc-kts"] = NOMINAL_CAS_KT

        assert fdm.run_ic()

        fdm["propulsion/set-running"] = -1
        fdm["simulation/do_simple_trim"] = 1

        trim = np.array([
            fdm[f"fcs/{actuator}-cmd-norm"]
            for actuator in ACTUATORS
        ])

        trim_pitch_deg = fdm["attitude/theta-deg"]
        nominal_weight = fdm["inertia/weight-lbs"]
        nominal_cg = fdm["inertia/cg-x-in"]

        if scenario.sim_seed is not None:
            fdm["simulation/randomseed"] = scenario.sim_seed
            fdm["atmosphere/randomseed"] = scenario.sim_seed

        if scenario.upset_bank_deg is not None:
            alpha = fdm["aero/alpha-deg"]

            fdm["ic/phi-deg"] = scenario.upset_bank_deg
            fdm["ic/theta-deg"] = scenario.upset_pitch_deg
            fdm["ic/alpha-deg"] = alpha
            fdm["ic/beta-deg"] = 0
            fdm["ic/vc-kts"] = NOMINAL_CAS_KT

            for axis in ("p", "q", "r"):
                fdm[f"ic/{axis}-rad_sec"] = 0

            assert fdm.run_ic()

            fdm["propulsion/set-running"] = -1

            for actuator, value in zip(ACTUATORS, trim):
                fdm[f"fcs/{actuator}-cmd-norm"] = float(value)

        if scenario.event_s == 0:
            if scenario.payload_lb is not None:
                _payload(fdm, scenario.payload_lb, scenario.payload_x_in)

            if scenario.pilot_x_in is not None:
                fdm["inertia/pointmass-location-X-inches"] = (
                    scenario.pilot_x_in
                )

        if scenario.turbulence_severity is not None:
            fdm["atmosphere/turb-type"] = 3
            fdm["atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps"] = (
                scenario.turbulence_windspeed_fps
            )
            fdm["atmosphere/turbulence/milspec/severity"] = (
                scenario.turbulence_severity
            )

        self.fdm = fdm
        self._cache_nodes(fdm)
        self.scenario = scenario
        self.trim = trim
        self.trim_pitch_deg = trim_pitch_deg
        self.decision = 0
        self.event_applied = False
        self.stop = "running"

        return dict(
            trim=trim.copy(),
            trim_pitch_deg=trim_pitch_deg,
            nominal_weight_lb=nominal_weight,
            nominal_cg_in=nominal_cg,
            initial=[
                fdm["attitude/phi-deg"],
                fdm["attitude/theta-deg"],
                fdm["velocities/vc-kts"],
                fdm["position/h-sl-ft"],
            ],
        )

    def _cache_nodes(self, fdm):
        """Cache property nodes to avoid repeated string lookups."""

        manager = fdm.get_property_manager()

        def node(name):
            return manager.get_node(name, False)

        self._n_cmd = [
            node(f"fcs/{actuator}-cmd-norm")
            for actuator in ACTUATORS
        ]
        self._n_sub = [node(prop) for prop in _SUBSTEP_PROPS]
        self._n_agl = node("position/h-agl-ft")
        self._n_wow = [
            node(f"gear/unit[{index}]/WOW")
            for index in range(3)
        ]
        self._n_state = [
            (field, node(prop))
            for field, prop in STATE_PROPS.items()
        ]
        self._n_mass = (
            node("inertia/weight-lbs"),
            node("inertia/cg-x-in"),
        )

        nodes = [
            *self._n_cmd,
            *self._n_sub,
            self._n_agl,
            *self._n_wow,
            *self._n_mass,
            *(prop_node for _, prop_node in self._n_state),
        ]

        assert all(prop_node is not None for prop_node in nodes), (
            "property node missing"
        )

    def target_deg(self, decision: int | None = None) -> np.ndarray:
        """Return the bank and pitch targets for a decision."""

        index = self.decision if decision is None else decision
        scenario = self.scenario

        segment = scenario.commands[
            min(
                index // scenario.segment_decisions,
                len(scenario.commands) - 1,
            )
        ]

        if scenario.pitch_relative_to_trim:
            return np.array(segment) + np.array([0, self.trim_pitch_deg])

        return np.array(segment, dtype=float)

    def state(self) -> dict:
        return {
            field: node.get_double_value()
            for field, node in self._n_state
        }

    def step(self, command) -> dict:
        """Apply clipped absolute commands and advance the physics."""

        assert self.stop == "running", "episode already ended; call reset()"

        fdm = self.fdm
        scenario = self.scenario
        decision = self.decision
        time_s = decision * DECISION_DT

        if (
            scenario.event_s > 0
            and time_s >= scenario.event_s
            and not self.event_applied
        ):
            _payload(fdm, scenario.payload_lb, scenario.payload_x_in)
            self.event_applied = True

        command = np.clip(
            np.asarray(command, dtype=float),
            COMMAND_LOW,
            COMMAND_HIGH,
        )

        for node, value in zip(self._n_cmd, command):
            node.set_double_value(float(value))

        samples = []
        stop = "running"

        substep_nodes = self._n_sub
        agl_node = self._n_agl
        left_wow, right_wow, nose_wow = self._n_wow

        for substep in range(SUBSTEPS):
            if not fdm.run():
                stop = "simulator_failure"
                break

            readings = [
                node.get_double_value()
                for node in substep_nodes
            ]

            if not all(isfinite(value) for value in readings[:5]):
                stop = "nonfinite"
                break

            samples.append([
                time_s + (substep + 1) / PHYSICS_HZ,
                *readings,
            ])

            if (
                agl_node.get_double_value() <= 0
                or left_wow.get_double_value() > 0
                or right_wow.get_double_value() > 0
                or nose_wow.get_double_value() > 0
            ):
                stop = "ground_contact"
                break

        self.decision = decision + 1

        if (
            stop == "running"
            and self.terminate_below_agl_ft is not None
            and fdm["position/h-agl-ft"] < self.terminate_below_agl_ft
        ):
            stop = "below_min_agl"

        if stop == "running" and self.decision >= EPISODE_DECISIONS:
            stop = "completed"

        self.stop = stop

        return dict(
            decision=decision,
            time_s=time_s,
            end_time_s=time_s + (substep + 1) / PHYSICS_HZ,
            target_deg=self.target_deg(decision),
            command=command,
            substeps_run=len(samples),
            samples=np.array(samples, dtype=float).reshape(
                -1, len(SUBSTEP_FIELDS)
            ),
            weight_lb=self._n_mass[0].get_double_value(),
            cg_x_in=self._n_mass[1].get_double_value(),
            end_reads=dict(zip(
                SUBSTEP_FIELDS[1:],
                [node.get_double_value() for node in substep_nodes],
            )),
            stop=stop,
        )
