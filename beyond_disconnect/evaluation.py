"""Episode metrics computed independently of the environment reward.

Baseline metrics use decision-end samples, while robustness metrics use
physics-rate samples and stricter recovery criteria.

Arithmetic and accumulation order follow the original evidence runners
to preserve numerical reproducibility. New results should use robustness
metrics.
"""

from __future__ import annotations

import numpy as np

from . import sim as S


D = 0.1

BASELINE_ROW_FIELDS = [
    "time_s", "roll_target_deg", "pitch_target_deg",
    "roll_deg", "pitch_deg", "cas_kt", "altitude_ft",
    "peak_g_interval", "stall_warning_interval_max",
    "outside_envelope_interval_s",
    "aileron", "elevator", "rudder", "throttle",
]

ROBUSTNESS_ROW_FIELDS = [
    "time_s", "roll_target_deg", "pitch_target_deg",
    "roll_deg", "pitch_deg", "cas_kt", "altitude_ft",
    "g_end_interval", "stall_warning_end_interval",
    "stall_hyst_end_interval", "weight_lb", "cg_x_in",
    "aileron", "elevator", "rudder", "throttle",
]


def baseline_rows(log):
    rows = []

    for step in log["steps"]:
        samples = step["samples"].tolist()
        end = step["end_reads"]

        peak_g = -1e9
        stall_warning = 0
        outside_count = 0

        for _, bank, pitch, _, _, load, warning, _ in samples:
            peak_g = max(peak_g, load)
            stall_warning = max(stall_warning, warning)
            outside_count += int(
                abs(bank) > 45
                or pitch > 25
                or pitch < -20
                or warning > 0
            )

        rows.append([
            (step["decision"] + 1) * D,
            *step["target_deg"],
            end["phi_deg"],
            end["theta_deg"],
            end["cas_kt"],
            end["altitude_ft"],
            peak_g,
            stall_warning,
            outside_count / 120,
            *step["command"],
        ])

    return rows


def baseline_metrics(log, name):
    rows = np.array(baseline_rows(log))
    attitude_error = rows[:, 3:5] - rows[:, 1:3]
    rmse = np.sqrt(np.mean(attitude_error ** 2, axis=0))
    commands = rows[:, 10:]

    return dict(
        name=name,
        roll_rmse_deg=float(rmse[0]),
        pitch_rmse_deg=float(rmse[1]),
        duration_s=len(rows) * D,
        peak_g=float(max(rows[:, 7])),
        stall_warning_s=float(sum(rows[:, 8] > 0) * D),
        outside_envelope_s=float(sum(rows[:, 9])),
        altitude_change_ft=float(rows[-1, 6] - 5000),
        min_cas_kt=float(min(rows[:, 5])),
        max_cas_kt=float(max(rows[:, 5])),
        surface_saturation_fraction=float(
            np.mean(abs(rows[:, 10:13]) >= 0.999)
        ),
        action_total_variation=float(
            abs(np.diff(commands, axis=0)).sum()
        ),
    )


def baseline_tuning_score(metrics_list):
    scores = [
        metrics["roll_rmse_deg"]
        + 2 * metrics["pitch_rmse_deg"]
        + 100 * (60 - metrics["duration_s"])
        + metrics["outside_envelope_s"]
        for metrics in metrics_list
    ]
    return float(np.mean(scores))


def robustness_rows(log):
    rows = []

    for step in log["steps"]:
        end = step["end_reads"]

        rows.append([
            step["end_time_s"],
            *step["target_deg"],
            end["phi_deg"],
            end["theta_deg"],
            end["cas_kt"],
            end["altitude_ft"],
            end["nz_g"],
            end["stall_warn"],
            end["stall_hyst"],
            step["weight_lb"],
            step["cg_x_in"],
            *step["command"],
        ])

    return rows


def robustness_metrics(log, case=None):
    """Score an episode using physics-rate samples and recovery criteria."""

    scenario = log["scenario"]
    case = case or scenario.extra.get("original_case") or {}
    event_s = scenario.event_s

    peak_g = -1e9
    min_g = 1e9
    min_altitude = 5000

    stall_s = 0
    envelope_s = 0
    overspeed_s = 0

    recovery_dwell = 0
    recovered_at = None
    post_event_dwell = 0
    return_time = None

    tracking_errors = []
    termination = "completed"

    for step in log["steps"]:
        target = step["target_deg"]
        event_applied = event_s > 0 and step["time_s"] >= event_s

        for sample in step["samples"].tolist():
            time, bank, pitch, cas, altitude, load, warning, hyst = sample

            peak_g = max(peak_g, load)
            min_g = min(min_g, load)
            min_altitude = min(min_altitude, altitude)

            stalled = warning > 0 or hyst > 0
            outside = (
                abs(bank) > 45
                or pitch > 25
                or pitch < -20
                or stalled
            )

            stall_s += stalled / 120
            envelope_s += outside / 120
            overspeed_s += (cas > 163) / 120

            level_attitude = abs(bank) <= 10 and abs(pitch) <= 10
            recovery_dwell = (
                recovery_dwell + 1 / 120 if level_attitude else 0
            )

            # The tolerance accounts for floating-point dwell accumulation.
            if recovery_dwell >= 5 - 1e-8 and recovered_at is None:
                recovered_at = time

            roll_error = bank - target[0]
            pitch_error = pitch - target[1]

            if event_s > 0 and event_applied:
                within_target = (
                    abs(roll_error) <= 2
                    and abs(pitch_error) <= 2
                    and abs(cas - 100) <= 5
                )
                post_event_dwell = (
                    post_event_dwell + 1 / 120 if within_target else 0
                )

                if post_event_dwell >= 5 - 1e-8 and return_time is None:
                    return_time = time - event_s

            tracking_errors.append([time, roll_error, pitch_error])

        if step["stop"] not in ("running", "completed"):
            termination = step["stop"]

    rows = np.array(robustness_rows(log))
    errors = np.array(tracking_errors)

    rmse = (
        np.sqrt(np.mean(errors[:, 1:] ** 2, axis=0))
        if len(errors)
        else [float("nan")] * 2
    )

    recovery_success = (
        recovered_at is not None
        and stall_s == 0
        and peak_g <= S.LOAD_LIMIT_G
        and termination == "completed"
    )

    reset = log["reset"]
    initial = reset["initial"]

    return dict(
        name=scenario.name,
        family=scenario.family,
        seed=case.get("seed", scenario.sim_seed),
        severity=case.get("severity", ""),
        initial_bank_deg=initial[0],
        initial_pitch_deg=initial[1],
        initial_cas_kt=initial[2],
        duration_s=float(rows[-1, 0]),
        termination=termination,
        roll_rmse_deg=float(rmse[0]),
        pitch_rmse_deg=float(rmse[1]),
        attitude_recovery_time_s=recovered_at,
        strict_recovery_success=(
            bool(recovery_success) if scenario.family == "upset" else None
        ),
        peak_g=float(peak_g),
        min_g=float(min_g),
        stall_s=float(stall_s),
        outside_envelope_s=float(envelope_s),
        above_163kt_s=float(overspeed_s),
        max_altitude_loss_ft=float(5000 - min_altitude),
        final_altitude_change_ft=float(rows[-1, 6] - 5000),
        weight_after_first_step_lb=float(rows[0, 10]),
        cg_after_first_step_in=float(rows[0, 11]),
        final_weight_lb=float(rows[-1, 10]),
        final_cg_in=float(rows[-1, 11]),
        nominal_weight_lb=reset["nominal_weight_lb"],
        nominal_cg_in=reset["nominal_cg_in"],
        return_after_event_s=return_time,
        action_total_variation=float(
            abs(np.diff(rows[:, 12:], axis=0)).sum()
        ),
    )
