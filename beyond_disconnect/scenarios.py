"""Scenario definitions, regression cases, and seeded episode samplers.

Recorded October 26, 2026 cases are retained for historical comparison.
Final generalisation evaluations should use fresh, disjoint manifests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from pathlib import Path

import numpy as np


EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "outputs"

TURBULENCE_COMMANDS = (
    (0, 0),
    (20, 0),
    (-20, 0),
    (0, 3),
    (0, -3),
    (0, 0),
)

LEVEL = ((0, 0),) * 6


@dataclass(frozen=True)
class Scenario:
    """Episode definition with fixed-duration bank and pitch commands.

    Relative pitch commands are offsets from nominal trim pitch.
    """

    name: str
    family: str
    commands: tuple = LEVEL
    pitch_relative_to_trim: bool = True
    segment_decisions: int = 100
    sim_seed: int | None = None

    upset_bank_deg: float | None = None
    upset_pitch_deg: float | None = None

    payload_lb: float | None = None
    payload_x_in: float | None = None
    pilot_x_in: float | None = None
    event_s: float = 0.0

    turbulence_severity: int | None = None
    turbulence_windspeed_fps: float = 75.0

    extra: dict = field(default_factory=dict, compare=False)

    def to_dict(self):
        return asdict(self)


BASELINE_TUNING_COMMANDS = (
    ((0, 0), (15, 0), (-15, 0), (0, 3), (10, -3), (0, 0)),
    ((0, 0), (-10, 2), (10, -2), (-20, 0), (0, 4), (0, 0)),
)

BASELINE_GAIN_GRID = list(product(
    [1.0, 1.8],
    [0.5, 1.0, 1.5],
    [0.6, 1.2, 1.8],
))


def generate_baseline_commands(seed: int = 20261026) -> dict:
    """Reproduce the 24 nominal baseline command sequences."""

    cases = {
        "trim_hold": [(0, 0)] * 6,
        "roll_steps": [
            (0, 0), (20, 0), (-20, 0),
            (30, 0), (-30, 0), (0, 0),
        ],
        "pitch_steps": [
            (0, 0), (0, 5), (0, -5),
            (0, 3), (0, -3), (0, 0),
        ],
        "combined_steps": [
            (0, 0), (25, 4), (-25, -4),
            (15, 3), (-15, -3), (0, 0),
        ],
    }

    rng = np.random.default_rng(seed)

    for index in range(20):
        commands = [
            (
                float(rng.uniform(-30, 30)),
                float(rng.uniform(-5, 5)),
            )
            for _ in range(4)
        ]

        cases[f"heldout_{index:02d}"] = [(0, 0), *commands, (0, 0)]

    return cases


def baseline_regression_cases() -> dict:
    """Load the recorded nominal evaluations."""

    config_path = EVIDENCE_DIR / "pid_baseline" / "configuration.json"
    config = json.loads(config_path.read_text())

    return {
        name: Scenario(
            name=name,
            family="nominal",
            commands=tuple(map(tuple, commands)),
        )
        for name, commands in config["commands"].items()
    }


def generate_robustness_cases(seed: int = 20261027) -> list:
    """Reproduce the 270 recorded off-nominal cases."""

    rng = np.random.default_rng(seed)
    cases = []

    for index in range(100):
        cases.append(dict(
            name=f"upset_{index:03}",
            family="upset",
            seed=1000 + index,
            bank=float(rng.choice([-1, 1]) * rng.uniform(90, 135)),
            pitch=float(rng.uniform(-35, 35)),
        ))

    cases.append(dict(
        name="loading_control",
        family="loading",
        seed=2000,
    ))

    for fraction in (0.2, 0.25):
        for position in (35, 95, 140):
            cases.append(dict(
                name=f"loading_plus{int(fraction * 100)}_x{position}",
                family="loading",
                seed=2000,
                payload_lb=1880 * fraction,
                payload_x=position,
            ))

    for position in (0, 140):
        cases.append(dict(
            name=f"cg_pilot_x{position}",
            family="loading",
            seed=2000,
            pilot_x=position,
        ))

    cases.append(dict(
        name="payload_step250",
        family="loading",
        seed=2000,
        payload_lb=250,
        payload_x=140,
        event_s=30,
    ))

    for severity in range(8):
        for index in range(20):
            cases.append(dict(
                name=f"turb_s{severity}_{index:02}",
                family="turbulence",
                severity=severity,
                seed=3000 + index,
            ))

    return cases


def scenario_from_robustness_case(c: dict) -> Scenario:
    case = c
    family = case["family"]

    common = dict(
        name=case["name"],
        family=family,
        sim_seed=case["seed"],
        extra={"original_case": case},
    )

    if family == "upset":
        return Scenario(
            commands=LEVEL,
            pitch_relative_to_trim=False,
            upset_bank_deg=case["bank"],
            upset_pitch_deg=case["pitch"],
            **common,
        )

    if family == "loading":
        return Scenario(
            commands=LEVEL,
            payload_lb=case.get("payload_lb"),
            payload_x_in=case.get("payload_x"),
            pilot_x_in=case.get("pilot_x"),
            event_s=case.get("event_s", 0),
            **common,
        )

    if family == "turbulence":
        return Scenario(
            commands=TURBULENCE_COMMANDS,
            turbulence_severity=case["severity"],
            **common,
        )

    raise ValueError(family)


def robustness_regression_cases() -> list:
    """Load off-nominal scenarios in their recorded order."""

    config_path = EVIDENCE_DIR / "pid_robustness" / "configuration.json"
    config = json.loads(config_path.read_text())

    return [
        scenario_from_robustness_case(case)
        for case in config["cases"]
    ]


class NominalCommandSampler:
    """Sample nominal commands with level first and last segments."""

    def __init__(
        self,
        bank_deg: float = 30.0,
        pitch_deg: float = 5.0,
        segments: int = 4,
    ):
        self.bank_deg = bank_deg
        self.pitch_deg = pitch_deg
        self.segments = segments

    def __call__(self, rng: np.random.Generator) -> Scenario:
        commands = [
            (
                float(rng.uniform(-self.bank_deg, self.bank_deg)),
                float(rng.uniform(-self.pitch_deg, self.pitch_deg)),
            )
            for _ in range(self.segments)
        ]

        return Scenario(
            name="sampled_nominal",
            family="nominal",
            commands=((0, 0), *commands, (0, 0)),
            segment_decisions=600 // (self.segments + 2),
        )


class UpsetSampler:
    """Sample extreme initial attitudes with absolute level targets."""

    def __call__(self, rng: np.random.Generator) -> Scenario:
        bank = float(rng.choice([-1, 1]) * rng.uniform(90, 135))
        pitch = float(rng.uniform(-35, 35))

        return Scenario(
            name="sampled_upset",
            family="upset",
            commands=LEVEL,
            pitch_relative_to_trim=False,
            upset_bank_deg=bank,
            upset_pitch_deg=pitch,
        )


class LoadingSampler:
    """Sample static payload, pilot CG shift, or delayed payload events."""

    def __call__(self, rng: np.random.Generator) -> Scenario:
        scenario = NominalCommandSampler()(rng)
        loading_type = int(rng.integers(0, 3))

        if loading_type == 0:
            loading = dict(
                payload_lb=float(1880 * rng.uniform(0, 0.25)),
                payload_x_in=float(rng.uniform(35, 140)),
            )
        elif loading_type == 1:
            loading = dict(
                pilot_x_in=float(rng.uniform(0, 140)),
            )
        else:
            loading = dict(
                payload_lb=float(rng.uniform(100, 300)),
                payload_x_in=float(rng.uniform(35, 140)),
                event_s=round(float(rng.uniform(10, 40)), 1),
            )

        return replace(
            scenario,
            name="sampled_loading",
            family="loading",
            **loading,
        )


class TurbulenceSampler:
    """Sample nominal tracking episodes under MIL-spec turbulence."""

    def __init__(self, severity_weights=None):
        # Keep the uniform RNG path for regression and evaluation.
        self.sw = (
            None
            if severity_weights is None
            else np.asarray(severity_weights, float) / np.sum(severity_weights)
        )

    def __call__(self, rng: np.random.Generator) -> Scenario:
        scenario = NominalCommandSampler()(rng)

        severity = (
            int(rng.integers(0, 8))
            if self.sw is None
            else int(rng.choice(8, p=self.sw))
        )

        return replace(
            scenario,
            name="sampled_turbulence",
            family="turbulence",
            turbulence_severity=severity,
            sim_seed=int(rng.integers(0, 2 ** 31 - 1)),
        )


class MixtureSampler:
    """Select an episode family according to its sampling weight."""

    def __init__(self, samplers, weights):
        self.samplers = list(samplers)
        self.p = np.asarray(weights, float) / np.sum(weights)

    def __call__(self, rng: np.random.Generator) -> Scenario:
        index = int(rng.choice(len(self.samplers), p=self.p))
        return self.samplers[index](rng)


SAMPLERS = {
    "nominal": lambda: NominalCommandSampler(),
    "upset": lambda: UpsetSampler(),
    "robust": lambda: MixtureSampler(
        [
            NominalCommandSampler(),
            LoadingSampler(),
            TurbulenceSampler(),
        ],
        [1, 1, 1],
    ),
    # Give graded off-nominal families more training exposure.
    "robust2": lambda: MixtureSampler(
        [
            NominalCommandSampler(),
            LoadingSampler(),
            TurbulenceSampler(),
        ],
        [1, 2, 2],
    ),
    # Increase exposure to severe turbulence during training.
    "robust3": lambda: MixtureSampler(
        [
            NominalCommandSampler(),
            LoadingSampler(),
            TurbulenceSampler(
                severity_weights=[1, 1, 1, 1, 1, 2, 3, 3],
            ),
        ],
        [1, 2, 2],
    ),
}

FAMILY_SAMPLERS = {
    "nominal": NominalCommandSampler,
    "upset": UpsetSampler,
    "loading": LoadingSampler,
    "turbulence": TurbulenceSampler,
}
