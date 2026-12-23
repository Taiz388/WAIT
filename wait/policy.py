"""Single-pass action revision with budgeted verification."""

import math
from dataclasses import dataclass

from .appworld import appworld_candidate
from .methods.boundaries import decide as experimental_gate

DECISION_LIMITS = {"alfworld": 50, "sciworld": 50, "webshop": 25, "appworld": 50}
AGENT_TOKENS = 1536
WM_TOKENS = 512
WM_TEMPERATURE = 0
VERIFICATION_CAP = 16
APPWORLD_VERIFICATION_CAP = 16
WEB_WM_TOKENS = 768


@dataclass
class Budget:
    steps: int
    tools: int
    checks: int

    @classmethod
    def for_environment(cls, benchmark):
        steps = DECISION_LIMITS[benchmark]
        return cls(
            steps,
            2 * steps,
            APPWORLD_VERIFICATION_CAP if benchmark == "appworld" else VERIFICATION_CAP,
        )


def unit_number(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected a number in [0,1]")
    return float(value)


def estimates(data, logprobs):
    if any(
        not isinstance(data.get(k), str) or not data[k].strip()
        for k in ("ref_obs", "cand_obs")
    ):
        raise ValueError("Both observations must be present")
    nll = [-lp for lp in logprobs if math.isfinite(lp)]
    entropy = min(1.0, max(0.0, sum(nll) / len(nll) / 2)) if nll else 0.0
    uncertainty = min(
        1.0,
        entropy
        + 0.25 * unit_number(data["novelty"])
        + 0.25 * (1 - unit_number(data["format_confidence"])),
    )
    return (
        data,
        unit_number(data["cand_value"]) - unit_number(data["ref_value"]),
        uncertainty,
        entropy,
    )


def decide(gain, uncertainty, q_alpha, remaining, allow_direct=True):
    """Single forecast, so the additional sampling radius is zero."""
    decision = experimental_gate(
        "wait", gain, uncertainty, q_alpha=max(0.0, q_alpha),
        verification_budget=remaining,
    )["decision"]
    if decision == "Simulated" and not allow_direct:
        return "Verify" if remaining > 0 else "Fallback"
    return decision


async def revise(
    reference,
    forecast,
    logprobs,
    *,
    benchmark,
    calibration,
    budget,
    validate,
    verify=None,
    visible="",
):
    """Return (action, decision). The caller supplies one forecast per reference.

    validate checks admissibility and domain constraints. verify compares both
    actions from a shared checkpoint, debits replay tools, restores state and
    returns a signed gain or None. The outer loop charges normal steps and tools.
    """
    fallback = (reference, "Fallback")
    if not isinstance(forecast, dict):
        return fallback
    candidate = forecast.get("cand_action")
    if not isinstance(candidate, str) or not candidate.strip():
        return fallback
    candidate = candidate.strip()
    if candidate == reference.strip() or budget.steps <= 0 or budget.tools <= 0:
        return fallback
    try:
        _, gain, u, _ = estimates(forecast, logprobs)
    except (KeyError, TypeError, ValueError):
        return fallback
    direct = benchmark != "sciworld"
    if benchmark == "appworld":
        problem, direct = appworld_candidate(reference, candidate, visible)
        if problem:
            return fallback
    if not await validate(candidate):
        return fallback
    margin = calibration["q_alpha"]
    if not math.isfinite(margin):
        raise ValueError("Nonfinite calibration margin")
    gate = decide(gain, u, margin, budget.checks, direct)
    if gate == "Simulated":
        return candidate, gate
    if gate == "Verify" and verify is not None:
        budget.checks -= 1
        measured = await verify(reference, candidate, budget)
        if measured is not None and math.isfinite(measured) and measured > 0:
            return candidate, "Verified"
    return fallback
