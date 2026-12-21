"""Fit disjoint-training boundaries; test outcomes never enter calibration."""

import hashlib
import math

APPWORLD_GAIN_TARGET = "appworld_visible_evidence_progress"
WEBSHOP_PROGRESS = "webshop_visible_evidence"
WEBSHOP_PURCHASE_REPAIR = "webshop_visible_purchase_repair"
WEBSHOP_GAIN_TARGET = "webshop_environment_score_or_visible_evidence_progress"
SINGLE_PASS_ALPHA = 0.20


def fit(records, alpha=None):
    for r in records:
        if r.get("split") not in ("train", "calibration"):
            raise ValueError("Calibration requires training tasks")
    modes = {r.get("config", {}).get("single_pass_1a1wm") is True for r in records}
    if len(modes) > 1:
        raise ValueError("Do not pool single-pass and paired-rollout calibration")
    single = modes == {True}
    if alpha is None:
        alpha = SINGLE_PASS_ALPHA if single else 0.1
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if single and any(r["config"].get("n_sim") != 1 for r in records):
        raise ValueError("Single-pass calibration requires one sample")
    rows = [
        r
        for r in records
        if r.get("status") == "completed"
        and any(d.get("verified_gain") is not None for d in r.get("decisions", []))
    ]
    ids = sorted(
        {r["task_id"] for r in rows},
        key=lambda x: hashlib.sha256(("233:" + x).encode()).hexdigest(),
    )
    if len(ids) < 20:
        raise ValueError(
            "At least 20 audited training tasks required for independent scale/conformal subsets"
        )
    scale_ids = set(ids[: len(ids) // 2])
    conformal_ids = set(ids[len(ids) // 2 :])
    scale_samples = [
        d
        for r in rows
        if r["task_id"] in scale_ids
        for d in r["decisions"]
        if d.get("verified_gain") is not None
    ]
    visible_webshop = single and any(
        d.get("audit_evidence", {}).get("scope")
        in (WEBSHOP_PROGRESS, WEBSHOP_PURCHASE_REPAIR)
        for r in rows
        if r.get("benchmark") == "webshop"
        for d in r["decisions"]
    )
    visible_appworld = any(
        d.get("audit_evidence", {}).get("scope") == APPWORLD_GAIN_TARGET
        for r in rows
        if r.get("benchmark") == "appworld"
        for d in r["decisions"]
    )
    gain_target = "one_step_environment_score_difference"
    if visible_webshop:
        gain_target = WEBSHOP_GAIN_TARGET
    elif visible_appworld:
        gain_target = APPWORLD_GAIN_TARGET
    # Rollout spread measures Monte Carlo noise separately from prediction error.
    for d in scale_samples + [
        d for r in rows for d in r["decisions"] if d.get("verified_gain") is not None
    ]:
        if any(not math.isfinite(float(d[k])) for k in ("S", "u", "verified_gain")):
            raise ValueError("Nonfinite calibration gain")
        if (
            not -1 <= d["S"] <= 1
            or not -1 <= d["verified_gain"] <= 1
            or d["u"] < 0
            or (single and d["u"] > 1)
        ):
            raise ValueError("Calibration requires normalized paired gains")
    scale = (
        0.0
        if single
        else math.sqrt(
            sum(float(d.get("disagreement", 0.0)) ** 2 for d in scale_samples)
            / len(scale_samples)
        )
    )
    errors = []
    uncertainties = []
    selected = []
    for task_id in sorted(conformal_ids):
        decisions = [
            d
            for r in rows
            if r["task_id"] == task_id
            for d in r["decisions"]
            if d.get("verified_gain") is not None
        ]
        # One preselected decision per independent task avoids both task-max
        # inflation and treating correlated within-task steps as independent.
        indexed = list(enumerate(decisions))
        index, d = min(
            indexed,
            key=lambda item: hashlib.sha256(
                (
                    "233:decision:"
                    + str(item[1].get("decision_id", task_id + ":" + str(item[0])))
                ).encode()
            ).hexdigest(),
        )
        # For the single-pass gate, nonconformity is the margin at which
        # a harmful revision would pass. Safe revisions contribute zero.
        if single:
            errors.append(max(0.0, d["S"] - d["u"]) if d["verified_gain"] < 0 else 0.0)
        else:
            errors.append(d["S"] - d["verified_gain"] - d["u"])
        uncertainties.extend(x["u"] for x in decisions)
        selected.append(d.get("decision_id", task_id + ":" + str(index)))
    errors.sort()
    n = len(errors)
    rank = math.ceil((n + 1) * (1 - alpha))
    if not n or rank > n:
        raise ValueError("Too few audited conformal tasks")
    uncertainties.sort()
    return {
        **({"single_pass_1a1wm": True, "n_sim": 1} if single else {}),
        "q_alpha": errors[rank - 1],
        "tau_u": uncertainties[max(0, math.ceil(0.4 * len(uncertainties)) - 1)],
        "alpha": alpha,
        "delta": 0.1,
        "variance_scale": scale,
        "n_calibration_tasks": n,
        "n_calibration_decisions": n,
        "n_available_calibration_decisions": len(uncertainties),
        "scale_fit_task_ids": sorted(scale_ids),
        "conformal_task_ids": sorted(conformal_ids),
        "selected_decision_ids": selected,
        "calibration_version": "harm_margin_v1" if single else "decision_gain_v1",
        "gain_target": gain_target,
        "risk_target": "marginal simulated harmful acceptance"
        if single
        else "gain overestimation",
        "sampling_scale_note": "Deterministic forecast, no sampling radius"
        if single
        else "Paired rollout spread, separate from prediction bias; normal standard-error radius is empirical, not distribution-free",
        "conformal_scope": "One hash-selected audited decision per held-out training task; marginal decision coverage under exchangeability, not trajectory-wide coverage",
    }
