"""Isolated (W,A) interventions, always restoring the exact original checkpoint."""

from .utils import digest, finite


async def replay_plan(env, checkpoint, plan):
    try:
        state = await env.replay_from_start(
            checkpoint["task_id"], checkpoint["actions"]
        )
        for action in plan:
            if state["done"]:
                break
            if not (await env.validate_action(action))["valid"]:
                raise ValueError("Invalid replay action")
            state = await env.step(action)
        score = finite((await env.evaluate())["score"], 0, 1)
        return dict(score=score, observation=state["obs"])
    finally:
        await env.restore(checkpoint)


async def paired_replay(
    env, checkpoint, reference, world_plan, agent_plan, epsilon=0.0
):
    """W: replace WM foresight only. A: replace Agent proposal only.

    Both plans are committed before executing any probe. Scores/observations of
    one arm never guide the other. This is one-step causal evidence, not proof
    about full-trajectory task success.
    """
    baseline = await replay_plan(env, checkpoint, reference)
    world = await replay_plan(env, checkpoint, world_plan)
    agent = await replay_plan(env, checkpoint, agent_plan)
    w = world["score"] - baseline["score"]
    a = agent["score"] - baseline["score"]
    return dict(
        W=w,
        A=a,
        world_repaired=w > epsilon,
        agent_repaired=a > epsilon,
        reference=baseline,
        world=world,
        agent=agent,
        checkpoint_sha256=digest(checkpoint),
        isolated=True,
        scope="one_step_score",
        reference_plan=reference,
        world_plan=world_plan,
        agent_plan=agent_plan,
    )


def attribution(replay):
    if not replay.get("isolated"):
        raise ValueError("Isolated replay required")
    w = finite(replay["W"], -1, 1)
    a = finite(replay["A"], -1, 1)
    label = (
        "Both" if a > 0 and w > 0 else "A" if a > 0 else "W" if w > 0 else "unassigned"
    )

    return dict(label=label, confidence=max(abs(w), abs(a)), W=w, A=a)


def destinations(label):
    return {"Both": ("D_ag", "D_wm"), "A": ("D_ag",), "W": ("D_wm",), "unassigned": ()}[
        label
    ]


def update(agent, world, experience, replay):
    """Build candidate stores. Validate them before replacing the current pair."""
    targets = destinations(attribution(replay)["label"])
    return tuple(
        store.append([experience]) if store.namespace in targets else store
        for store in (agent, world)
    )


def promotion_gate(rows, expected_ids):
    ids = [r["task_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Promotion cohort mismatch")
    if not rows:
        raise ValueError("Empty validation")
    deltas = {}
    for r in rows:
        if r.get("source_role") != "validation":
            raise ValueError("Promotion must use held-out validation")
        delta = finite(r["candidate_score"], 0, 1) - finite(r["reference_score"], 0, 1)
        deltas.setdefault(r["benchmark"], []).append(delta)
    values = {b: sum(ds) / len(ds) for b, ds in deltas.items()}
    c = min(values.values())
    return dict(
        promoted=bool(c >= 0),
        C_k=c,
        benchmark_C=values,
        cohort_sha256=digest(sorted(ids)),
        support=len(rows),
        criterion="minimum benchmark mean paired score gain >= 0",
    )
