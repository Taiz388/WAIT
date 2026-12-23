"""Collect calibration evidence or evaluate a locally loaded policy."""

import argparse
import asyncio
import json
import random
from pathlib import Path

from .auditing import audit_decisions, measure_decision
from .calibration import fit
from .environments import BACKENDS
from .local import LocalModel
from .memory import SHARED_MEMORY_TOKENS, MemoryStore, retrieve_dual
from .policy import AGENT_TOKENS, Budget, estimates, revise
from .prompts import DOMAIN_INSTRUCTIONS, forecast_prompt


SEED = 233
AUDIT_RATE = 0.10


class Replay:
    def __init__(self, env, benchmark):
        self.env = env
        self.benchmark = benchmark

    async def step(self, action):
        return self.env.step(action)

    async def replay_from_start(self, task_id, actions):
        return self.env.replay_from_start(task_id, actions)

    async def evaluate(self):
        return self.env.evaluate()

    async def restore(self, checkpoint):
        return self.env.restore(checkpoint)

    async def validate_action(self, action):
        return self.env.validate_action(action)


async def episode(args, env, task, agent, world, calibration, stores):
    name = args.benchmark
    budget = Budget.for_environment(name)
    state = env.reset(task)
    history = [{"initial": state["obs"]}]
    decisions = []
    replay = Replay(env, name)
    ag_mem = wm_mem = ""
    if stores:
        a, w = retrieve_dual(
            *stores, state["obs"], args.memory_tokens, agent.count, world.count
        )
        ag_mem, wm_mem = a["text"], w["text"]
    for step in range(budget.steps):
        if state["done"] or budget.tools <= 0:
            break
        instruction = (
            DOMAIN_INSTRUCTIONS[name]
            + '\nReturn one JSON object with a single string field "action".'
        )
        context = json.dumps(
            dict(
                task=history[0]["initial"],
                recent=history[1:][-6:],
                observation=state["obs"],
                actions=state.get("admissible_actions", [])[:80],
                experience=ag_mem,
            )
        )
        raw, _ = agent.generate(instruction, context, args.agent_tokens)
        try:
            reference = json.loads(raw)["action"].strip()
            if not reference:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            budget.steps -= 1
            history.append(
                dict(action="", obs="Invalid action format. Return JSON.", invalid=True)
            )
            continue
        turn, payload, limit = forecast_prompt(name, state, reference, history, wm_mem)
        raw, logprobs = world.generate(turn, payload, limit, scores=True)
        try:
            forecast = json.loads(raw)
        except ValueError:
            forecast = {}
        row = dict(decision_id=f"{task}:{step}", verified_gain=None)
        candidate = forecast.get("cand_action") if isinstance(forecast, dict) else None
        if isinstance(candidate, str):
            candidate = candidate.strip()
        if isinstance(candidate, str) and candidate and candidate != reference:
            try:
                _, gain, uncertainty, _ = estimates(forecast, logprobs)
            except (KeyError, TypeError, ValueError):
                pass
            else:
                if env.validate_action(candidate)["valid"]:
                    row.update(
                        S=gain, u=uncertainty, checkpoint=env.snapshot(),
                        pi0=[reference], pi1=[candidate],
                    )

        async def validate(candidate):
            return env.validate_action(candidate)["valid"]

        async def verify(ref, candidate, remaining):
            checkpoint = env.snapshot()
            cost = 3 * len(checkpoint["actions"]) + 2
            if remaining.tools <= cost:
                return None
            remaining.tools -= cost
            try:
                gain, evidence, _ = await measure_decision(
                    replay,
                    task,
                    dict(checkpoint=checkpoint, pi0=[ref], pi1=[candidate]),
                )
            finally:
                env.restore(checkpoint)
            row.update(verified_gain=gain, audit_evidence={"scope": evidence["scope"]})
            return gain

        if args.command == "collect":
            # Audit admissible alternatives on training tasks before fitting a gate.
            action, route = reference, "Fallback"
            if "checkpoint" in row:
                await verify(reference, candidate, budget)
                if row["S"] > 0:
                    action, route = candidate, "Simulated"
        else:
            action, route = await revise(
                reference,
                forecast,
                logprobs,
                benchmark=name,
                calibration=calibration,
                budget=budget,
                validate=validate,
                verify=verify,
                visible=context,
            )
        if action != reference and "checkpoint" not in row:
            row.update(checkpoint=env.snapshot(), pi0=[reference], pi1=[action])
        row.update(decision=route, accepted=action != reference)
        budget.steps -= 1
        decisions.append(row)
        state = env.step(action)
        budget.tools -= 1
        history.append(dict(action=action, obs=state["obs"]))
    result = env.evaluate()
    if args.command == "evaluate":
        await audit_decisions(replay, task, decisions, AUDIT_RATE)
    else:
        for row in decisions:
            row.pop("checkpoint", None)
    return dict(
        task_id=task,
        benchmark=name,
        split=args.split,
        status="completed",
        config=dict(single_pass_1a1wm=True, n_sim=1, horizon=1, seed=SEED),
        decisions=decisions,
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("records", type=Path)
    fitting.add_argument("output", type=Path)
    for command in ("collect", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--benchmark", choices=BACKENDS, required=True)
        sub.add_argument(
            "--split",
            default="train" if command == "collect" else None,
            required=command == "evaluate",
        )
        sub.add_argument("--agent", default="models/agent")
        sub.add_argument("--world", default="models/world")
        sub.add_argument("--agent-device", default="cuda:0")
        sub.add_argument("--world-device", default="cuda:1")
        sub.add_argument("--agent-tokens", type=int, default=AGENT_TOKENS)
        sub.add_argument("--limit", type=int)
        sub.add_argument("--output", type=Path, required=True)
        if command == "evaluate":
            sub.add_argument("--calibration", type=Path, required=True)
            sub.add_argument("--memory", type=Path)
            sub.add_argument("--memory-tokens", type=int, default=SHARED_MEMORY_TOKENS)
            sub.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    random.seed(SEED)
    if args.command == "evaluate" and not 0 <= args.memory_tokens <= SHARED_MEMORY_TOKENS:
        parser.error(f"Shared memory budget must be between 0 and {SHARED_MEMORY_TOKENS}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.command == "fit":
        rows = [json.loads(line) for line in args.records.read_text().splitlines()]
        if len({r["benchmark"] for r in rows}) != 1:
            parser.error("Fit one benchmark at a time")
        result = fit(rows)
        result["benchmark"] = rows[0]["benchmark"]
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
        return
    cal = stores = None
    if args.command == "collect":
        if args.split != "train":
            parser.error("Training split required")
    else:
        cal = json.loads(args.calibration.read_text())
        if cal["benchmark"] != args.benchmark:
            parser.error("Check calibration benchmark")
        if args.memory:
            doc = json.loads(args.memory.read_text())
            stores = [MemoryStore.from_document(doc[key]) for key in ("D_ag", "D_wm")]
    env = BACKENDS[args.benchmark]()
    env.max_steps = Budget.for_environment(args.benchmark).steps
    try:
        tasks = env.list_tasks(args.split)
        if args.command == "evaluate" and args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf8"))
            required = set(manifest["splits"][f"{args.benchmark}/{args.split}"]["test_ids"])
            tasks = [row for row in tasks if row["task_id"] in required]
            if {row["task_id"] for row in tasks} != required or len(tasks) != len(required):
                parser.error("Evaluation tasks differ from the frozen test split")
        tasks = tasks[: args.limit]
        if not tasks:
            parser.error("No tasks found. Check the dataset directory.")
        if args.output.exists():
            parser.error("Choose a new output file")
        agent = LocalModel(args.agent, args.agent_device)
        world = LocalModel(args.world, args.world_device)
        with args.output.open("x", encoding="utf8") as out:
            for task in tasks:
                row = asyncio.run(
                    episode(args, env, task["task_id"], agent, world, cal, stores)
                )
                print(json.dumps(row), file=out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
