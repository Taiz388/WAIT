"""Measure isolated interventions from source checkpoints."""

import argparse
import asyncio
import json
from pathlib import Path

from .coevolution import paired_replay
from .environments import BACKENDS
from .experiment import Replay
from .policy import Budget


async def collect(benchmark, source, output, manifest=None):
    backend = BACKENDS[benchmark]()
    backend.max_steps = Budget.for_environment(benchmark).steps
    env = Replay(backend, benchmark)
    seen = set()
    try:
        if manifest is None:
            source_ids = {row["task_id"] for row in backend.list_tasks("train")}
        else:
            splits = json.loads(manifest.read_text(encoding="utf8"))["splits"]
            source_ids = {
                task_id for cell, split in splits.items()
                if cell.startswith(benchmark + "/")
                for task_id in split["source_ids"]
            }
            test_ids = {
                task_id for cell, split in splits.items()
                if cell.startswith(benchmark + "/")
                for task_id in split["test_ids"]
            }
            if not source_ids or source_ids & test_ids:
                raise ValueError("Invalid experience source partition")
        with (
            source.open(encoding="utf8") as src,
            output.open("x", encoding="utf8") as dst,
        ):
            for line in src:
                r = json.loads(line)
                task = r["task_id"]
                if task not in source_ids or r["experience_id"] in seen:
                    raise ValueError("Expected a unique experience from the source split")
                seen.add(r["experience_id"])
                prefix = r["actions"]
                plans = [r[key] for key in ("reference", "world_plan", "agent_plan")]
                if not isinstance(prefix, list) or any(
                    not isinstance(p, list) or len(p) != 1 for p in plans
                ):
                    raise ValueError(
                        "Supply an action prefix and three single-action plans"
                    )
                state = backend.replay_from_start(task, prefix)
                if state["done"]:
                    raise ValueError("Expected an active checkpoint")
                result = await paired_replay(env, backend.snapshot(), *plans)
                item = dict(
                    task_id=task,
                    benchmark=benchmark,
                    source_role="experience",
                    experience_id=r["experience_id"],
                    text=r["text"],
                    replay=result,
                )
                print(json.dumps(item), file=dst, flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BACKENDS, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    asyncio.run(collect(args.benchmark, args.source, args.output, args.manifest))


if __name__ == "__main__":
    main()
