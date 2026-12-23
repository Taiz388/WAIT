"""Route isolated replay evidence into a pair of candidate memory stores."""

import argparse
import json
from pathlib import Path

from .coevolution import update
from .memory import MemoryStore


def build(records, percent):
    if not 0 <= percent <= 100:
        raise ValueError("Expected a percentage between 0 and 100")
    if any(r["source_role"] != "experience" for r in records):
        raise ValueError("Use the experience source split only")
    if len({r["experience_id"] for r in records}) != len(records):
        raise ValueError("Repeated experience ID")
    agent, world = MemoryStore("D_ag"), MemoryStore("D_wm")
    for row in records[: len(records) * percent // 100]:
        entry = {k: row[k] for k in ("experience_id", "source_role", "text")}
        agent, world = update(agent, world, entry, row["replay"])
    return {store.namespace: store.document() for store in (agent, world)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--percent", type=int, default=100)
    args = parser.parse_args()
    records = [
        json.loads(line) for line in args.source.read_text(encoding="utf8").splitlines()
    ]
    result = build(records, args.percent)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as fp:
        json.dump(result, fp, indent=2)


if __name__ == "__main__":
    main()
