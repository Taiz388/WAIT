import ast
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path.cwd()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Base:
    def __init__(self):
        self.env = None
        self.task_id = None
        self.actions = []
        self.current = None
        self.max_steps = int(os.environ.get("WMAH_MAX_STEPS", "50"))
        self.score = 0.0
        self.success = False

    def _record(self, obs, reward=0, done=False, info=None, admissible=None):
        self.current = {
            "obs": str(obs),
            "reward": float(reward),
            "done": bool(done),
            "info": info or {},
            "admissible_actions": admissible or [],
        }
        return self.current

    def snapshot(self):
        if self.task_id is None:
            raise ValueError("reset required")
        return {
            "task_id": self.task_id,
            "actions": list(self.actions),
            "observation_digest": digest(self.current),
        }

    def restore(self, checkpoint):
        r = self.replay_from_start(checkpoint["task_id"], checkpoint["actions"])
        if digest(r) != checkpoint["observation_digest"]:
            raise RuntimeError("Deterministic replay mismatch")
        return r

    def replay_from_start(self, task_id, actions):
        r = self.reset(task_id)
        for a in actions:
            if r["done"]:
                raise RuntimeError("Replay continues after terminal state")
            r = self.step(a)
        return r

    def evaluate(self):
        return {"success": bool(self.success), "score": float(self.score)}

    def read_only_probe(self, query):
        if query not in ("observation", "admissible_actions"):
            raise ValueError("Unsupported read-only probe")
        return (
            self.current
            if query == "observation"
            else self.current["admissible_actions"]
        )

    def close(self):
        if self.env:
            if hasattr(self.env, "close"):
                self.env.close()
            self.env = None


class AlfWorld(Base):
    def list_tasks(self, split):
        if split not in ("train", "valid_seen", "valid_unseen"):
            raise ValueError("Unknown ALFWorld split")
        base = (
            Path(
                os.getenv("ALFWORLD_DATA", ROOT / "benchmarks/alfworld_data")
            ).resolve()
            / "json_2.1.1"
            / split
        )
        paths = sorted(
            p
            for p in base.rglob("game.tw-pddl")
            if "movable" not in str(p) and "Sliced" not in str(p)
        )
        return [
            {
                "task_id": str(
                    p.relative_to(
                        Path(
                            os.getenv(
                                "ALFWORLD_DATA", ROOT / "benchmarks/alfworld_data"
                            )
                        ).resolve()
                        / "json_2.1.1"
                    )
                ),
                "split": split,
            }
            for p in paths
        ]

    def reset(self, task_id):
        self.close()
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredInfos,
        )

        base = (
            Path(
                os.getenv("ALFWORLD_DATA", ROOT / "benchmarks/alfworld_data")
            ).resolve()
            / "json_2.1.1"
        )
        game = (base / task_id).resolve()
        if not game.is_relative_to(base) or not game.is_file():
            raise ValueError("Unknown ALFWorld task")
        self.task_id = task_id
        self.actions = []
        self.score = 0.0
        self.success = False
        infos = textworld.EnvInfos(
            won=True, admissible_commands=True, extras=["gamefile"]
        )
        # A single explicit game makes reset/replay independent of Gym's iterator/shuffle.
        eid = textworld.gym.register_games(
            [str(game)],
            infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )
        self.env = textworld.gym.make(eid)
        obs, info = self.env.reset()
        return self._record(obs[0], admissible=list(info["admissible_commands"][0]))

    def step(self, action):
        o, r, d, i = self.env.step([action])
        self.actions.append(action)
        self.success = bool(i.get("won", [False])[0])
        self.score = float(self.success)
        return self._record(
            o[0],
            r[0],
            d[0],
            {"success": self.success},
            list(i["admissible_commands"][0]),
        )

    def validate_action(self, action):
        ok = action in self.current["admissible_actions"] or action in (
            "look",
            "inventory",
        )
        return {
            "valid": ok,
            "reason": "" if ok else "Action is not currently admissible",
        }


class SciWorld(Base):
    def _ensure(self):
        if self.env is None:
            from scienceworld import ScienceWorldEnv

            # reset internally consumes one look action.
            self.env = ScienceWorldEnv("", envStepLimit=self.max_steps + 1)

    def list_tasks(self, split):
        self._ensure()
        if split not in ("train", "dev", "test"):
            raise ValueError("Unknown ScienceWorld split")
        tasks = []
        for name in self.env.get_task_names():
            self.env.load(name, 0, "")
            values = getattr(self.env, "get_variations_" + split)()
            tasks.extend(
                {
                    "task_id": f"{name}:{v}",
                    "task_type": name,
                    "variation": int(v),
                    "split": split,
                }
                for v in values
            )
        return tasks

    def reset(self, task_id):
        self._ensure()
        task, var = task_id.rsplit(":", 1)
        self.env.load(task, int(var), "", generateGoldPath=False)
        o, i = self.env.reset()
        self.task_id = task_id
        self.actions = []
        self.score = 0.0
        self.success = False
        goal = self.env.get_task_description()
        return self._record(
            goal + "\n" + o,
            info={"goal": goal},
            admissible=list(self.env.get_possible_actions()),
        )

    def step(self, action):
        o, r, d, i = self.env.step(action)
        self.actions.append(action)
        self.score = max(0.0, float(i.get("score", 0))) / 100.0
        self.success = bool(i.get("score", 0) >= 100)
        return self._record(
            o,
            r,
            d,
            {"score": self.score, "success": self.success},
            list(self.env.get_possible_actions()),
        )

    def validate_action(self, action):
        ok = (
            isinstance(action, str)
            and bool(action.strip())
            and "\n" not in action
            and len(action) < 400
        )
        # Valid-action enumeration is not exhaustive for every object alias.
        return {
            "valid": ok,
            "reason": "" if ok else "Expected one ScienceWorld command",
        }


class WebShop(Base):
    def _ensure(self, preview=False):
        if self.env is not None:
            return
        sys.path.insert(0, str(ROOT / "benchmarks/WebShop"))
        random.seed(233)
        if not preview:
            data = ROOT / "benchmarks/WebShop/data"
            if not all(
                (data / n).is_file()
                for n in ("items_shuffle.json", "items_ins_v2.json")
            ):
                raise RuntimeError(
                    "Full official catalog required; use preview_1k for a smaller catalog"
                )
            import web_agent_site.utils as u

            u.DEFAULT_FILE_PATH = str(data / "items_shuffle.json")
            u.DEFAULT_ATTR_PATH = str(data / "items_ins_v2.json")
        from web_agent_site.envs import WebAgentTextEnv

        self.env = WebAgentTextEnv(
            observation_mode="text",
            num_products=1000 if preview else None,
            human_goals=not preview,
        )

    def list_tasks(self, split):
        if split == "test":
            return [{"task_id": f"test:{i}", "split": "test"} for i in range(500)]
        if split == "train":
            self._ensure()
            # Official baseline_models/env.py reserves 0:500 test, 500:1500 dev.
            return [
                {"task_id": f"train:{i}", "split": "train"}
                for i in range(1500, len(self.env.server.goals))
            ]
        if split == "preview_1k":
            return [{"task_id": f"preview_1k:{i}", "split": split} for i in range(5)]
        raise ValueError("Unknown WebShop split")

    def reset(self, task_id):
        split, index = task_id.split(":")
        self._ensure(preview=split == "preview_1k")
        self.task_id = task_id
        self.actions = []
        self.score = 0.0
        self.success = False
        o, i = self.env.reset(session=int(index))
        return self._record(
            o, info={"official_catalog": split == "test"}, admissible=self._actions()
        )

    def _actions(self):
        v = self.env.get_available_actions()
        return ["click[" + str(x) + "]" for x in v.get("clickables", [])] + (
            ["search[query]"] if v.get("has_search_bar") else []
        )

    def step(self, action):
        o, r, d, i = self.env.step(action)
        self.actions.append(action)
        self.score = float(r)
        self.success = bool(d and r >= 1.0)
        return self._record(o, r, d, {"success": self.success}, self._actions())

    def validate_action(self, action):
        ok = bool(re.fullmatch(r"(search|click)\[[^\n]+\]", action))
        return {
            "valid": ok,
            "reason": "" if ok else "Expected search[query] or click[target]",
        }


class AppWorldBackend(Base):
    def list_tasks(self, split):
        from appworld import load_task_ids

        return [{"task_id": x, "split": split} for x in load_task_ids(split)]

    def reset(self, task_id):
        self.close()
        from appworld import AppWorld

        label = re.sub(r"[^a-zA-Z0-9_-]", "_", os.environ.get("WMAH_RUN_LABEL", "eval"))
        experiment_name = f"wmah_{label}_{os.getpid()}"
        try:
            self.env = AppWorld(
                task_id=task_id,
                experiment_name=experiment_name,
                max_interactions=self.max_steps,
                random_seed=233,
                timeout_seconds=30,
            )
        except BaseException:
            self.close()
            raise
        self.task_id = task_id
        self.actions = []
        self.score = 0.0
        self.success = False
        # Task/API metadata only. Never expose evaluation programs or solutions.
        goal = self.env.task.instruction
        return self._record(
            str(goal) + "\nUse the sandbox API documentation to complete the task."
        )

    def step(self, action):
        try:
            result = self.env.execute(action)
        except (ValueError, TypeError) as exc:
            result = f"Execution failed. {type(exc).__name__}: {exc}"
        self.actions.append(action)
        done = bool(self.env.task_completed())
        # Ground-truth scoring only through evaluate(), not exposed on the agent observation path.
        return self._record(result, 0, done, {"task_marked_complete": done})

    def validate_action(self, action):
        try:
            if not isinstance(action, str) or not action.strip():
                raise ValueError("Empty Python")
            ast.parse(action)
            return {"valid": True, "reason": ""}
        except (SyntaxError, ValueError) as e:
            return {"valid": False, "reason": str(e)}

    def evaluate(self):
        tracker = self.env.evaluate()
        self.success = bool(tracker.success)
        # Table 1 AppWorld is task goal completion, not individual-test pass fraction.
        self.score = float(self.success)
        return {
            "success": self.success,
            "score": self.score,
            "num_tests": len(tracker.passes) + len(tracker.failures),
        }


BACKENDS = {
    "alfworld": AlfWorld,
    "sciworld": SciWorld,
    "webshop": WebShop,
    "appworld": AppWorldBackend,
}
