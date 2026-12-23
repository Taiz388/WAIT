"""Separate agent and world-model memories under a shared token budget."""

from .utils import digest

SHARED_MEMORY_TOKENS = 500


class MemoryStore:
    def __init__(self, namespace, entries=(), parent=None, version=0):
        if namespace not in ("D_ag", "D_wm"):
            raise ValueError("Unknown memory namespace")
        self.namespace = namespace
        self.entries = [dict(x) for x in entries]
        self.parent = parent
        self.version = version
        ids = [x["experience_id"] for x in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate memory experience")
        if any(
            x.get("source_role") != "experience" or not isinstance(x.get("text"), str)
            for x in self.entries
        ):
            raise ValueError("Only verified collection experience may enter memory")

    def document(self):
        value = dict(
            namespace=self.namespace,
            entries=self.entries,
            parent=self.parent,
            version=self.version,
        )
        return dict(value, sha256=digest(value))

    @classmethod
    def from_document(cls, value):
        payload = {k: v for k, v in value.items() if k != "sha256"}
        if digest(payload) != value.get("sha256"):
            raise ValueError("Memory checkpoint hash mismatch")
        return cls(**payload)

    def append(self, entries):
        return MemoryStore(
            self.namespace,
            [*self.entries, *entries],
            self.document()["sha256"],
            self.version + 1,
        )

    def retrieve(self, query, budget_tokens, count):
        if type(budget_tokens) != int or budget_tokens < 0:
            raise ValueError("Invalid memory token budget")
        terms = set(query.lower().split())
        ranked = sorted(
            self.entries,
            key=lambda x: (
                -len(terms & set(x["text"].lower().split())),
                x["experience_id"],
            ),
        )
        chosen = []
        text = ""
        for entry in ranked:
            trial = "\n".join([text, entry["text"]]).strip()
            if count(trial) <= budget_tokens:
                chosen.append(entry["experience_id"])
                text = trial
        return dict(
            text=text,
            experience_ids=chosen,
            token_count=count(text),
            namespace=self.namespace,
            version=self.version,
            sha256=self.document()["sha256"],
        )


def retrieve_dual(agent, world, query, budget_tokens, agent_count, world_count):
    # One aggregate budget, with deterministic unused-share transfer.
    a = agent.retrieve(query, budget_tokens // 2, agent_count)
    w = world.retrieve(query, budget_tokens - a["token_count"], world_count)
    a = agent.retrieve(query, budget_tokens - w["token_count"], agent_count)
    if a["token_count"] + w["token_count"] > budget_tokens:
        raise AssertionError("Dual memory budget exceeded")
    return a, w
