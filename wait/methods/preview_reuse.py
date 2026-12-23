"""Reuse the proposal preview for one paired reference sample in Parts 2?5."""
from contextvars import ContextVar

from .world_model import WorldModel


class PreviewWorldModel(WorldModel):
    def __init__(self, client, benchmark, *, n_sim=2, reuse_preview=True):
        super().__init__(client, benchmark, n_sim=n_sim)
        self.reuse_preview = reuse_preview
        self.preview = ContextVar("proposal_preview", default=None)
        self.pair_preview = ContextVar("pair_preview", default=None)

    async def rollout(self, state, plan, history):
        return await super().simulate(state, plan, history)

    async def simulate(self, state, plan, history):
        key = (state, plan, history)
        pair = self.pair_preview.get()
        if pair is not None:
            if pair and pair[0][0] == key:
                _, trajectory = pair.pop()
                # The proposal already recorded this request.
                return trajectory, []
            return await self.rollout(state, plan, history)

        trajectory, requests = await self.rollout(state, plan, history)
        if self.reuse_preview:
            self.preview.set((key, trajectory))
        return trajectory, requests

    async def pair(self, state, pi0, pi1, history):
        preview = self.preview.get()
        self.preview.set(None)
        # Child tasks share this list. Pop before awaiting so only one sample
        # can reuse the preview.
        token = self.pair_preview.set([preview] if preview is not None else [])
        try:
            return await super().pair(state, pi0, pi1, history)
        finally:
            self.pair_preview.reset(token)
