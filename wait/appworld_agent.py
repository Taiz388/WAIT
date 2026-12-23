"""Isolated AppWorld verification based only on visible replay evidence."""
import re

from .methods.auditing import appworld_failure, appworld_transition, replay_visible_prefix
from .methods.wait import ReplayRestorationError, WAITAgent


APPWORLD_VERIFICATION_CAP = 8
VOLATILE_OBSERVATION = re.compile(r"0x[0-9a-fA-F]{8,}")


class AppWorldAgent(WAITAgent):
    def _appworld_verification(self):
        return {"online_replay": True, "feedback": "visible_progress_only"}

    async def _pair_env(self, env, checkpoint, pi0, pi1, for_policy=False, expected_state=None):
        if not for_policy:
            return await super()._pair_env(env, checkpoint, pi0, pi1, for_policy, expected_state)
        self._verification_evidence = {}
        prefix = checkpoint["actions"]
        task_id = checkpoint["task_id"]
        cost = 3*len(prefix)+len(pi0)+len(pi1)
        separate = getattr(self, "separate_policy_replay_budget", False)
        if not separate and self.budget.used_tool_actions+cost+1 > self.budget.max_tool_actions:
            return None
        if len(pi0) != 1 or len(pi1) != 1:
            raise ValueError("AppWorld verification is a one-step comparison")
        results = []
        try:
            for branch, action in enumerate((pi0[0], pi1[0])):
                before, history = await replay_visible_prefix(env, task_id, prefix, include_initial=True)
                if separate:
                    self.verification_environment_actions += len(prefix)
                else:
                    self.budget.used_tool_actions += len(prefix)
                if before != expected_state or before["done"]:
                    return None
                observed = await env.step(action)
                if separate:
                    self.verification_environment_actions += 1
                else:
                    self.budget.used_tool_actions += 1
                if VOLATILE_OBSERVATION.search(observed["obs"]):
                    return None
                if separate and branch == 1 and appworld_failure(observed):
                    return None
                transition = appworld_transition(before, action, observed, history, pi0[0])
                results.append({"score": transition["progress"], "reason": transition["reason"]})
        finally:
            try:
                restored = await env.restore(checkpoint)
                if expected_state is not None and "observation_digest" in checkpoint and restored != expected_state:
                    raise RuntimeError("Restored checkpoint differs from the live observation")
            except (ValueError, RuntimeError, OSError) as error:
                raise ReplayRestorationError("Could not restore the AppWorld checkpoint") from error
            finally:
                if separate:
                    self.verification_environment_actions += len(prefix)
                else:
                    self.budget.used_tool_actions += len(prefix)
        gain = results[1]["score"]-results[0]["score"]
        self._verification_evidence = {"scope": "visible_progress_only", "reference": results[0],
                                       "candidate": results[1], "observed_progress_delta": gain}
        return gain if separate or gain else None
