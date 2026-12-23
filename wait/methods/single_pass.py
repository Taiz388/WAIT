"""One JSON forecast and revision per committed reference action."""
import hashlib
import json
import math
import re

from ..config import PART2_METHODS
from ..appworld_agent import AppWorldAgent, VOLATILE_OBSERVATION
from .appworld_candidate import appworld_candidate
from .agent import extract_action
from .boundaries import decide
from .wait import BaselineAgent, ReplayRestorationError, WAITAgent, clip_webshop, premature_sciworld_focus

FLAG = "--single-pass-1a1wm"
MARKER = "single_pass_1a1wm"
VERIFICATION_CAP = 16
APPWORLD_VERIFICATION_CAP = 16
FATAL_FOCUS_BLOCK_CAP = 6
WEB_WM_TOKENS = 768
WEB_RESPONSE = {"type": "json_object"}
WEB_TURN = (
    "Compare the committed WebShop action with a distinct, admissible action. Propose a better "
    "visible product, option, or backtrack whenever available. Use exact visible click labels or "
    "search[keywords]. Return null only when the committed action is clearly optimal. "
    "Output cand_action first, then ref_value, cand_value, ref_obs, cand_obs, novelty and format_confidence. "
    "Use numeric values in [0,1]. Each observation must describe only changed facts in 15 words or fewer. "
    "Never copy product listings or use [SEP]. Use 'same page' when unchanged. "
    "Novelty measures unfamiliarity and format_confidence measures action-format confidence. "
    "Return exactly one JSON object with no reasoning, Markdown, or text outside it. "
    'Example: {"cand_action":"click[Large]","ref_value":0.1,"cand_value":0.7,'
    '"ref_obs":"Small selected","cand_obs":"Large selected","novelty":0.1,"format_confidence":0.9}'
)


APPWORLD_TURN = (
    "Compare the committed Python reference action with a documented repair. Check whether it "
    "omits print(...) on a read, query, or documentation call, repeats a failing call, or has an "
    "argument, pagination, or authentication error contradicted by visible API documentation. "
    "Propose concrete executable Python supported by the visible context, or null when the "
    "reference is already sound or no repair is supported. "
    "Output cand_action first (string or null), then numeric floats in [0,1] for ref_value, "
    "cand_value, novelty, and format_confidence, and short changed-fact strings (<=20 words) "
    "for ref_obs and cand_obs (empty string if cand_action is null). "
    "Return exactly one JSON object with no reasoning or Markdown outside it. "
    'Example: {"cand_action":"print(apis.api_docs.show_app_descriptions())","ref_value":0.1,'
    '"cand_value":0.7,"ref_obs":"silent no output","cand_obs":"prints app list",'
    '"novelty":0.1,"format_confidence":0.95}'
)


SCIWORLD_TURN = (
    "Compare the committed ScienceWorld action with a distinct action supported by the visible "
    "observation. Preserve required prerequisites and use only a listed number for disambiguation. "
    "Use null when no supported improvement exists. Output cand_action first (string or null), "
    "then numeric floats in [0,1] for ref_value, cand_value, novelty, and format_confidence. "
    "Use changed-fact strings of at most 20 words for ref_obs and cand_obs "
    "(empty cand_obs if cand_action is null). Return exactly one JSON object. "
    'Example: {"cand_action":"read thermometer","ref_value":0.1,"cand_value":0.6,'
    '"ref_obs":"Temperature remains unknown","cand_obs":"Temperature is displayed",'
    '"novelty":0.2,"format_confidence":0.9}'
)


def sciworld_focus_commit(action, observation):
    choice = re.search(r"(?m)^\s*" + re.escape(action) + r":\s*(focus on .+)$", observation, re.I) if (
        action.isdigit() and observation.lstrip().startswith("Ambiguous request:")
    ) else None
    if choice:
        return choice[1].strip()
    if action.lower().startswith("focus on "):
        return action
    return None


def compact_webshop(text, limit):
    sections = dict.fromkeys(section.strip() for section in text.split("[SEP]") if section.strip())
    return clip_webshop("\n".join(sections), limit)


TURN = (
    "Given the task, current observation, and committed reference action, forecast one step. "
    "Propose one valid alternative only if useful, otherwise use null. For WebShop, use only exact "
    "visible click actions or search[keywords]. Preserve required prerequisites and avoid failed actions. "
    "Compare plausible one-step task progress on the same [0,1] scale for both actions. "
    "For each observation, give changed facts only in at most 20 words. Never copy page listings. "
    "Use a short phrase such as same page for an unchanged view. No explanation outside JSON. "
    "Return only JSON with ref_obs, ref_value, cand_action, "
    "cand_obs (empty if no alternative), cand_value, novelty, and format_confidence. "
    "All numbers are in [0,1]. Novelty measures unfamiliarity and format_confidence measures action-format confidence."
)


def unit_number(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected a number in [0,1]")
    return float(value)


def estimates(data, logprobs):
    if any(not isinstance(data.get(k), str) or not data[k].strip() for k in ("ref_obs", "cand_obs")):
        raise ValueError("Both observations must be present")
    nll = [-lp for lp in logprobs if math.isfinite(lp)]
    entropy = min(1.0, max(0.0, sum(nll) / len(nll) / 2)) if nll else 0.0
    uncertainty = min(1.0, entropy + .25 * unit_number(data["novelty"])
                      + .25 * (1 - unit_number(data["format_confidence"])))
    return data, unit_number(data["cand_value"]) - unit_number(data["ref_value"]), uncertainty, entropy


class SinglePassWorldModel:
    n_sim = 1

    def __init__(self, client, benchmark, memory=None, *, preserve_memory=False):
        self.client, self.benchmark, self.memory = client, benchmark, memory
        self.preserve_memory = preserve_memory

    async def forecast(self, state, reference, history):
        def shorten(value, limit):
            return str(value)[:limit]
        context = dict(task=shorten(history[0]["initial"], 4000),
                       observation=shorten(state["obs"], 10000), reference=reference,
                       recent=[{key: shorten(event[key], limit) for key, limit in
                                (("action", 450), ("obs", 650), ("invalid", 20)) if key in event}
                               for event in history[-6:]])
        if self.memory:
            context["wm_transition_memory"] = self.memory(state["obs"])[1]["text"]
        turn, tokens, response_format = TURN, 512, {"type": "json_object"}
        if self.benchmark == "webshop":
            turn, tokens, response_format = WEB_TURN, WEB_WM_TOKENS, WEB_RESPONSE
            context["task"] = compact_webshop(context["task"], 1800)
            context["observation"] = compact_webshop(str(state["obs"]), 3600)
            context["visible_click_actions"] = [
                a for a in state.get("admissible_actions", ())[:60]
                if a.lower().startswith("click[")]
            for event in context["recent"]:
                if "obs" in event:
                    event["obs"] = compact_webshop(event["obs"], 300)
            if self.memory and not self.preserve_memory:
                context["wm_transition_memory"] = compact_webshop(context["wm_transition_memory"], 1200)
        elif self.benchmark == "appworld":
            turn = APPWORLD_TURN
            context["visible_api_docs"] = [event["obs"][:3000] for event in history[1:]
                                           if "apis.api_docs." in event.get("action", "")
                                           and not event.get("invalid")][-4:]
        elif self.benchmark in ("alfworld", "sciworld") and state.get("admissible_actions"):
            context["admissible_actions"] = list(state.get("admissible_actions", ()))[:80]
        if self.benchmark == "sciworld":
            turn = SCIWORLD_TURN
        payload = json.dumps(context, ensure_ascii=False)
        reply = await self.client._complete_one(
            [{"role": "system", "content": turn}, {"role": "user", "content": payload}],
            tokens, 0, response_format=response_format, logprobs=True)
        return reply, hashlib.sha256(payload.encode()).hexdigest()


class SinglePassAgent(AppWorldAgent):
    def __init__(self, client, method, benchmark, budget, world_model=None, calibration=None, audit_rate=0.0, *, split=None, webshop_scaffold="vanilla", agent_max_tokens=1536):
        self.agent_max_tokens = agent_max_tokens
        self.split = split
        self.webshop_scaffold = webshop_scaffold
        self.separate_policy_replay_budget = True
        self.strict_sciworld_replay = benchmark == "sciworld" and method == "wait"
        self.verification_environment_actions = 0
        self.blocked_fatal_focus_actions = set()
        self.fatal_focus_blocks = 0
        BaselineAgent.__init__(self, client, method, benchmark, budget, world_model, calibration, audit_rate)
        if method in PART2_METHODS or method == "wait":
            cap = APPWORLD_VERIFICATION_CAP if benchmark == "appworld" else VERIFICATION_CAP
            budget.verification_calls = min(cap, budget.verification_calls)
        if method == "wait_no_verification":
            budget.verification_calls = 0

    def stop_before_next_action(self):
        return self.fatal_focus_blocks >= FATAL_FOCUS_BLOCK_CAP

    @property
    def structured(self):
        return self.method == "codex_cli_wm" or (self.method == "wait" and self.benchmark == "alfworld")

    async def run(self, env, task_id):
        self.blocked_fatal_focus_actions = set()
        self.fatal_focus_blocks = 0
        result = await super().run(env, task_id)
        if self.strict_sciworld_replay:
            result["fatal_focus_blocks"] = self.fatal_focus_blocks
        result["environment_action_calls"] += self.verification_environment_actions
        result["verification_environment_actions"] = self.verification_environment_actions
        return result

    async def _pair_env(self, env, checkpoint, pi0, pi1, for_policy=False, expected_state=None):
        pair = AppWorldAgent._pair_env if self.benchmark == "appworld" else WAITAgent._pair_env
        if self.benchmark == "sciworld" and premature_sciworld_focus(pi0[0], pi1[0]):
            self._verification_evidence = {"skipped": True, "reason": "premature_sciworld_focus"}
            return None
        return await pair(self, env, checkpoint, pi0, pi1, for_policy, expected_state)

    @property
    def reference_method(self):
        if self.benchmark == "webshop" and (
            self.method in ("wait", "positive_gain", "uncertainty_threshold") or self.method in PART2_METHODS
        ):
            return self.webshop_scaffold if self.method == "wait" else "vanilla"
        if self.benchmark == "appworld":
            if self.method == "wait":
                return "react"
            if self.method in ("positive_gain", "uncertainty_threshold") and self.split in ("train", "calibration"):
                return "wait"
        return super().reference_method

    def messages(self, state, history, step=None):
        if self.benchmark == "alfworld" and self.method == "wait":
            messages = BaselineAgent.messages(self, state, history, step)
            turn = len(history) - 1 if step is None else step
            working = self.working_state(state, history, turn)
            ledger = {
                "unvisited_receptacles": working.get("unvisited_receptacles", []),
                "failed_or_noop_actions": working["failed_or_noop_actions"],
                "remaining_steps": working["remaining_steps"],
            }
            messages[-1]["content"] += "\nWAIT working state (observed facts only): " + json.dumps(ledger)
            return messages
        if self.benchmark == "sciworld" and self.method == "wait":
            clean_hist = [history[0]] + [dict(e) for e in history[1:] if e.get("response", e.get("action", "")).strip()]
            messages = BaselineAgent.messages(self, state, clean_hist, step)
            messages[0]["content"] += (
                "\nOBJ is a grammar placeholder: replace it with an object name actually observed. "
                "When asked for a numbered disambiguation, return only one listed number."
                "\nFocus on the target substance or object itself (not its container) only after "
                "completing all required transformations or measurements."
                "\nPrefer wait1 (1 tick) for gradual changes because wait consumes 10 simulator "
                "iterations and can exhaust the episode time limit prematurely.")
            turn = len(history) - 1 if step is None else step
            failed = self.working_state(state, history, turn)["failed_or_noop_actions"]
            if failed:
                messages[-1]["content"] += "\nWAIT working state (observed facts only): " + json.dumps({"failed_or_noop_actions": failed[-6:]})
            if getattr(self, "blocked_fatal_focus_actions", None):
                messages[-1]["content"] += (
                    "\nPreviously verified fatal focus actions. Avoid repeating them: "
                    + json.dumps(sorted(self.blocked_fatal_focus_actions)))
            if state.get("obs") and state["obs"].strip() not in messages[-1]["content"]:
                messages[-1]["content"] += "\nCurrent ScienceWorld observation: " + state["obs"]
            return messages
        if self.benchmark == "appworld" and self.method == "wait":
            messages = BaselineAgent.messages(self, state, history, step)
            turn = len(history) - 1 if step is None else step
            working = self.working_state(state, history, turn)
            ledger = {
                "discovered_or_used_apis": working["discovered_or_used_apis"],
                "failed_or_silent_calls": [clip_webshop(action, 240)
                                           for action in working["failed_or_noop_actions"]],
                "remaining_steps": working["remaining_steps"],
            }
            messages[-1]["content"] += "\nWAIT working state (observed facts only): " + json.dumps(ledger)
            return messages
        if self.benchmark == "webshop" or self.reference_method == "react":
            return BaselineAgent.messages(self, state, history, step)
        if self.reference_method == "wait" or self.method in PART2_METHODS:
            return super().messages(state, history, step)
        return BaselineAgent.messages(self, state, history, step)

    def parse_reference(self, response):
        if not self.structured:
            return super().parse_reference(response)
        action, state = extract_action(response, self.benchmark, structured=True)
        self.state_tracker = state.get("state", {})
        return action

    async def ask(self, messages, max_tokens=None):
        return await BaselineAgent.ask(self, messages, max_tokens=self.agent_max_tokens if max_tokens is None else max_tokens)

    def single_pass_gate(self, gain, uncertainty):
        cal = self.cal or {}
        is_ablation = self.method in PART2_METHODS
        method = "wait" if is_ablation else self.method
        xi = 0.0
        available = self.budget.verification_calls - self.budget.used_verifications
        if is_ablation:
            from .ablations import AblationAgent
            return AblationAgent.gate(self, gain, uncertainty, cal.get("q_alpha", 0.), xi, available)
        gate = decide(method, gain, uncertainty, q_alpha=cal.get("q_alpha", 0.), xi=xi,
                      tau_u=cal.get("tau_u", 0.), verification_budget=available)
        if self.benchmark == "sciworld" and method == "wait" and gate["decision"] == "Simulated":
            # The forecast nominates a branch. Only the simulator can confirm it.
            gate.update(decision="Verify" if available > 0 else "Fallback", accepted=False)
        return gate

    async def revise(self, env, state, history, response, action, step, task_id, messages):
        selected, executed_response = await self._revise(env, state, history, response, action, step, task_id)
        if not self.strict_sciworld_replay:
            return selected, executed_response
        target = sciworld_focus_commit(selected, state["obs"])
        if target is None:
            return selected, executed_response
        decision = self.decisions[-1]
        fallback = await self._verify_focus(env, state, selected, target, decision)
        if fallback == selected:
            return selected, executed_response
        if decision["accepted"]:
            decision.update(decision="Fallback", accepted=False, fallback_reason="fatal_focus_safety_override")
            self.verification_accepted -= 1
        return fallback, f"Action: {fallback}" if fallback else ""

    async def _verify_focus(self, env, state, action, target, decision):
        from .wait import checkpoint_digest

        observation = state["obs"]
        ambiguous = observation.lstrip().startswith("Ambiguous request:")
        default = "" if ambiguous else "look around"
        candidate = decision.get("wm_candidate")
        fallback = default
        if (not ambiguous and candidate and not candidate.isdigit() and not re.search(r"\bOBJ\b", candidate)
                and not sciworld_focus_commit(candidate, observation)
                and (await env.validate_action(candidate))["valid"]):
            fallback = candidate

        checkpoint = await env.snapshot()
        if checkpoint.get("observation_digest"):
            checkpoint = dict(checkpoint, observation_digest=checkpoint_digest(state, self.benchmark))
        checks = decision["irreversible_focus_checks"] = []
        for alternative in dict.fromkeys((fallback, default)):
            self.budget.used_verifications += 1
            measured = await self._pair_env(env, checkpoint, [action], [alternative],
                                            for_policy=True, expected_state=state)
            evidence = self._verification_evidence
            check = dict(pi0=[action], pi1=[alternative], checkpoint=checkpoint, L_env=measured,
                         verification_query="paired_replay", verification_evidence=evidence,
                         audit_scope="irreversible_focus_safety", decision="Verified" if
                         "branches" in evidence and not evidence.get("skipped") else "Fallback",
                         accepted=False)
            checks.append(check)
            if evidence.get("reason") == "non_reproducible_restore":
                raise ReplayRestorationError("Could not restore the ScienceWorld focus checkpoint")
            if check["decision"] != "Verified":
                # A failed comparison cannot override a previously verified fatal result.
                break
            proposed, safe = evidence["branches"]
            if not (proposed["done"] and proposed["score"] < 1.0):
                if not decision.get("fatal_focus_blocked"):
                    return action
                break
            if not decision.get("fatal_focus_blocked"):
                self.fatal_focus_blocks += 1
                self.blocked_fatal_focus_actions.add(target)
                decision.update(fatal_focus_blocked=True, blocked_focus_target=target)
            if not (safe["done"] and safe["score"] < 1.0):
                check["accepted"] = True
                decision["focus_safety_fallback"] = alternative
                return alternative
        if decision.get("fatal_focus_blocked"):
            decision["focus_safety_stop"] = "no_verified_nonfatal_fallback"
            return None
        return action

    async def _revise(self, env, state, history, response, action, step, task_id):
        reference = [action]
        decision = dict(decision_id=f"{task_id}:{step}", step=step, pi0=reference, pi1=reference,
                        S=None, u=None, B=None, xi=None, L=None, L_env=None, decision="Fallback",
                        accepted=False, verified_gain=None, is_harmful=None, committed_reference=True,
                        audit_scope="one_step_score_gain")
        self.decisions.append(decision)
        if self.benchmark == "appworld":
            visible = "\n".join([state["obs"], *(event.get("obs", event.get("initial", ""))
                                                 for event in history if not event.get("invalid"))])
            if VOLATILE_OBSERVATION.search(visible):
                decision["fallback_reason"] = "volatile_appworld_observation"
                return action, response
        reply, digest = await self.wm.forecast(state, action, history)
        request = dict(reply.audit(), role="wm_simulation")
        self.requests.append(request)
        decision["single_pass_wm_request"] = request
        if reply.finish_reason == "length":
            decision["fallback_reason"] = "wm_truncated"
            return action, response
        try:
            data = json.loads(reply.content)
            if not isinstance(data, dict):
                raise ValueError("Expected a forecast object")
            candidate = data["cand_action"]
            if candidate is None or str(candidate).strip().lower() in ("", "null", "none"):
                decision["fallback_reason"] = "no_alternative"
                return action, response
            if not isinstance(candidate, str):
                raise ValueError("Expected a candidate action string")
            candidate = candidate.strip()
            if self.strict_sciworld_replay:
                decision["wm_candidate"] = candidate
            if self.action_key(candidate) == self.action_key(action):
                decision["fallback_reason"] = "identical_candidate"
                return action, response
            if self.benchmark == "webshop" and any(
                not isinstance(data.get(key), str) or len(data[key]) > 320
                or len(data[key].split()) > 40 or "[sep]" in data[key].lower()
                for key in ("ref_obs", "cand_obs")
            ):
                raise ValueError("WebShop observations must be compact")
            _, gain, uncertainty, entropy = estimates(data, reply.token_logprobs)
        except (ValueError, KeyError, TypeError):
            decision["fallback_reason"] = "malformed_evidence"
            return action, response
        if self.benchmark == "webshop":
            key = candidate.lower()
            if key == "click[buy now]" and not action.lower().startswith("click[buy now]"):
                decision["fallback_reason"] = "premature_buy_now"
                return action, response
            if key == "click[search]":
                decision["fallback_reason"] = "ignored_webshop_search_click"
                return action, response
            if key.startswith("click[") and key not in {
                label.lower() for label in state.get("admissible_actions", ())
            }:
                decision["fallback_reason"] = "nonvisible_webshop_click"
                return action, response
        if self.benchmark == "sciworld" and premature_sciworld_focus(action, candidate):
            decision["fallback_reason"] = "premature_sciworld_focus"
            return action, response
        if self.benchmark == "sciworld" and self.method == "wait":
            observation = state["obs"].lstrip()
            if observation.startswith("Ambiguous request:"):
                choices = re.findall(r"(?m)^\s*(\d+):", observation)
                if candidate not in choices:
                    decision["fallback_reason"] = "invalid_disambiguation"
                    return action, response
            elif candidate.isdecimal() or re.search(r"\bOBJ\b", candidate):
                decision["fallback_reason"] = "invalid_sciworld_command"
                return action, response
        allow_direct_sim = True
        if self.benchmark == "appworld":
            problem, allow_direct_sim = appworld_candidate(action, candidate, visible)
            if problem:
                decision["fallback_reason"] = problem
                return action, response
        if not (await env.validate_action(candidate))["valid"]:
            decision["fallback_reason"] = "invalid_candidate"
            return action, response
        checkpoint = await env.snapshot()
        if self.method == "wait" and self.benchmark == "sciworld" and checkpoint.get("observation_digest"):
            from .wait import checkpoint_digest
            checkpoint = dict(checkpoint, observation_digest=checkpoint_digest(state, self.benchmark))
        gate = self.single_pass_gate(gain, uncertainty)
        if self.benchmark == "appworld" and not allow_direct_sim and gate["decision"] == "Simulated":
            available = self.budget.verification_calls - self.budget.used_verifications
            gate = dict(gate, decision="Verify" if available > 0 else "Fallback", accepted=False)
        decision.update(gate, pi1=[candidate], candidate_valid=True, checkpoint=checkpoint,
                        S=gain, u=uncertainty, entropy_u=entropy, disagreement=0., prompt_sha256=digest,
                        simulation_samples=[dict(gain=gain, reference=[{"predicted_observation": data["ref_obs"]}],
                            candidate=[{"predicted_observation": data["cand_obs"]}], requests=[request])])
        if gate["decision"] == "Verify":
            decision["decision"] = "Fallback"
            if self.verification_policy()["online_replay"] and self.budget.used_tool_actions < self.budget.max_tool_actions:
                selected = True
                if self.method == "wait_random_verification":
                    from .ablations import AblationAgent
                    self.seed = 233
                    potential = (gain - gate["xi"]) / max(1e-12, gate["B"])
                    selected = AblationAgent.query_selected(self, task_id, step, potential)
                if selected:
                    self.budget.used_verifications += 1
                    try:
                        measured = await self._pair_env(env, checkpoint, reference, [candidate],
                                                        for_policy=True, expected_state=state)
                    except ReplayRestorationError:
                        decision["fallback_reason"] = "environment_replay_restoration_error"
                        raise
                    evidence = getattr(self, "_verification_evidence", {})
                    decision.update(verification_query="paired_replay", L_env=measured,
                                    verification_evidence=evidence)
                    positive = measured is not None and math.isfinite(measured) and measured > 0
                    positive = gain > 0 and positive
                    if positive:
                        decision.update(decision="Verified", accepted=True)
                        self.verification_accepted += 1
        if not decision["accepted"]:
            return action, response
        if self.structured:
            return candidate, json.dumps(dict(state=self.state_tracker, action=candidate))
        thought = re.match(r"\s*(Thought:.*?)\n[ \t]*Action:", response, re.I | re.S)
        if not thought and (self.benchmark == "webshop" or
                            self.reference_method in ("positive_gain", "uncertainty_threshold")):
            return candidate, candidate
        prefix = thought[1].rstrip() + "\n" if thought else ""
        if self.benchmark == "appworld":
            return candidate, prefix + "Action:\n" + chr(96) * 3 + f"python\n{candidate}\n" + chr(96) * 3
        return candidate, prefix + f"Action: {candidate}"
