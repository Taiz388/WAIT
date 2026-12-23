"""WAIT-only ReAct execution; baseline Agent and its seven policies stay frozen."""
import hashlib
import json
import math
import re
from .agent import Agent as BaselineAgent, extract_action
from .boundaries import decide, sampling_boundary
from .world_model import InvalidWorldModelJudgment, InvalidWorldModelObservation, json_object, require_complete_observations
from .auditing import APPWORLD_SUCCESS, comparable_state, normalized, progress_score, webshop_gain, webshop_transition

RECEPTACLE = re.compile(
    r"\b(?:cabinet|drawer|shelf|countertop|fridge|microwave|sinkbasin|dresser|desk|"
    r"sidetable|coffeetable|diningtable|bed|sofa|armchair|garbagecan|safe|tvstand|"
    r"toilet|bathtubbasin|handtowelholder|towelholder|laundryhamper|ottoman|cart|"
    r"stoveburner|toaster|coffeemachine|bathtub|box)\s+\d+\b", re.I
)

METHOD = "wait"
VERIFICATION_CAP = 8


class ReplayRestorationError(RuntimeError):
    """No verified live environment remains after counterfactual execution."""



def premature_sciworld_focus(reference, candidate):
    return (candidate.strip().casefold().startswith("focus on ")
            and not reference.strip().casefold().startswith("focus on "))


def checkpoint_digest(state, benchmark):
    return hashlib.sha256(json.dumps(comparable_state(state, benchmark), sort_keys=True).encode()).hexdigest()


def webshop_action_kind(action):
    """Classify visible navigation without treating product options as no-ops."""
    if action.startswith("search["):
        return "search"
    if not action.startswith("click[") or not action.endswith("]"):
        return "other"
    label = action[6:-1].strip()
    if re.fullmatch(r"(?=.*[0-9])[a-z0-9]{10}", label):
        return "product"
    if label in {"next", "next >", "next page", ">"}:
        return "next"
    if label in {"back to search", "search", "prev", "< prev", "previous", "previous page", "<"}:
        return "back"
    if label in {"buy now", "description", "features", "reviews", "attributes"}:
        return "other"
    return "option"


def webshop_loop(actions):
    if not actions:
        return False
    kinds = [webshop_action_kind(a) for a in actions]
    if kinds[-1] not in {"search", "next", "back", "product"}:
        return False
    for period in range(1, min(6, len(actions) // 3) + 1):
        if actions[-period:] * 3 == actions[-3 * period:]:
            return True
    if kinds[-1] == "next":
        recent = kinds[-8:]
        return (kinds[-3:] == ["next"] * 3
                or (recent.count("next") >= 3 and set(recent) <= {"search", "next", "back"}))
    if kinds[-1] == "search":
        return actions[-12:].count(actions[-1]) >= 3
    return False


def clip_webshop(text, byte_limit):
    return text.encode("utf-8")[:byte_limit].decode("utf-8", errors="ignore")


class _CanonicalAuditEnv:
    """WAIT's ScienceWorld checkpoints and audits use the same representation."""
    def __init__(self, env):
        self.env = env
        self.benchmark = "sciworld"

    def __getattr__(self, name):
        return getattr(self.env, name)

    async def replay_from_start(self, task_id, actions):
        return comparable_state(await self.env.replay_from_start(task_id, actions), self.benchmark)

    async def step(self, action):
        return comparable_state(await self.env.step(action), self.benchmark)


class WAITAgent(BaselineAgent):
    def __init__(self, client, method, benchmark, budget, world_model=None, calibration=None, audit_rate=0.0):
        if method != METHOD:
            raise ValueError("WAITAgent only implements wait")
        if world_model is not None and world_model.n_sim != 4:
            raise ValueError("WAIT requires four paired world-model rollouts")
        super().__init__(client, method, benchmark, budget, world_model, calibration, audit_rate)
        self.budget.verification_calls = min(VERIFICATION_CAP, self.budget.verification_calls)

    def verification_policy(self):
        # Explicit independent hooks; no benchmark can enable another's replay.
        return {"alfworld": self._alfworld_verification,
                "sciworld": self._sciworld_verification,
                "webshop": self._webshop_verification,
                "appworld": self._appworld_verification}[self.benchmark]()

    def _alfworld_verification(self): return {"online_replay": True, "feedback": "delta_score"}
    def _sciworld_verification(self): return {"online_replay": True, "feedback": "delta_score"}
    def _webshop_verification(self): return {"online_replay": True, "feedback": "delta_score"}
    def _appworld_verification(self): return {"online_replay": False, "feedback": "offline_only"}

    async def _pair_env(self, env, checkpoint, pi0, pi1, for_policy=False, expected_state=None):
        """Measure genuine environment score feedback, then replay the live prefix.

        AppWorld's hidden evaluation remains offline-only. No extra model calls
        or verification queries are introduced; prefix/branch/restore actions
        share the existing environment-action budget.
        """
        if self.method != METHOD and not (self.benchmark == "webshop" and for_policy):
            return await super()._pair_env(env, checkpoint, pi0, pi1, for_policy=for_policy)
        self._verification_evidence = {}
        if for_policy and not self.verification_policy()["online_replay"]:
            return None
        if self.benchmark == "sciworld" and pi0 and pi1 and premature_sciworld_focus(pi0[0], pi1[0]):
            self._verification_evidence.update(skipped=True, reason="premature_sciworld_focus")
            return None
        cost = 3 * len(checkpoint["actions"]) + len(pi0) + len(pi1)
        separate = for_policy and getattr(self, "separate_policy_replay_budget", False)
        if not separate and self.budget.used_tool_actions + cost + 1 > self.budget.max_tool_actions:
            return None
        branches = []
        first_steps = []
        checkpoint_state = expected_state.copy() if expected_state is not None else None
        gain = None
        phase = "checkpoint"

        def check(state):
            nonlocal checkpoint_state
            if checkpoint_state is None:
                checkpoint_state = state.copy()
            if comparable_state(state, self.benchmark) != comparable_state(checkpoint_state, self.benchmark):
                raise ValueError("Counterfactual checkpoint replay mismatch")
            if checkpoint.get("observation_digest") and checkpoint_digest(state, self.benchmark) != checkpoint["observation_digest"]:
                raise ValueError("Checkpoint observation digest changed")

        async def replay():
            state = await env.replay_from_start(checkpoint["task_id"], [])
            history = [{"initial": state["obs"]}]
            for action in checkpoint["actions"]:
                if state["done"]:
                    raise ValueError("Checkpoint continues after terminal state")
                if separate:
                    self.verification_environment_actions += 1
                else:
                    self.budget.used_tool_actions += 1
                state = await env.step(action)
                history.append(dict(action=action, obs=state["obs"]))
            return state, history

        try:
            for plan in (pi0, pi1):
                state, history = await replay()
                check(state)
                prefix_hist = history[1:]
                transitions = []
                phase = "branch"
                for action in plan:
                    if state["done"]:
                        break
                    before = state
                    if separate:
                        self.verification_environment_actions += 1
                    else:
                        self.budget.used_tool_actions += 1
                    state = await env.step(action)
                    if not transitions and self.benchmark in ("alfworld", "sciworld"):
                        first_steps.append((before, state, prefix_hist))
                    transition = (webshop_transition(before, action, state, history)
                                  if self.benchmark == "webshop" else dict(action=action))
                    transitions.append(transition)
                    history.append(dict(action=action, obs=state["obs"]))
                result = await env.evaluate()
                branches.append(dict(score=float(result["score"]), reward=float(state.get("reward", 0)),
                                     done=bool(state["done"]), transitions=transitions))
                phase = "checkpoint"
            if self.benchmark == "webshop":
                gain, scope = webshop_gain(branches)
            else:
                gain, scope = branches[1]["score"] - branches[0]["score"], "observable_environment_delta_score"
            if len(first_steps) == 2 and (gain == 0 or (self.benchmark == "sciworld" and gain > 0)):
                progress = []
                for action, (before, after, prefix_hist) in zip((pi0[0], pi1[0]), first_steps):
                    info = dict(after.get("info") or {})
                    if after.get("invalid"):
                        info["invalid_action"] = True
                    progress.append(progress_score(before["obs"], action, after["obs"],
                                                   env_info=info, history=prefix_hist,
                                                   benchmark=self.benchmark))
                (ref_prog, ref_reason), (cand_prog, cand_reason) = progress
                if self.benchmark == "sciworld":
                    before, after, _ = first_steps[1]
                    if cand_prog < 0:
                        gain = 0.0
                    elif gain == 0 and getattr(self, "strict_sciworld_replay", False):
                        reference_after = first_steps[0][1]
                        if (cand_prog > ref_prog and not (after["done"] and not reference_after["done"])
                                and normalized(after["obs"]) != normalized(before["obs"])):
                            gain = 0.05 * (cand_prog - ref_prog)
                    elif gain == 0 and normalized(after["obs"]) != normalized(before["obs"]):
                        gain = 0.05
                elif ref_prog <= 0 and cand_prog > ref_prog:
                    gain = 0.05 * (cand_prog - ref_prog)
                self._verification_evidence["progress_tiebreak"] = {
                    "reference": ref_prog, "reference_reason": ref_reason,
                    "candidate": cand_prog, "candidate_reason": cand_reason, "gain": gain,
                }
            self._verification_evidence.update(scope=scope, branches=branches,
                score_delta=branches[1]["score"]-branches[0]["score"],
                observation_comparison="unordered_inventory_bullets" if self.benchmark == "sciworld" else "exact")
        except (ValueError, RuntimeError) as exc:
            gain = None
            self._verification_evidence.update(skipped=True, reason="non_reproducible_replay" if phase == "checkpoint" else "branch_measurement_failed",
                                               error_type=type(exc).__name__)
        finally:
            # Backend restore() checks a raw digest, which rejects harmless
            # ScienceWorld inventory permutations. Replay and check canonically.
            try:
                restored, _ = await replay()
                check(restored)
                if expected_state is not None:
                    expected_state.update(restored)
            except (ValueError, RuntimeError) as exc:
                gain = None
                self._verification_evidence.update(skipped=True, reason="non_reproducible_restore",
                                                   error_type=type(exc).__name__)
                if self.benchmark == "webshop":
                    raise ReplayRestorationError("Could not restore the WebShop checkpoint") from exc
        return gain

    @property
    def structured(self):
        # Base messages() now follows exactly the clean ReAct branch, including
        # full multi-turn Thought/Action history, without state ledgers/compaction.
        return False

    def working_state(self, state, history, step):
        events=history[1:];visited=[];apis=[];failed=[]
        for event in events:
            action=event.get("action","")
            if re.match(r"^(?:go to |click\[|search\[)",action,re.I):visited.append(action)
            apis.extend(re.findall(r"apis\.[a-zA-Z_]+\.[a-zA-Z_]+",action))
            if event.get("invalid") or event.get("no_op") or re.search(
                r"nothing happens|invalid action|no effect|traceback|error:",event.get("obs",""),re.I):
                failed.append(action)
            elif self.benchmark == "appworld" and event.get("obs", "").strip().casefold() == APPWORLD_SUCCESS:
                failed.append(action)
        working = {"visited_locations_pages":list(dict.fromkeys(visited))[-12:],
                "discovered_or_used_apis":list(dict.fromkeys(apis))[-10:],
                "failed_or_noop_actions":list(dict.fromkeys(failed))[-8:],
                "latest_visible_result":state.get("obs",events[-1].get("obs","") if events else history[0].get("initial",""))[-700:],
                "remaining_steps":max(0,self.budget.max_steps-step),
                "remaining_environment_actions":max(0,self.budget.max_tool_actions-self.budget.used_tool_actions)}
        if self.benchmark == "alfworld":
            observed = dict.fromkeys(" ".join(label.lower().split())
                                     for label in RECEPTACLE.findall(history[0]["initial"]))
            visited_receptacles = {
                " ".join(label.lower().split()) for event in events
                if (label := re.sub(r"^(?:go to|open)\s+", "", event.get("action", "").strip(), flags=re.I))
                != event.get("action", "").strip()
            }
            working["unvisited_receptacles"] = [label for label in observed
                                                if label not in visited_receptacles][:20]
        return working

    def webshop_messages(self, state, history, step):
        events = history[1:]
        earlier = []
        options = []
        actions = []
        product = None
        for index, event in enumerate(events):
            action = event.get("action", "")
            key = self.action_key(action)
            kind = webshop_action_kind(key)
            if not event.get("invalid"):
                actions.append(key)
                if kind == "product":
                    product = clip_webshop(action, 64)
                elif kind == "search" or key == "click[back to search]":
                    product = None
                elif kind == "option" and product:
                    options.append([product, clip_webshop(action, 112)])
            if index < len(events) - 8 and action:
                earlier.append(clip_webshop(action, 100))
        recent = [dict(action=clip_webshop(e["action"], 256), obs=clip_webshop(e["obs"], 900))
                  for e in events[-8:]]
        if recent:
            recent[-1]["obs"] = clip_webshop(state["obs"], 4400)
        visible = []
        remaining = 2900
        for action in state.get("admissible_actions", ()):
            size = len(json.dumps(action))
            if size <= remaining:
                visible.append(action)
                remaining -= size
            if len(visible) == 80 or remaining < 20:
                break
        bounded = [{"initial": clip_webshop(history[0]["initial"], 2300)}, *recent]
        messages = super().messages(dict(state, admissible_actions=visible), bounded, step)
        ledger = {"earlier_actions": list(dict.fromkeys(earlier))[-24:],
                  "attempted_options_by_product": [list(pair) for pair in dict.fromkeys(map(tuple, options))][-20:]}
        messages[-1]["content"] += "\nWebShop history: " + json.dumps(ledger, ensure_ascii=False)
        if webshop_loop(actions):
            messages[-1]["content"] += (
                "\nNavigation is repeating. Choose a different plausible product or use materially "
                "different search keywords. Keep selecting required options on a matching product.")
        return messages

    def messages(self, state, history, step=None):
        turn=len(history)-1 if step is None else step
        if self.benchmark == "webshop":
            return self.webshop_messages(state, history, turn)
        if self.method == METHOD and self.benchmark == "sciworld":
            # get_possible_actions returns grammar templates, not executable
            # object-grounded actions. Never present literal OBJ as an example.
            state = dict(state, admissible_actions=[])
            history = [history[0]] + [dict(e) for e in history[1:]
                if e.get("response", e.get("action", "")).strip()]
        messages=super().messages(state,history,step)
        messages[-1]["content"]+="\nWAIT working state (observed facts only): "+json.dumps(self.working_state(state,history,turn))
        messages[-1]["content"]+="\nMaintain the task's subgoals and prerequisites. Use visible results to choose the next unmet subgoal; avoid failed actions and repeated navigation."
        if self.method == METHOD and self.benchmark == "sciworld":
            messages[0]["content"] += ("\nOBJ is a grammar placeholder: replace it with an object name actually observed. "
                "Use look at <object> for examination, go <room> for navigation, and focus on <object> "
                "when the stated task asks you to identify or select it. "
                "When the environment asks for a numbered disambiguation, return only one listed number. "
                "An empty/truncated reply executes nothing; choose a command using the current observation.")
        return messages

    async def ask(self, messages, max_tokens=1536):
        response = await super().ask(messages, max_tokens=max_tokens)
        if self.method == METHOD and self.benchmark == "sciworld" and not response.strip():
            # One bounded, short format repair; every request is still audited
            # and charged. Do not add an empty assistant turn to the next call.
            repair = [dict(m) for m in messages if m.get("content", "").strip()]
            repair[0]["content"] += '\nFormat recovery: return only JSON {"action":"one concrete command"}. No Thought or explanation.'
            response = await super().ask(repair, max_tokens=256)
        return response

    def parse_reference(self, response):
        if self.method == METHOD and self.benchmark == "sciworld":
            try:
                candidate = json_object(response).get("action")
            except (ValueError, TypeError):
                candidate = None
            if isinstance(candidate, str) and candidate.strip() and "\n" not in candidate:
                response = 'Action: ' + candidate.strip().strip('`')
        action = extract_action(response, self.benchmark, structured=False)[0]
        if self.method == METHOD and self.benchmark == "sciworld" and re.search(r'\bOBJ\b', action):
            raise ValueError("OBJ is a placeholder; use an observed object name")
        return action

    def action_key(self, action):
        return action.strip() if self.benchmark == "appworld" else " ".join(action.lower().split())

    def proposal_context(self, state, history, reference):
        blocked = []
        events = history[1:]
        previous = events[-9]["obs"] if len(events)>8 else history[0]["initial"]
        for event in events[-8:]:
            obs = event["obs"]
            failed = event.get("invalid") or event.get("no_op") or bool(re.search(
                r"invalid action|nothing happens|no effect|cannot |can't |traceback|error:|no results|0 results|no products found", obs, re.I))
            option = self.benchmark == "webshop" and webshop_action_kind(self.action_key(event["action"])) == "option"
            if event.get("invalid") or (not option and (failed or obs.strip() == previous.strip())):
                blocked.append(event["action"])
            previous = obs
        obs = state["obs"]
        empty_results = self.benchmark == "webshop" and bool(re.search(
            r"no (?:search )?results|0 results|no products found|did not match any products", obs, re.I))
        missing_option = self.benchmark == "webshop" and bool(re.search(
            r"(?:please |must |need to )select|missing (?:required )?option|choose (?:a |the )?(?:size|color|option)", obs, re.I))
        return {"blocked_actions": list(dict.fromkeys(blocked)),
                "reference_repeats_failed_action": self.action_key(reference) in {self.action_key(a) for a in blocked},
                "empty_webshop_results": empty_results, "required_option_missing": missing_option}

    def candidate_problem(self, candidate, reference, context):
        if not isinstance(candidate, str) or not candidate.strip():
            return "empty_candidate"
        if self.action_key(candidate) == self.action_key(reference):
            return "identical_candidate"
        if self.action_key(candidate) in {self.action_key(a) for a in context["blocked_actions"]}:
            return "repeated_failed_or_noop_candidate"
        if context["empty_webshop_results"] and re.fullmatch(r"click\[(?:next(?: >)?|next page|>)\]", candidate.strip(), re.I):
            return "paging_empty_results"
        if context["required_option_missing"] and self.action_key(candidate) == "click[buy now]":
            return "required_option_missing"
        return None

    async def revise(self, env, state, history, response, action, step, task_id, messages):
        reference = [action]
        checkpoint = await env.snapshot()
        # This checkpoint is owned only by WAIT. Baseline snapshots and the
        # shared backend protocol keep their original byte-level digest.
        if self.benchmark == "sciworld" and checkpoint.get("observation_digest"):
            checkpoint = dict(checkpoint, observation_digest=checkpoint_digest(state, self.benchmark))
        context = self.proposal_context(state, history, action)
        decision = {"decision_id": f"{task_id}:{step}", "step": step, "pi0": reference, "pi1": reference,
            "S": None, "u": None, "B": None, "xi": None, "L": None, "L_env": None,
            "decision": "Fallback", "accepted": False, "verified_gain": None, "is_harmful": None,
            "committed_reference": True, "checkpoint": checkpoint, "audit_scope": "one_step_score_gain",
            "proposal_checks": context, "verification_cap": self.budget.verification_calls}
        try:
            # Information-only commands cannot directly complete a subgoal. Keep
            # recovery forks eligible, but avoid 13 WM calls on a routine look.
            if self.action_key(action) in ("look", "look around", "inventory") and not context["blocked_actions"]:
                decision["fallback_reason"]="low_leverage_information_action"
                return action,response
            preview, metadata = await self.wm.simulate(state, reference, history[1:])
            self.requests.extend(metadata)
            if self.evidence_v2:
                decision["wm_preview_requests"] = metadata
                try:
                    require_complete_observations([(preview, metadata)])
                except InvalidWorldModelObservation as exc:
                    decision["fallback_reason"] = exc.reason
                    return action, response
            prompt = ("World-model foresight of the committed action (possibly wrong): " + json.dumps(preview) +
                "\nSuggest one targeted alternative. Return JSON {\"action\":\"...\"}; keep the same action only if no useful alternative exists." +
                "\nPrecondition and anti-loop checks: " + json.dumps(context) +
                "\nUse the actual observation and visible action labels. Do not repeat failed/no-op actions. "
                "If the reference repeats a failure, propose a different valid recovery action. "
                "If WebShop results are empty, revise search keywords instead of paging. "
                "Select any required missing option before Buy Now. Do not invent prerequisites or outcomes.")
            if self.evidence_v2:
                candidate, problem, request = await self.propose_revision(messages,response,prompt)
                decision["proposal_request"] = request
                if problem:
                    decision["fallback_reason"] = problem
                    return action, response
            else:
                candidate_response = await self.ask(messages + [{"role": "assistant", "content": response},
                                                              {"role": "user", "content": prompt}])
                candidate = json_object(candidate_response)["action"]
            decision["pi1"] = [candidate] if isinstance(candidate, str) else []
            problem = self.candidate_problem(candidate, action, context)
            if problem:
                decision["fallback_reason"] = problem
                return action, response
            if self.benchmark == "webshop" and candidate.lower().startswith("click["):
                clickables = state.get("admissible_actions", ())
                if candidate.lower() not in {action.lower() for action in clickables}:
                    decision.update(candidate_valid=False, fallback_reason="nonvisible_webshop_click")
                    return action, response
            valid = await env.validate_action(candidate)
            decision["candidate_valid"] = valid["valid"]
            if not valid["valid"]:
                decision["fallback_reason"] = "invalid_candidate"
                return action, response
            pair = await self.wm.pair(state, reference, [candidate], history[1:])
            # Reject malformed/nonfinite estimates before any gate or replay.
            if any(not math.isfinite(float(pair[k])) for k in ("S", "u", "disagreement")):
                raise ValueError("Nonfinite paired estimate")
            if not -1 <= pair["S"] <= 1 or pair["u"] < 0:
                raise ValueError("Paired estimate outside its range")
            for sample in pair["samples"]:
                self.requests.extend(sample["requests"])
            xi = sampling_boundary(1, self.wm.n_sim, self.cal.get("delta", .1), self.cal.get("variance_scale", 1.),
                                   paired_gains=[x["gain"] for x in pair["samples"]] if pair["samples"] and all("gain" in x for x in pair["samples"]) else None)
            gate = decide("wait", pair["S"], pair["u"], q_alpha=self.cal.get("q_alpha", 0), xi=xi,
                          verification_budget=self.budget.verification_calls-self.budget.used_verifications)
            decision.update({k: pair[k] for k in ("S", "u", "disagreement", "prompt_sha256")})
            decision.update(gate)
            decision["simulation_samples"] = pair["samples"]
            # A strictly positive calibrated lower bound accepts with zero queries.
            proposed_switch = gate["decision"] == "Verify" and not gate["accepted"]
            if gate["accepted"]:
                decision.update(decision="Simulated", accepted=True)
            elif proposed_switch and self.budget.used_verifications >= self.budget.verification_calls:
                decision.update(decision="Fallback", accepted=False, verification_deferred="budget_exhausted")
            elif proposed_switch:
                decision.update(decision="Verify", accepted=False)
                potential = max(0., pair["S"]-xi)/max(1e-12, gate["B"])
                cost = 3*len(checkpoint["actions"])+len(reference)+1
                decision.update(decision_flipping_potential=potential,
                                estimated_verification_env_actions=cost,
                                verification_priority=potential/max(1, cost))
                # Every eligible ambiguous gate may use the fixed per-task query cap.
                # A second arbitrary B-relative cutoff previously starved Verify.
                priority = potential > 0
                if not priority:
                    decision.update(decision="Fallback", accepted=False, verification_deferred="low_flipping_potential")
                else:
                    feasible = (self.verification_policy()["online_replay"] and
                                self.budget.used_tool_actions + cost + 1 <= self.budget.max_tool_actions)
                    if feasible:
                        self.budget.used_verifications += 1
                    gain = await self._pair_env(env, checkpoint, reference, [candidate], for_policy=True,
                                                expected_state=state) if feasible else None
                    if feasible:
                        decision["verification_evidence"] = self._verification_evidence
                    if gain is None:
                        decision.update(decision="Fallback", accepted=False, verification_unavailable=True)
                    else:
                        decision.update(verification_query="paired_replay", L_env=gain, verified_gain=gain)
                        decision["accepted"] = math.isfinite(gain) and gain >= 0
                        decision["decision"] = "Verified" if decision["accepted"] else "Fallback"
                        if decision["accepted"]:
                            self.verification_accepted += 1
            if decision["accepted"]:
                # Subsequent ReAct history must describe the action actually executed.
                return candidate, "Thought: Execute the validated WAIT revision.\nAction: " + candidate
            return action, response
        except (InvalidWorldModelObservation, InvalidWorldModelJudgment) as exc:
            self.requests.extend(exc.requests)
            decision.update(fallback_reason=exc.reason, wm_rejected_pair_requests=exc.requests)
            if isinstance(exc, InvalidWorldModelJudgment):
                self.requests.extend(exc.judgments)
                decision["wm_rejected_judge_requests"] = exc.judgments
            return action, response
        except ReplayRestorationError:
            decision.update(decision="Fallback", accepted=False, fallback_reason="environment_replay_restoration_error")
            raise
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            decision.update(decision="Fallback", accepted=False, fallback_reason="world_model_format_error",
                            format_error=type(exc).__name__)
            return action, response
        finally:
            self.decisions.append(decision)

    async def run(self, env, task_id):
        if self.method == METHOD and self.benchmark == "sciworld":
            from ..envs.base import EnvAdapter
            if isinstance(env, EnvAdapter):
                from ..envs.sciworld_wait import ScienceWorldWAITAdapter
                owned = ScienceWorldWAITAdapter("sciworld", max_steps=env.max_steps,
                    label=env.label+"_phase11d", timeout=env.timeout)
                try:
                    return await self._run(owned, task_id)
                finally:
                    await owned.close()
        return await self._run(env, task_id)

    def stop_before_next_action(self):
        return False

    async def _run(self, env, task_id):
        if self.wm is None:
            raise ValueError("WAIT execution requires its paired world model")
        state = await env.reset(task_id)
        history = [{"initial": state["obs"]}]
        for step in range(self.budget.max_steps):
            if (state["done"] or self.budget.used_tool_actions >= self.budget.max_tool_actions
                    or self.stop_before_next_action()):
                break
            messages = self.messages(state, history, step)
            response = await self.ask(messages)
            action = ""
            try:
                action = self.parse_reference(response)
                valid = await env.validate_action(action)
                if not valid["valid"]:
                    raise ValueError(valid["reason"])
            except (ValueError, IndexError) as exc:
                self.traces.append({"step": step, "response": response, "parse_error": str(exc), "action": action})
                history.append({"action": action, "response": response, "obs": "Invalid reference: "+str(exc), "invalid": True})
                continue
            action, executed_response = await self.revise(env, state, history, response, action, step, task_id, messages)
            if action is None:
                break
            previous_obs = state["obs"]
            state = await env.step(action)
            self.budget.used_tool_actions += 1
            self.actions.append(action)
            self.traces.append({"step": step, "action": action, "response": response,
                "executed_response": executed_response, "observation": state["obs"], "reward": state["reward"],
                "done": state["done"], "state_tracker": None})
            unchanged = state["obs"].strip() == previous_obs.strip()
            option = self.benchmark == "webshop" and webshop_action_kind(self.action_key(action)) == "option"
            history.append({"action": action, "response": executed_response, "obs": state["obs"],
                            "no_op": unchanged and not option})
        final=await env.evaluate()
        # Post-task audits never feed the policy and are charged separately.
        from .auditing import audit_decisions
        audit_env = _CanonicalAuditEnv(env) if self.method == METHOD and self.benchmark == "sciworld" else env
        audit_steps=await audit_decisions(audit_env,task_id,self.decisions,self.audit_rate)
        usage={}
        for req in self.requests:
            for k,v in req.get("usage",{}).items():
                if isinstance(v,(int,float)): usage[k]=usage.get(k,0)+v
        accepted=[d for d in self.decisions if d["accepted"]]
        audited=[d for d in accepted if d["is_harmful"] is not None and d.get("audit_selected")]
        return {**final,"steps":len(self.actions),"decision_steps":len(self.traces),
            "accepted_revisions":len(accepted),"revision_opportunities":len(self.decisions),
            "harmful_revisions":sum(d["is_harmful"] for d in audited),"audited_accepted_revisions":len(audited),"harm_audit_sampling":"all_accepted_plus_uniform_hash_nonaccepted",
            "total_requests":sum(r.get("attempts",1) for r in self.requests),"verification_calls":self.budget.used_verifications,
            "verification_accepted":self.verification_accepted,"environment_action_calls":self.budget.used_tool_actions,
            "audit_environment_actions":audit_steps,"token_usage":usage,
            "llm_latency_s":sum(r["latency_s"] for r in self.requests),"decisions":self.decisions,"trace":self.traces}

# ScienceWorld-only worker provenance SHA256: 3b763f32ea880ee37b881a1ff7484d8859db9b07b30d55c20e82762000493716
