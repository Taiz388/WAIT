"""Table 2 variants: frozen WAIT proposal/scaffold; one mechanism removed each."""
import hashlib, json, math, random
from .wait import WAITAgent, VERIFICATION_CAP
from .boundaries import sampling_boundary
from .world_model import json_object
from ..config import PART2_METHODS

class AblationAgent(WAITAgent):
    def __init__(self, client, method, benchmark, budget, world_model=None, calibration=None, audit_rate=0.0, seed=233):
        if method not in PART2_METHODS:
            raise ValueError("Unknown Part 2 variant")
        super().__init__(client, "wait", benchmark, budget, world_model, calibration, audit_rate)
        self.method = method
        self.seed = seed
        if method == "wait_no_verification":
            self.budget.verification_calls = 0

    def gate(self, S, u, q_alpha=0., xi=0., verification_budget=0):
        B = 0. if self.method == "wait_no_wm_boundary" else max(0., u+q_alpha)
        xi = 0. if self.method == "wait_no_agent_boundary" else xi
        if self.method == "wait_no_verification":
            verification_budget = 0
        L = S-B-xi
        accepted = L > 0
        return dict(B=B, xi=xi, L=L, accepted=accepted,
                    decision="Simulated" if accepted else ("Verify" if S-xi>0 and verification_budget>0 else "Fallback"))

    def query_selected(self, task_id, step, potential):
        if self.method == "wait_random_verification":
            # Causal online random admission among eligible queries, never future
            # observations. Same cap, feasibility checks and end-of-task reserve
            # release as WAIT; realized Calls are measured, not forced to match.
            value = hashlib.sha256(f"{self.seed}:{task_id}:{step}".encode()).digest()
            selected = random.Random(int.from_bytes(value, "big")).random() >= .5
        else:
            selected = potential >= .5
        return selected or self.budget.max_steps-step <= VERIFICATION_CAP

    async def revise(self, env, state, history, response, action, step, task_id, messages):
        reference = [action]
        checkpoint = await env.snapshot()
        context = self.proposal_context(state, history, action)
        decision = {"decision_id": f"{task_id}:{step}", "step": step, "pi0": reference, "pi1": reference,
            "S": None, "u": None, "B": None, "xi": None, "L": None, "L_env": None,
            "decision": "Fallback", "accepted": False, "verified_gain": None, "is_harmful": None,
            "committed_reference": True, "checkpoint": checkpoint, "audit_scope": "one_step_score_gain",
            "proposal_checks": context, "verification_cap": self.budget.verification_calls}
        try:
            preview, metadata = await self.wm.simulate(state, reference, history[1:])
            self.requests.extend(metadata)
            prompt = ("World-model foresight of the committed action (possibly wrong): " + json.dumps(preview) +
                "\nSuggest one targeted alternative. Return JSON {\"action\":\"...\"}; keep the same action only if no useful alternative exists." +
                "\nPrecondition and anti-loop checks: " + json.dumps(context) +
                "\nUse the actual observation and visible action labels. Do not repeat failed/no-op actions. "
                "If the reference repeats a failure, propose a different valid recovery action. "
                "If WebShop results are empty, revise search keywords instead of paging. "
                "Select any required missing option before Buy Now. Do not invent prerequisites or outcomes.")
            candidate_response = await self.ask(messages + [{"role": "assistant", "content": response},
                                                          {"role": "user", "content": prompt}])
            candidate = json_object(candidate_response)["action"]
            decision["pi1"] = [candidate] if isinstance(candidate, str) else []
            problem = self.candidate_problem(candidate, action, context)
            if problem:
                decision["fallback_reason"] = problem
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
            xi = sampling_boundary(1, self.wm.n_sim, self.cal.get("delta", .1), self.cal.get("variance_scale", 1.))
            gate = self.gate( pair["S"], pair["u"], q_alpha=self.cal.get("q_alpha", 0), xi=xi,
                          verification_budget=self.budget.verification_calls-self.budget.used_verifications)
            decision.update({k: pair[k] for k in ("S", "u", "disagreement", "prompt_sha256")})
            decision.update(gate)
            decision["simulation_samples"] = pair["samples"]
            if gate["decision"] == "Verify":
                potential = max(0., pair["S"]-gate["xi"])/max(1e-12, gate["B"])
                cost = 3*len(checkpoint["actions"])+len(reference)+1
                decision.update(decision_flipping_potential=potential,
                                estimated_verification_env_actions=cost,
                                verification_priority=potential/max(1, cost))
                # Online reservation: spend scarce queries on near-flipping cases;
                # release the reserve in the last two turns. No future/test outcomes.
                priority = self.query_selected(task_id, step, potential)
                decision["verification_selection"] = "seeded_random" if self.method == "wait_random_verification" else "chi_priority"
                decision["verification_seed"] = self.seed
                if not priority:
                    decision.update(decision="Fallback", accepted=False, verification_deferred="low_flipping_potential")
                else:
                    feasible = (self.benchmark != "appworld" and
                                self.budget.used_tool_actions + cost + 1 <= self.budget.max_tool_actions)
                    if feasible:
                        self.budget.used_verifications += 1
                    gain = await self._pair_env(env, checkpoint, reference, [candidate], for_policy=True) if feasible else None
                    if gain is None:
                        decision.update(decision="Fallback", accepted=False, verification_unavailable=True)
                    else:
                        decision.update(verification_query="paired_replay", L_env=gain, verified_gain=gain)
                        decision["accepted"] = math.isfinite(gain) and max(decision["L"], gain) > 0
                        decision["decision"] = "Verified" if decision["accepted"] else "Fallback"
                        if decision["accepted"]:
                            self.verification_accepted += 1
            if decision["accepted"]:
                # Subsequent ReAct history must describe the action actually executed.
                return candidate, "Thought: Execute the validated WAIT revision.\nAction: " + candidate
            return action, response
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            decision.update(decision="Fallback", accepted=False, fallback_reason="world_model_format_error",
                            format_error=type(exc).__name__)
            return action, response
        finally:
            self.decisions.append(decision)
