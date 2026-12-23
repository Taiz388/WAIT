"""Eight frozen-weight methods. Codex CLI denotes the documented harness ablation,
not invocation of the proprietary Codex CLI executable."""
import ast
import hashlib, json, re
from textwrap import dedent
from dataclasses import dataclass
from .world_model import InvalidWorldModelJudgment, InvalidWorldModelObservation, json_object, require_complete_observations
from .boundaries import decide,sampling_boundary
DOMAIN_INSTRUCTIONS={
"alfworld":"Use one ALFWorld command, e.g. go to cabinet 1, open cabinet 1, take mug 1 from cabinet 1, put mug 1 in/on sinkbasin 1, clean mug 1 with sinkbasin 1, heat mug 1 with microwave 1, cool mug 1 with fridge 1, use desklamp 1, inventory, look.",
"sciworld":"Use one ScienceWorld command. Examples: look around, inventory, open door to kitchen, go to kitchen, examine thermometer, pick up cup, move cup to sink, activate sink, focus on water. Solve the stated task.",
"webshop":"Use search[keywords] or click[exact visible label]. Choose required options and Buy Now only for a matching product.",
"appworld":"The action must contain executable Python source, without prose inside the action. For example: print(apis.api_docs.show_app_descriptions()). apis is already available. Always wrap read, query, and documentation API calls in print(...) to see the result. A bare call can report 'Execution successful.' with no output. Discover API documentation for signatures, then verify task constraints and mutation results before calling apis.supervisor.complete_task(). Each code block is one environment action."}
PROPOSAL_SYSTEM = ('Propose one executable alternative action for the current task. '
    'Reply only with one JSON object {"action":"..."}. The action must be a non-empty string. '
    'Put the entire command or Python snippet inside the string, with escaped newlines. Do not use Markdown. '
    'Use the supplied environment context and visible action labels.')
@dataclass
class Budget:
    max_steps:int=50
    max_tool_actions:int=100
    verification_calls:int=8
    used_tool_actions:int=0
    used_verifications:int=0
def webshop_action(text):
    # Preserve labels/keywords exactly; ignore brief prose around the first command.
    for match in re.finditer(r"\b(?:search|click)\[[^\]\r\n]+\]",text):
        if match.group(0).split("[",1)[1][:-1].strip(): return match.group(0)
    return text

APPWORLD_FENCE = re.compile(r"\x60{3}(?:python|json|text)?\s*(.*?)\x60{3}", re.S)
APPWORLD_WRAPPER = re.compile(
    r"<(tool_call|action|code|python)>\s*(.*?)\s*</\1>", re.I | re.S
)
APPWORLD_FUNCTION = re.compile(r"<function\s*=\s*([\w.]+)>\s*(.*?)\s*</function>", re.I | re.S)


def appworld_action(text):
    """Extract one executable Python action from a model reply."""
    text = dedent(text).strip()
    if not text:
        return ""
    try:
        wrapper = json.loads(text)
    except ValueError:
        wrapper = None
    if isinstance(wrapper, str):
        return appworld_action(wrapper)
    if isinstance(wrapper, dict):
        for key in ("action", "code", "python", "tool_call", "arguments"):
            payload = wrapper.get(key)
            if isinstance(payload, (str, dict)):
                code = appworld_action(payload if isinstance(payload, str) else json.dumps(payload))
                if code:
                    return code
        return ""

    try:
        body = ast.parse(text).body
        if body and not any(isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                            and node.target.id.casefold() in {"thought", "action"} for node in body):
            return text
    except SyntaxError:
        if "\\n" in text and "\n" not in text:
            decoded = dedent(text.replace("\\n", "\n").replace("\\t", "\t")).strip()
            try:
                if ast.parse(decoded).body:
                    return decoded
            except SyntaxError:
                pass
    action = re.search(r"(?im)^[ \t]*Action:[ \t]*", text)
    if action and (not text[:action.start()].strip()
                   or text.lstrip().casefold().startswith("thought:")):
        code = appworld_action(text[action.end():])
        if code:
            return code
    wrappers = sorted(
        (match.start(), -match.end(), pattern, match)
        for pattern in (APPWORLD_FENCE, APPWORLD_WRAPPER, APPWORLD_FUNCTION)
        for match in pattern.finditer(text)
    )
    for _, _, pattern, match in wrappers:
        payload = match[1] if pattern is APPWORLD_FENCE else match[2]
        code = appworld_action(payload)
        if not code:
            continue
        if pattern is APPWORLD_FUNCTION and match[1].casefold() == "print":
            try:
                expression = ast.parse(code, mode="eval").body
            except SyntaxError:
                return code
            if not (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                    and expression.func.id == "print"):
                return f"print({code})"
        return code
    bare = re.sub(r"^<(?:tool_call|action|code|python)>\s*|\s*</(?:tool_call|action|code|python)>$",
                  "", text, flags=re.I)
    if bare != text:
        return appworld_action(bare)
    # Fences can contain trailing prose, including a second Thought/Action turn.
    lines = text.splitlines()
    for end, line in enumerate(lines):
        if re.match(r"^(?:Thought|Action):", line, re.I):
            lines = lines[:end]
            break
    for end in range(len(lines), 0, -1):
        code = "\n".join(lines[:end]).rstrip()
        try:
            body = ast.parse(code).body
        except SyntaxError:
            continue
        if body:
            return code
    return ""


def extract_action(content,benchmark,structured=False):
    text=re.sub(r"<think>.*?</think>","",content,flags=re.S).strip()
    if not text:raise ValueError("Empty or truncated final model response")
    if structured:
        try:
            obj = json_object(text)
        except ValueError:
            if benchmark == "appworld":
                code = appworld_action(text)
                if code:
                    return code, {}
            raise
        action=obj.get("action")
        if benchmark == "appworld":
            code = appworld_action(action) if isinstance(action, str) else ""
            if not code:
                code = appworld_action(text)
            if code:
                return code, obj
            raise ValueError("Missing Python action")
        if not isinstance(action,str) or not action.strip(): raise ValueError("Missing string action")
        return (webshop_action(action.strip()) if benchmark=="webshop" else action.strip()),obj
    if benchmark=="appworld":
        code = appworld_action(text)
        if not code:
            raise ValueError("Missing Python action")
        return code, {}
    fences=re.findall(r"\x60\x60\x60(?:python|json|text)?\s*\n?(.*?)\x60\x60\x60",text,re.S)
    m=re.findall(r"(?:^|\n)Action:\s*(.*)",text,re.I)
    line=m[-1] if m else (fences[-1] if fences else text)
    if benchmark=="webshop":
        # ReAct's explicit Action field wins over commands mentioned in Thought.
        line=webshop_action(line)
    line=line.strip().splitlines()[0].strip().strip(chr(96)).strip()
    if line.startswith(">"): line=line[1:].strip()
    return line,{}
class Agent:
    def __init__(self,client,method,benchmark,budget,world_model=None,calibration=None,audit_rate=0.0):
        self.client=client; self.method=method; self.benchmark=benchmark; self.budget=budget
        self.wm=world_model; self.cal=calibration; self.audit_rate=audit_rate
        self.requests=[]; self.traces=[]; self.decisions=[]; self.actions=[]
        self.state_tracker={}; self.verification_accepted=0
        if method in ("wait","uncertainty_threshold") and not calibration:
            raise ValueError(f"{method} requires a disjoint training calibration artifact")
    @property
    def structured(self): return self.method.startswith("codex_cli") or self.method=="wait"
    async def ask(self,messages,max_tokens=1536):
        reply=await self.client.complete(messages,max_tokens=max_tokens)
        self.requests.append(reply.audit()); return reply.content
    @property
    def evidence_v2(self):
        return getattr(self.wm, "evidence_v2", False) is True

    async def propose_revision(self, messages, reference_response, prompt):
        system = PROPOSAL_SYSTEM
        if self.benchmark == "appworld":
            system += " Use the available apis object. Print API results and discover API documentation before calling unfamiliar APIs."
        else:
            system += " Use search[keywords] or click[exact visible label]."
        context = [{"role": "system", "content": system}]
        context.extend(message for message in messages if message["role"] != "system")
        context.extend(({"role": "assistant", "content": reference_response}, {"role": "user", "content": prompt}))
        reply = await self.client.complete_json(context)
        request = reply.audit()
        self.requests.append(request)
        if reply.finish_reason == "length":
            return None, "proposal_truncated", request
        try:
            proposal = json.loads(reply.content)
        except ValueError:
            return None, "proposal_invalid_json", request
        if not isinstance(proposal, dict):
            return None, "proposal_invalid_json", request
        candidate = proposal.get("action")
        if not isinstance(candidate, str) or not candidate.strip():
            return None, "proposal_missing_action", request
        return candidate.strip(), None, request
    @property
    def reference_method(self):
        return self.method

    def messages(self,state,history,step=None):
        inst=DOMAIN_INSTRUCTIONS[self.benchmark]
        if self.reference_method in ("vanilla","positive_gain","uncertainty_threshold"): system=inst+"\nReturn only the next action."
        elif self.structured:
            system=(inst+'\nTrack progress, use errors to replan, and avoid repeating no-op actions. '
                'Return JSON {"state":{"goal":"...","completed":[],"pending":[]},"action":"..."} only. '
                'The action must be a string, with newlines escaped in Python code.')
        elif self.benchmark == "appworld":
            system = (inst + "\nReason concisely using Thought: ... then output exactly one Python code block:\n"
                "Action:\n```python\n<executable python code>\n```\nNever wrap code in <action> tags.")
        else: system=inst+"\nReason about the task using Thought: ... then Action: <one action>."
        messages=[{"role":"system","content":system},{"role":"user","content":history[0]["initial"]}]
        events=history[1:]
        if self.structured and len(events)>12:
            old=events[:-10]
            ledger=[{"action":e["action"],"result":e["obs"][:400],"invalid":e.get("invalid",False)} for e in old]
            messages.append({"role":"user","content":json.dumps({"earlier_actions":ledger,"state":self.state_tracker})})
            events=events[-10:]
        for e in events:
            messages.append({"role":"assistant","content":e.get("response",e["action"])})
            messages.append({"role":"user","content":e["obs"]})
        if state["admissible_actions"]:
            # Fixed prefix, not goal-ranked; enumeration can be many thousands of combinations.
            messages[-1]["content"]+="\nCurrent action examples: "+json.dumps(state["admissible_actions"][:80])
        if self.benchmark=="webshop":
            turn=(len(history)-1 if step is None else step)+1
            counter=f"[Step {turn}/{self.budget.max_steps}]"
            messages[-1]["content"]=counter+"\n"+messages[-1]["content"]
            if self.budget.max_steps-turn<3:
                remaining=self.budget.max_steps-turn+1
                messages[-1]["content"]+=f"\n{counter} Only {remaining} action(s) remain. Complete required options and buy if the product matches."
        return messages
    async def _pair_env(self,env,checkpoint,pi0,pi1,for_policy=False):
        # Hidden AppWorld evaluation tests may never guide online decisions.
        if for_policy and self.benchmark=="appworld": return None
        cost=3*len(checkpoint["actions"])+len(pi0)+len(pi1)
        if self.budget.used_tool_actions+cost+1>self.budget.max_tool_actions: return None
        values=[]
        try:
            for plan in (pi0,pi1):
                state=await env.replay_from_start(checkpoint["task_id"],checkpoint["actions"])
                self.budget.used_tool_actions+=len(checkpoint["actions"])
                for action in plan:
                    if state["done"]: break
                    state=await env.step(action); self.budget.used_tool_actions+=1
                result=await env.evaluate(); values.append(result["score"])
        finally:
            await env.restore(checkpoint)
            self.budget.used_tool_actions+=len(checkpoint["actions"])
        return values[1]-values[0]
    async def run(self,env,task_id):
        state=await env.reset(task_id); history=[{"initial":state["obs"]}]
        for step in range(self.budget.max_steps):
            if state["done"] or self.budget.used_tool_actions>=self.budget.max_tool_actions: break
            messages=self.messages(state,history,step); response=await self.ask(messages)
            parse_error=None; obj={}
            try: action,obj=extract_action(response,self.benchmark,self.structured)
            except (ValueError,IndexError) as e: parse_error=str(e); action=""
            if self.structured and not parse_error:
                self.state_tracker=obj.get("state",{}); valid=await env.validate_action(action)
                if not valid["valid"]: parse_error=valid["reason"]
            if parse_error:
                self.traces.append({"step":step,"response":response,"parse_error":parse_error,"action":action})
                history.append({"action":action,"response":response,"obs":"Invalid action: "+parse_error,"invalid":True})
                continue
            if self.wm:
                committed=await env.validate_action(action)
                if not committed["valid"]:
                    history.append({"action":action,"response":response,"obs":"Invalid reference: "+committed["reason"],"invalid":True})
                    self.traces.append({"step":step,"action":action,"parse_error":committed["reason"]})
                    continue
                reference=[action]
                preview,metadata=await self.wm.simulate(state,reference,history[1:]); self.requests.extend(metadata)
                prompt=("World-model foresight of the committed action (possibly wrong): "+json.dumps(preview)+
                    '\nSuggest one targeted alternative. Return JSON {"action":"..."}; keep the same action only if no useful alternative exists.')
                proposal_problem = None
                diagnostics = {}
                if self.evidence_v2:
                    diagnostics["wm_preview_requests"] = metadata
                    try:
                        require_complete_observations([(preview,metadata)])
                    except InvalidWorldModelObservation as exc:
                        candidate, proposal_problem = action, exc.reason
                    else:
                        candidate, proposal_problem, request = await self.propose_revision(messages,response,prompt)
                        diagnostics["proposal_request"] = request
                        if candidate is None:
                            candidate = action
                        elif self.benchmark == "webshop" and candidate.lower().startswith("click["):
                            if candidate.lower() not in {item.lower() for item in state.get("admissible_actions", ())}:
                                proposal_problem = "nonvisible_webshop_click"
                else:
                    candidate_response=await self.ask(messages+[{"role":"assistant","content":response},
                        {"role":"user","content":prompt}])
                    try:
                        candidate=json_object(candidate_response)["action"]
                        if not isinstance(candidate,str):raise ValueError("Candidate must be a string")
                    except (ValueError,KeyError,TypeError): candidate=action
                valid={"valid":False} if proposal_problem else await env.validate_action(candidate)
                if valid["valid"] and candidate!=action:
                    try:
                        reuse_preview = getattr(self.wm, "baseline_fast_single_pass", False) is True
                        pairing = {"reference_preview": (preview, metadata)} if reuse_preview else {}
                        pair=await self.wm.pair(state,reference,[candidate],history[1:],**pairing)
                        for sample in pair["samples"]:
                            self.requests.extend(sample["requests"][len(metadata) if reuse_preview else 0:])
                        cal=self.cal or {}
                        xi=sampling_boundary(1,self.wm.n_sim,cal.get("delta",0.1),cal.get("variance_scale",1.0))
                        gate=decide(self.method,pair["S"],pair["u"],q_alpha=cal.get("q_alpha",0),
                           xi=xi,tau_u=cal.get("tau_u",0),
                           verification_budget=self.budget.verification_calls-self.budget.used_verifications)
                        checkpoint=await env.snapshot()
                        decision={"decision_id":f"{task_id}:{step}","step":step,"pi0":reference,"pi1":[candidate],**diagnostics,
                            **{k:pair[k] for k in ("S","u","disagreement","prompt_sha256")},**gate,
                            "L_env":None,"verified_gain":None,"is_harmful":None,"checkpoint":checkpoint,
                            "audit_scope":"one_step_score_gain","simulation_samples":pair["samples"]}
                        if gate["decision"]=="Verify":
                            decision["verification_query"]="paired_replay"
                            decision["estimated_verification_env_actions"]=3*len(checkpoint["actions"])+len(reference)+1
                            decision["decision_flipping_potential"]=max(0.,pair["S"]-xi)/max(1e-12,decision["B"])
                            gain=await self._pair_env(env,checkpoint,reference,[candidate],for_policy=True)
                            if gain is not None:
                                self.budget.used_verifications+=1; decision["L_env"]=gain; decision["verified_gain"]=gain
                                decision["accepted"]=max(decision["L"],gain)>0
                                decision["decision"]="Verified" if decision["accepted"] else "Fallback"
                                if decision["accepted"]: self.verification_accepted+=1
                            else:
                                decision["decision"]="Fallback"; decision["accepted"]=False; decision["verification_unavailable"]=True
                        if decision["accepted"]: action=candidate
                        decision["committed_reference"]=True
                        self.decisions.append(decision)
                    except (ValueError,KeyError,TypeError) as exc:
                        reason = "world_model_format_error"
                        if isinstance(exc, (InvalidWorldModelObservation, InvalidWorldModelJudgment)):
                            pair_requests = exc.requests[len(metadata):] if reuse_preview else exc.requests
                            self.requests.extend(pair_requests)
                            diagnostics["wm_rejected_pair_requests"] = pair_requests
                            reason = exc.reason
                        if isinstance(exc, InvalidWorldModelJudgment):
                            self.requests.extend(exc.judgments)
                            diagnostics["wm_rejected_judge_requests"] = exc.judgments
                        self.decisions.append({"decision_id":f"{task_id}:{step}","step":step,
                            "pi0":reference,"pi1":[candidate],"S":None,"u":None,"B":None,"xi":None,**diagnostics,
                            "L":None,"L_env":None,"decision":"Fallback","accepted":False,
                            "verified_gain":None,"is_harmful":None,"committed_reference":True,
                            "fallback_reason":reason,"format_error":type(exc).__name__,
                            "checkpoint":await env.snapshot(),"audit_scope":"one_step_score_gain"})
                else:
                    # Every WM decision is logged, including identical/invalid revisions.
                    self.decisions.append({"decision_id":f"{task_id}:{step}","step":step,"pi0":reference,
                        "pi1":[candidate],"S":None,"u":None,"B":None,"xi":None,"L":None,"L_env":None,**diagnostics,
                        "decision":"Fallback","accepted":False,"verified_gain":None,"is_harmful":None,
                        "candidate_valid":valid["valid"],"committed_reference":True,
                        "fallback_reason":proposal_problem or ("identical_candidate" if candidate==action else "invalid_candidate"),
                        "checkpoint":await env.snapshot(),"audit_scope":"one_step_score_gain"})
            state=await env.step(action); self.budget.used_tool_actions+=1; self.actions.append(action)
            self.traces.append({"step":step,"action":action,"response":response,"observation":state["obs"],
                "reward":state["reward"],"done":state["done"],"state_tracker":self.state_tracker if self.structured else None})
            history.append({"action":action,"response":response,"obs":state["obs"]})
        final=await env.evaluate()
        # Post-task audits never feed the policy and are charged separately.
        from .auditing import audit_decisions
        audit_steps=await audit_decisions(env,task_id,self.decisions,self.audit_rate)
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
