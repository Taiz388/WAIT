"""Paired fresh rollouts using the pinned Qwen-AgentWorld domain prompts."""
import asyncio, hashlib, json, math, re, statistics
from ..config import ROOT

WEB_OBSERVATION = re.compile(r"<predicted_observation>(.*?)</predicted_observation>", re.S)


class InvalidWorldModelObservation(ValueError):
    reason = "wm_obs_empty_or_truncated"

    def __init__(self, requests):
        super().__init__(self.reason)
        self.requests = requests


class InvalidWorldModelJudgment(ValueError):
    reason = "world_model_format_error"

    def __init__(self, simulations, judgments):
        super().__init__(self.reason)
        self.requests = [request for pair in simulations for _, metadata in pair for request in metadata]
        self.judgments = [reply.audit() for reply in judgments]


def observation_is_complete(content, finish_reason, benchmark):
    if finish_reason not in (None, "stop") or not content.strip():
        return False
    if benchmark != "webshop":
        return True
    block = WEB_OBSERVATION.fullmatch(content.strip())
    return bool(block and block[1].strip() and re.search(r"</?predicted_observation>", block[1]) is None)


def require_complete_observations(simulations):
    requests = [request for _, metadata in simulations for request in metadata]
    if any(not trajectory or len(trajectory) != len(metadata)
           or any(request.get("wm_observation_valid") is not True for request in metadata)
           for trajectory, metadata in simulations):
        raise InvalidWorldModelObservation(requests)


def json_object(text):
    decoder=json.JSONDecoder()
    for i,c in enumerate(text):
        if c=="{":
            try: return decoder.raw_decode(text[i:])[0]
            except ValueError: continue
    raise ValueError("Expected a JSON object")
class WorldModel:
    def __init__(self,client,benchmark,n_sim=4,horizon=1,evidence_v2=False,*,baseline_fast_single_pass=False):
        if baseline_fast_single_pass and (n_sim != 1 or not evidence_v2):
            raise ValueError("Reference preview reuse requires one sample and evidence v2")
        self.baseline_fast_single_pass = baseline_fast_single_pass
        self.client=client; self.benchmark=benchmark; self.n_sim=n_sim; self.horizon=horizon
        self.evidence_v2=evidence_v2
        self.domain="web" if benchmark=="webshop" else "mcp"
        p=ROOT/"benchmarks/Qwen-AgentWorld/prompts"/self.domain/"system_prompt.txt"
        self.prompt=p.read_text().replace("{tool_definitions}","Environment step(action: str) -> observation text.").replace("{demonstrations}","")
        self.prompt_sha256=hashlib.sha256(p.read_bytes()).hexdigest()
    async def simulate(self,state,plan,history):
        current=state["obs"]; trajectory=[]; metadata=[]
        max_tokens = 256
        if self.evidence_v2 and self.benchmark == "webshop":
            from ..phase18_runtime import WEB_OBS_MAX_TOKENS
            max_tokens = WEB_OBS_MAX_TOKENS
        for action in plan[:self.horizon]:
            payload={"Historical Context":history[-6:],"Current State":current,
                "Current Tool Call":{"name":self.benchmark+".step","arguments":{"action":action}},
                "Current Page State":current,"Browser Action":action}
            r=await self.client.complete([{"role":"system","content":self.prompt},
                {"role":"user","content":json.dumps(payload)}],temperature=0.7,max_tokens=max_tokens)
            current=r.content
            request=r.audit()
            if self.evidence_v2:
                request["wm_observation_valid"] = observation_is_complete(current,r.finish_reason,self.benchmark)
            trajectory.append({"action":action,"predicted_observation":current}); metadata.append(request)
        return trajectory,metadata
    async def pair(self,state,pi0,pi1,history,*,reference_preview=None):
        if (reference_preview is not None) != self.baseline_fast_single_pass:
            raise ValueError("Reference preview must be supplied exactly in single-pass mode")
        if reference_preview is not None:
            require_complete_observations([reference_preview])
            if [item["action"] for item in reference_preview[0]] != pi0:
                raise ValueError("Preview does not match the reference action")

        async def simulate_pair():
            if reference_preview is not None:
                return reference_preview, await self.simulate(state,pi1,history)
            return await asyncio.gather(self.simulate(state,pi0,history),self.simulate(state,pi1,history))

        async def judge(a,b):
            judge=("Assess progress toward the stated task using ONLY these simulated trajectories. "
                "Return JSON with reference_value, candidate_value, novelty, format_confidence, all in [0,1]. "
                "Values estimate visible task progress. Do not invent actual outcomes.")
            return await self.client.complete([{"role":"system","content":judge},
                {"role":"user","content":json.dumps({"goal_state":state["obs"],"reference":a[0],"candidate":b[0]})}],
                max_tokens=128,temperature=0.0)

        def assess(a,b,r):
            j=json_object(r.content)
            vals={k:float(j[k]) for k in ("reference_value","candidate_value","novelty","format_confidence")}
            if any(not math.isfinite(x) or not 0<=x<=1 for x in vals.values()): raise ValueError("Invalid WM value range")
            return {"gain":vals["candidate_value"]-vals["reference_value"],**vals,
                    "reference":a[0],"candidate":b[0],"requests":a[1]+b[1]+[r.audit()]}
        async def one():
            a,b=await simulate_pair()
            return assess(a,b,await judge(a,b))

        if self.evidence_v2:
            simulations=await asyncio.gather(*(simulate_pair() for _ in range(self.n_sim)))
            require_complete_observations([side for pair in simulations for side in pair])
            judgments=await asyncio.gather(*(judge(*pair) for pair in simulations))
            try:
                samples=[assess(*pair, reply) for pair, reply in zip(simulations, judgments)]
            except (ValueError, KeyError, TypeError) as exc:
                raise InvalidWorldModelJudgment(simulations, judgments) from exc
        else:
            samples=await asyncio.gather(*(one() for _ in range(self.n_sim)))
        gains=[x["gain"] for x in samples]
        disagreement=statistics.stdev(gains) if len(gains)>1 else 0.
        novelty=statistics.mean(x["novelty"] for x in samples)
        format_error=statistics.mean(1-x["format_confidence"] for x in samples)
        return {"S":statistics.mean(gains),"u":disagreement+0.25*novelty+0.25*format_error,
                "disagreement":disagreement,"samples":samples,"prompt_sha256":self.prompt_sha256}
