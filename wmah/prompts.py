import json
import re


def clip_webshop(text, byte_limit):
    return text.encode("utf-8")[:byte_limit].decode("utf-8", errors="ignore")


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
    choice = (
        re.search(
            r"(?m)^\s*" + re.escape(action) + r":\s*(focus on .+)$", observation, re.I
        )
        if (action.isdigit() and observation.lstrip().startswith("Ambiguous request:"))
        else None
    )
    if choice:
        return choice[1].strip()
    if action.lower().startswith("focus on "):
        return action
    return None


def compact_webshop(text, limit):
    sections = dict.fromkeys(
        section.strip() for section in text.split("[SEP]") if section.strip()
    )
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


DOMAIN_INSTRUCTIONS = {
    "alfworld": "Use one ALFWorld command, e.g. go to cabinet 1, open cabinet 1, take mug 1 from cabinet 1, put mug 1 in/on sinkbasin 1, clean mug 1 with sinkbasin 1, heat mug 1 with microwave 1, cool mug 1 with fridge 1, use desklamp 1, inventory, look.",
    "sciworld": "Use one ScienceWorld command. Examples: look around, inventory, open door to kitchen, go to kitchen, examine thermometer, pick up cup, move cup to sink, activate sink, focus on water. Solve the stated task.",
    "webshop": "Use search[keywords] or click[exact visible label]. Choose required options and Buy Now only for a matching product.",
    "appworld": "The action must contain executable Python source, without prose inside the action. For example: print(apis.api_docs.show_app_descriptions()). apis is already available. Always wrap read, query, and documentation API calls in print(...) to see the result. A bare call can report 'Execution successful.' with no output. Discover API documentation for signatures, then verify task constraints and mutation results before calling apis.supervisor.complete_task(). Each code block is one environment action.",
}


def forecast_prompt(benchmark, state, reference, history, memory=""):
    def shorten(value, limit):
        return str(value)[:limit]

    context = dict(
        task=shorten(history[0]["initial"], 4000),
        observation=shorten(state["obs"], 10000),
        reference=reference,
        recent=[
            {
                key: shorten(event[key], limit)
                for key, limit in (("action", 450), ("obs", 650), ("invalid", 20))
                if key in event
            }
            for event in history[-6:]
        ],
    )
    if memory:
        context["wm_transition_memory"] = memory
    turn, tokens, response_format = TURN, 512, {"type": "json_object"}
    if benchmark == "webshop":
        turn, tokens, response_format = WEB_TURN, WEB_WM_TOKENS, WEB_RESPONSE
        context["task"] = compact_webshop(context["task"], 1800)
        context["observation"] = compact_webshop(str(state["obs"]), 3600)
        context["visible_click_actions"] = [
            a
            for a in state.get("admissible_actions", ())[:60]
            if a.lower().startswith("click[")
        ]
        for event in context["recent"]:
            if "obs" in event:
                event["obs"] = compact_webshop(event["obs"], 300)
        if memory:
            context["wm_transition_memory"] = compact_webshop(
                context["wm_transition_memory"], 1200
            )
    elif benchmark == "appworld":
        turn = APPWORLD_TURN
        context["visible_api_docs"] = [
            event["obs"][:3000]
            for event in history[1:]
            if "apis.api_docs." in event.get("action", "") and not event.get("invalid")
        ][-4:]
    elif benchmark in ("alfworld", "sciworld") and state.get("admissible_actions"):
        context["admissible_actions"] = list(state.get("admissible_actions", ()))[:80]
    if benchmark == "sciworld":
        turn = SCIWORLD_TURN
    payload = json.dumps(context, ensure_ascii=False)
    return turn, payload, tokens
