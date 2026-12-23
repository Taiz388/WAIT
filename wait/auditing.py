"""Uniform post-task isolated outcome/progress measurement for every WM policy."""

import ast
import hashlib
import json
import math
import re

AUDIT_VERSION = "counterfactual_progress_v1"
SPARSE = {"alfworld", "appworld"}
FAILURE = re.compile(
    r"nothing happens|invalid (?:action|command)|not (?:a )?valid|"
    r"can't|cannot|you (?:already|don't|do not)|traceback|"
    r"(?:^|\n)\s*\w*(?:error|exception)\s*:|error calling|failed to",
    re.I,
)


def normalized(value):
    return " ".join(str(value).split()).casefold()


def canonical_observation(value, benchmark):
    """Only unordered ScienceWorld inventory bullets may change order on reset.

    Preserve case, duplicates, headers and all narrative/action feedback. This
    does not treat arbitrary word/line permutations as the same observation.
    """
    lines = [line.rstrip() for line in str(value).replace("\r\n", "\n").splitlines()]
    if benchmark == "sciworld":
        result = []
        group = []
        for line in lines + [None]:
            if line is not None and line.startswith("\t"):
                group.append(line)
            else:
                result.extend(sorted(group))
                group = []
                if line is not None:
                    result.append(line)
        return "\n".join(result).strip()
    return str(value)


def comparable_state(state, benchmark):
    if benchmark != "sciworld":
        return state
    result = dict(state, obs=canonical_observation(state["obs"], benchmark))
    if "admissible_actions" in result:
        result["admissible_actions"] = sorted(result["admissible_actions"])
    return result


def audit_checkpoint_digest(state, benchmark, canonical):
    evidence = comparable_state(state, benchmark) if canonical else state
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()


def progress_score(
    obs_before, action, obs_after, env_info=None, history=(), benchmark="alfworld"
):
    """Bounded local proxy from real replay, never model predictions or method ID.

    Confirmed new navigation/object/state changes and successful API outputs: +.5;
    explicit failures, unchanged observations and repeated action/result: -.5.
    Information commands and known-location moves are neutral. A put is never
    considered a regressive drop merely because it removes inventory.
    """
    if benchmark == "appworld":
        transition = appworld_transition(
            {"obs": obs_before},
            action,
            {"obs": obs_after, "info": env_info},
            history,
            action,
        )
        return transition["progress"], transition["reason"]
    info = env_info or {}
    before, after, key = (
        normalized(obs_before),
        normalized(obs_after),
        normalized(action),
    )
    seen = {(normalized(x["action"]), normalized(x["obs"])) for x in history}
    if (
        info.get("error")
        or info.get("invalid_action")
        or FAILURE.search(str(obs_after))
    ):
        return -0.5, "environment_failure"
    if not after or after == before:
        return -0.5, "unchanged_observation"
    if (key, after) in seen:
        return -0.5, "repeated_action_result"
    if info.get("regressive") or info.get("object_lost"):
        return -0.5, "environment_regression"
    if key.startswith(("drop ", "discard ")) and re.search(
        r"\b(?:drop|discard)\b", after
    ):
        return -0.5, "explicit_object_drop"
    if key in ("look", "look around", "inventory") or key.startswith(
        ("examine ", "look at ")
    ):
        return 0.0, "information_only"
    if key.startswith(("go to ", "go ")):
        if any(normalized(x["action"]) == key for x in history):
            return 0.0, "known_location_move"
        if (
            after.startswith(("you arrive at ", "you move to "))
            or "this room is called " in after
        ):
            return 0.5, "new_location"
    if re.search(
        r"\byou (?:take|pick up|open|close|put|clean|heat|cool|turn on|turn off|activate|deactivate|move|pour|mix|dunk|connect|disconnect|use|eat|water|plant|wait|decide to wait)\b|\bis now (?:activated|deactivated|open|closed|connected|disconnected)\b",
        after,
    ):
        return 0.5, "confirmed_state_change"
    return 0.0, "neutral_unclassified"


APPWORLD_GAIN_TARGET = "appworld_visible_evidence_progress"
APPWORLD_FAILURE = re.compile(
    r"traceback \(most recent call last\)|"
    r"^\s*(?:exception\b|(?:execution|api call) (?:failed|error)\b|"
    r"(?:invalid|unknown|unsupported) (?:api|action|argument)\b|"
    r"(?:error calling|failed to execute)\b|\w*(?:error|exception)(?:\s*:|\s*$))",
    re.I | re.M,
)
APPWORLD_EMPTY = {"", "none", "null", "[]", "{}", "()", "''", '""'}
APPWORLD_SUCCESS = "execution successful."
APPWORLD_MUTATIONS = {"pay", "transfer", "like", "follow", "book", "cancel", "reply"}
APPWORLD_MUTATION_PREFIXES = tuple(
    verb + "_"
    for verb in "create update delete send add remove pay transfer like follow book cancel post put patch mark reply set".split()
)
APPWORLD_STOP = frozenset(
    """
    about account action after all already and api app are before can current data details each
    find first for from get give has have here how into its list make more most name need new
    only other please result return search see should show some take task than that the their
    them then there these they thing this those through use using want was were what when where
    which who will with would you your
""".split()
)


def appworld_failure(state):
    info = state.get("info") or {}
    return (
        state.get("invalid")
        or info.get("error")
        or info.get("invalid_action")
        or APPWORLD_FAILURE.search(str(state["obs"]))
    )


def appworld_api_calls(action):
    try:
        tree = ast.parse(action.strip())
    except SyntaxError:
        return set()
    return {
        (call.func.value.attr, call.func.attr)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Attribute)
        and isinstance(call.func.value.value, ast.Name)
        and call.func.value.value.id == "apis"
    }


def appworld_matching_output(output, instruction, calls):
    if calls == {("api_docs", "show_app_descriptions")}:
        return False
    try:
        data = json.loads(output)
    except ValueError:
        try:
            data = ast.literal_eval(output)
        except (ValueError, SyntaxError):
            data = None
    task_words = set(re.findall(r"\w+", instruction.casefold())) - APPWORLD_STOP
    relevant = {word for word in task_words if len(word) > 2 or word.isdecimal()}
    structured = isinstance(data, (dict, list, tuple, set))
    api_docs = any(app == "api_docs" for app, _ in calls)
    identifier = re.fullmatch(r"[\w-]+", output) and any(
        char.isdigit() for char in output
    )
    return (structured or api_docs or identifier) and bool(
        relevant & set(re.findall(r"\w+", output.casefold()))
    )


def appworld_transition(before, action, after, history, reference_action):
    """Score a replayed AppWorld action against the visible instruction and prefix."""
    observation = str(after["obs"])
    output = normalized(observation)
    calls = appworld_api_calls(action)
    mutating = any(
        name in APPWORLD_MUTATIONS or name.startswith(APPWORLD_MUTATION_PREFIXES)
        for _, name in calls
    )
    if any(name == "complete_task" for _, name in calls):
        mutating = any(
            name == "complete_task" for _, name in appworld_api_calls(reference_action)
        )
    if appworld_failure(after):
        progress, reason = -0.5, "environment_failure"
    elif output in APPWORLD_EMPTY:
        progress, reason = 0.0, "empty_output"
    elif output == APPWORLD_SUCCESS:
        progress, reason = (
            (0.5, "successful_mutation") if mutating else (-0.25, "unprinted_output")
        )
    elif any(
        normalized(event.get("obs", "")) == output
        for event in history
        if "action" in event
    ):
        progress, reason = -0.25, "repeated_observation"
    elif output == normalized(before["obs"]):
        progress, reason = 0.0, "unchanged_observation"
    elif mutating:
        progress, reason = 0.5, "successful_mutation"
    elif any("action" in event for event in history) and appworld_failure(before):
        progress, reason = 0.5, "recovered_from_failure"
    elif appworld_matching_output(
        observation.strip(), history[0].get("initial", "") if history else "", calls
    ):
        progress, reason = 0.5, "matching_visible_output"
    else:
        progress, reason = 0.25, "fresh_output"
    return dict(
        action=action,
        obs_before=before["obs"],
        obs_after=after["obs"],
        info=after.get("info", {}),
        progress=progress,
        reason=reason,
    )


WEBSHOP_PROGRESS = "webshop_visible_evidence"
WEBSHOP_PURCHASE_REPAIR = "webshop_visible_purchase_repair"
WEBSHOP_GAIN_TARGET = "webshop_environment_score_or_visible_evidence_progress"
WEBSHOP_PRICE_CAP = re.compile(
    r"(?:price\s+)?(?:lower|less)\s+than\s+\$?([\d,]+(?:\.\d+)?)\s*(?:dollars)?", re.I
)
WEBSHOP_PRICE = re.compile(r"^price:\s*\$\s*([\d,]+(?:\.\d+)?)", re.I)
WEBSHOP_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
WEBSHOP_STOP = frozenset(
    """
    a an and are as at be but buy can find for from has have i in is it like
    looking me my need of on one or please purchase should some than that
    the their these they this to want was which will with would you your
    price lower less dollars dollar
""".split()
)


def webshop_sections(obs):
    parts = [part.strip() for part in re.split(r"\[SEP\]|\r?\n", obs) if part.strip()]
    for index, part in enumerate(parts):
        if part.casefold() == "instruction:" and index + 1 < len(parts):
            return parts[index + 1], parts[index + 2 :]
    return "", parts


def webshop_product(obs):
    _, parts = webshop_sections(obs)
    if not any(normalized(part) == "buy now" for part in parts):
        return None
    for index, part in enumerate(parts):
        price = WEBSHOP_PRICE.match(part)
        if price and index:
            return parts[index - 1], float(price[1].replace(",", ""))
    return None


def webshop_words(value):
    return [
        word
        for word in WEBSHOP_WORD.findall(value.casefold())
        if word not in WEBSHOP_STOP
    ]


def webshop_transition(before, action, after, history):
    """Score one visible transition against the replayed task instruction."""
    initial = history[0]["initial"]
    instruction, sections = webshop_sections(initial)
    if not instruction and sections:
        instruction = sections[0]
    prior_pages = {
        normalized(event.get("obs", event.get("initial", ""))) for event in history
    }
    prior_actions = {
        normalized(event["action"]) for event in history if "action" in event
    }
    key, observation = normalized(action), normalized(after["obs"])
    info = after.get("info") or {}
    before_product, product = (
        webshop_product(before["obs"]),
        webshop_product(after["obs"]),
    )
    cap = WEBSHOP_PRICE_CAP.search(instruction)
    keywords = set(webshop_words(WEBSHOP_PRICE_CAP.sub("", instruction)))
    click = re.fullmatch(r"click\[(.+)\]", key)
    option = webshop_words(click[1]) if click else []
    visible = key in {
        normalized(action) for action in before.get("admissible_actions", ())
    }
    task_words = WEBSHOP_WORD.findall(instruction.casefold())
    option_required = option and re.search(
        r"(?<!\S)" + re.escape(" ".join(option)) + r"(?!\S)", " ".join(task_words)
    )
    if (
        info.get("error")
        or info.get("invalid_action")
        or after.get("invalid")
        or (
            not product and FAILURE.search("\n".join(webshop_sections(after["obs"])[1]))
        )
    ):
        progress, reason = -0.5, "environment_failure"
    elif (
        product
        and product == before_product
        and visible
        and option_required
        and key not in prior_actions
        and (cap is None or product[1] < float(cap[1].replace(",", "")))
    ):
        progress, reason = 0.5, "required_visible_option"
    elif (
        not observation
        or observation == normalized(before["obs"])
        or observation in prior_pages
    ):
        progress, reason = -0.5, "unchanged_or_repeated_page"
    elif product and product != before_product:
        matched = keywords.intersection(webshop_words(product[0]))
        price_matches = cap is None or product[1] < float(cap[1].replace(",", ""))
        if price_matches and (len(matched) >= 2 or len(matched) == len(keywords) == 1):
            progress, reason = 0.5, "matching_visible_product"
        else:
            progress, reason = 0.0, "unconfirmed_product_match"
    else:
        progress, reason = 0.0, "ambiguous_visible_progress"
    price_violation = (
        before_product is not None
        and cap is not None
        and before_product[1] >= float(cap[1].replace(",", ""))
    )
    if (
        reason in ("ambiguous_visible_progress", "unchanged_or_repeated_page")
        and price_violation
        and visible
        and key == "click[back to search]"
        and product is None
        and observation != normalized(before["obs"])
    ):
        progress, reason = 0.5, "backtrack_over_price_cap"
    return dict(
        action=action,
        obs_before=before["obs"],
        obs_after=after["obs"],
        progress=progress,
        reason=reason,
    )


def webshop_gain(branches):
    reference, candidate = branches
    score_delta = candidate["score"] - reference["score"]
    reward_delta = candidate["reward"] - reference["reward"]
    if not math.isfinite(score_delta) or not math.isfinite(reward_delta):
        raise ValueError("Nonfinite WebShop counterfactual reward")
    if len(reference["transitions"]) == len(candidate["transitions"]) == 1:
        for purchase, repair, direction in (
            (reference, candidate, 1),
            (candidate, reference, -1),
        ):
            terminal, continuation = (
                purchase["transitions"][0],
                repair["transitions"][0],
            )
            terminal_score = purchase["score"] or purchase["reward"]
            if (
                purchase["done"]
                and 0 < terminal_score < 1
                and normalized(terminal["action"]) == "click[buy now]"
                and not repair["done"]
                and repair["score"] == repair["reward"] == 0
                and continuation["reason"]
                in ("required_visible_option", "backtrack_over_price_cap")
                and terminal["obs_before"] == continuation["obs_before"]
            ):
                return direction * 0.5, WEBSHOP_PURCHASE_REPAIR
    if (
        score_delta
        or reward_delta
        or any(branch["done"] or branch["reward"] for branch in branches)
    ):
        return score_delta or reward_delta, "observable_environment_delta_score"
    progress = [
        sum(step["progress"] for step in branch["transitions"]) for branch in branches
    ]
    return max(-0.5, min(0.5, progress[1] - progress[0])), WEBSHOP_PROGRESS


def counterfactual_gain(benchmark, branches):
    if benchmark == "webshop":
        return webshop_gain(branches)
    if benchmark == "appworld":
        return branches[1]["progress"] - branches[0]["progress"], APPWORLD_GAIN_TARGET
    delta = branches[1]["score"] - branches[0]["score"]
    if not math.isfinite(delta):
        raise ValueError("Nonfinite counterfactual score")
    if delta != 0 or benchmark not in SPARSE or any(x["done"] for x in branches):
        return delta, "outcome_score"
    return max(
        -1.0, min(1.0, branches[1]["progress"] - branches[0]["progress"])
    ), "intermediate_progress"


async def replay_visible_prefix(env, task_id, actions, include_initial=False):
    state = await env.replay_from_start(task_id, [])
    history = [{"initial": state["obs"]}] if include_initial else []
    for action in actions:
        if state["done"]:
            raise ValueError("Checkpoint continues after terminal state")
        state = await env.step(action)
        history.append(dict(action=action, obs=state["obs"]))
    return state, history


async def measure_decision(env, task_id, decision):
    checkpoint = decision["checkpoint"]
    benchmark = getattr(env, "benchmark", None)
    branches = []
    steps = 0
    checkpoint_state = None
    for plan in (decision["pi0"], decision["pi1"]):
        state, history = await replay_visible_prefix(
            env,
            task_id,
            checkpoint["actions"],
            include_initial=benchmark in ("webshop", "appworld"),
        )
        steps += len(checkpoint["actions"])
        if checkpoint_state is None:
            checkpoint_state = state
        elif comparable_state(state, benchmark) != comparable_state(
            checkpoint_state, benchmark
        ):
            raise ValueError("Counterfactual checkpoint replay mismatch")
        normalized = (
            checkpoint.get("inventory_normalized_digest")
            if benchmark == "sciworld"
            else None
        )
        verified = audit_checkpoint_digest(state, benchmark, normalized is not None)
        expected = normalized or checkpoint.get("observation_digest")
        if expected and verified != expected:
            raise ValueError("Checkpoint observation digest changed")
        if decision.get("audit_expected_obs") is not None and canonical_observation(
            state["obs"], benchmark
        ) != canonical_observation(decision["audit_expected_obs"], benchmark):
            raise ValueError("Recorded checkpoint observation differs from replay")
        transitions = []
        for index, action in enumerate(plan):
            if state["done"]:
                break
            before = state
            state = await env.step(action)
            steps += 1
            if benchmark == "webshop":
                transitions.append(webshop_transition(before, action, state, history))
            elif benchmark == "appworld":
                reference = decision["pi0"]
                reference_action = reference[index] if index < len(reference) else ""
                transitions.append(
                    appworld_transition(
                        before, action, state, history, reference_action
                    )
                )
            else:
                progress, reason = progress_score(
                    before["obs"],
                    action,
                    state["obs"],
                    state.get("info"),
                    history,
                    benchmark,
                )
                transitions.append(
                    dict(
                        action=action,
                        obs_before=before["obs"],
                        obs_after=state["obs"],
                        info=state.get("info", {}),
                        progress=progress,
                        reason=reason,
                    )
                )
            history.append(dict(action=action, obs=state["obs"]))
        score = (
            None if benchmark == "appworld" else float((await env.evaluate())["score"])
        )
        branches.append(
            dict(
                score=score,
                reward=float(state.get("reward", 0)),
                done=bool(state["done"]),
                progress=max(-0.5, min(0.5, sum(t["progress"] for t in transitions))),
                transitions=transitions,
            )
        )
    gain, scope = counterfactual_gain(benchmark, branches)
    return (
        gain,
        dict(
            version=AUDIT_VERSION,
            scope=scope,
            checkpoint_actions=list(checkpoint["actions"]),
            checkpoint_observation=checkpoint_state["obs"],
            observation_comparison="unordered_inventory_bullets"
            if benchmark == "sciworld"
            else "exact",
            branches=branches,
        ),
        steps,
    )


async def audit_decisions(env, task_id, decisions, audit_rate, strict=False):
    audit_steps = 0
    for d in decisions:
        sampled = (
            int(hashlib.sha256(d["decision_id"].encode()).hexdigest()[:8], 16)
            / 0xFFFFFFFF
            < audit_rate
        )
        selected = bool(d["accepted"]) or sampled
        d["audit_selected"] = selected
        if selected and (d["accepted"] or d.get("S") is not None):
            # Measure independently from the online replay and record audit provenance.
            try:
                gain, evidence, steps = await measure_decision(env, task_id, d)
            except (ValueError, RuntimeError) as exc:
                if strict:
                    raise
                # A post-task measurement failure must not erase an actual task
                # outcome. Explicit missing audits block publication/gates.
                d.update(
                    verified_gain=None,
                    is_harmful=None,
                    audit_error=type(exc).__name__ + ": " + str(exc),
                    audit_evidence=dict(version=AUDIT_VERSION, scope="unmeasured"),
                    audit_scope=AUDIT_VERSION,
                )
            else:
                d.pop("audit_error", None)
                d.update(
                    verified_gain=gain,
                    audit_evidence=evidence,
                    audit_scope=AUDIT_VERSION,
                )
                audit_steps += steps
        if d["accepted"]:
            gain = d.get("verified_gain")
            if (gain is None or not math.isfinite(gain)) and not d.get("audit_error"):
                raise ValueError("Accepted revision lacks a finite measured audit")
            d["is_harmful"] = (
                gain < 0 if gain is not None and math.isfinite(gain) else None
            )
        d.pop("checkpoint", None)
        d.pop("audit_expected_obs", None)
    return audit_steps
