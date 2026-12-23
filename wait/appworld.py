"""Checks for stable, documented AppWorld replacement actions."""

import ast
import re

DISCOVERY = re.compile(r"\bapis\.[a-zA-Z_]\w*\.[a-zA-Z_]\w*\b")
INTROSPECTION = {
    "__dict__",
    "dir",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "eval",
    "exec",
    "compile",
    "__import__",
}
DISCOVERY_APIS = {
    "apis.api_docs.show_app_descriptions",
    "apis.api_docs.show_api_descriptions",
    "apis.api_docs.show_api_doc",
}


def call_name(call):
    return getattr(call.func, "attr", getattr(call.func, "id", None))


def action_structure(source):
    tree = ast.parse(source)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    calls = []
    for node, parent in parents.items():
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("introspection")
        if not isinstance(node, ast.Name):
            continue
        if node.id in INTROSPECTION:
            raise ValueError("introspection")
        if node.id != "apis":
            continue
        members = ["apis"]
        target = node
        while isinstance(parents.get(target), ast.Attribute):
            target = parents[target]
            members.append(target.attr)
        call = parents.get(target)
        if (
            len(members) != 3
            or not isinstance(call, ast.Call)
            or call.func is not target
        ):
            raise ValueError("indirect_api")
        calls.append((".".join(members), call))
    return tree, calls


def appworld_candidate(reference, candidate, visible):
    try:
        old, old_calls = action_structure(reference)
        new, new_calls = action_structure(candidate)
    except (SyntaxError, ValueError, RecursionError):
        return "unsafe_appworld_code", False

    old_functions = [node for node in ast.walk(old) if isinstance(node, ast.Call)]
    new_functions = [node for node in ast.walk(new) if isinstance(node, ast.Call)]
    if any(call_name(call) == "complete_task" for call in new_functions) and not any(
        call_name(call) == "complete_task" for call in old_functions
    ):
        return "premature_appworld_complete_task", False

    old_apis = {name for name, _ in old_calls}
    documented = old_apis | DISCOVERY_APIS | set(DISCOVERY.findall(visible))
    if any(name not in documented for name, _ in new_calls):
        return "undocumented_appworld_api", False

    # Allow direct simulation only for printing the result of the existing call.
    # Paired replay handles changes to arguments, control flow, API calls or state.
    if (
        old_calls
        and len(old.body) == len(new.body) == 1
        and isinstance(old.body[0], ast.Expr)
    ):
        statement = new.body[0]
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "print"
                and len(call.args) == 1
                and not call.keywords
                and ast.dump(call.args[0]) == ast.dump(old.body[0].value)
            ):
                return None, True
    return None, False
