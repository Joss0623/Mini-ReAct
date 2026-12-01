"""Verifiable final answer + witnessed execution, not FINISH/format alone."""
import ast
from dataclasses import dataclass, asdict
import math
import re

from minireact.tools import Tools


def same_expression(left, right):
    try:
        return ast.dump(ast.parse(left, mode="eval")) == ast.dump(ast.parse(right, mode="eval"))
    except (ValueError, SyntaxError, TypeError):
        return False


@dataclass(frozen=True)
class Reward:
    total: float
    success: bool
    progress: float
    correct_answer: bool
    correct_source: bool
    false_finish: bool
    tool_errors: int

    def to_dict(self):
        return asdict(self)


def score(task, result, mode="process"):
    if mode not in {"outcome", "process"}:
        raise ValueError("Unknown reward mode")
    # The final answer must contain exactly the requested number, plus a source
    # for wiki tasks; listing a bag of candidate numbers does not pass.
    text = re.sub(r"https?://\S+", "", result.answer)
    numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", text)
    correct = len(numbers) == 1 and math.isclose(float(numbers[0]), float(task.answer), abs_tol=1e-8)
    source = not task.person or Tools.page_url(task.person) in result.answer
    stage, fault, pending = 0, False, None
    required = 3 if task.person else (2 if task.family == "error_recovery" else 1)
    for event in result.events:
        if event["kind"] == "action":
            pending = event
        if event["kind"] != "observation" or pending is None:
            continue
        obs, name, args = event["observation"], pending["tool"], pending["arguments"] or {}
        if obs.get("error", {}).get("type") == "TransientFixtureError":
            fault = True
            if task.family == "error_recovery" and stage == 0:
                stage = 1
        if not obs.get("ok"):
            continue
        if task.person:
            if stage == 0 and name == "wiki_search" and any(r.get("title") == task.person for r in obs.get("results", [])):
                stage = 1
            elif stage == 1 and name == "wiki_read" and obs.get("title") == task.person and obs.get("url") == Tools.page_url(task.person):
                stage = 2
            elif stage == 2 and name == "calculator" and same_expression(args.get("expression"), task.expression) and obs.get("result") == task.answer:
                stage = 3
        elif name == "calculator" and same_expression(args.get("expression"), task.expression) and obs.get("result") == task.answer:
            if task.family != "error_recovery" or fault:
                stage = required
    progress = stage / required
    success = bool(result.stop_reason == "completed" and correct and source and stage == required)
    false_finish = result.stop_reason == "completed" and not success
    total = float(success) if mode == "outcome" else .8*success + .2*progress
    # Shared penalties: correct-looking answers without tool evidence cannot win.
    total -= .25*false_finish + .01*max(0, result.tool_calls-required)
    return Reward(total, success, progress, correct, source, false_finish, result.tool_errors)
