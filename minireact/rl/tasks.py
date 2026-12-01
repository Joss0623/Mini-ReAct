"""Seeded, split-disjoint tasks executed by the original Mini-ReAct Agent."""
from dataclasses import dataclass, asdict
import json
import random
import re

from minireact.agent import Agent, Budget
from minireact.demo import action
from minireact.tools import Tools, calculate

# Authored compact fixtures, not a network recording or a live Wikipedia result.
# Only these public biographical facts are included; no external instructions.
PAGES = {"Ada Lovelace": 1815, "Alan Turing": 1912,
         "Marie Curie": 1867, "Albert Einstein": 1879}


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    family: str
    question: str
    expression: str
    person: str = ""
    offset: int = 0

    @property
    def answer(self):
        return calculate(self.expression)

    def to_dict(self):
        return asdict(self) | {"answer": self.answer}


def tasks(split):
    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    rng = random.Random({"train": 42, "dev": 43, "test": 44}[split])
    count = 24 if split == "train" else 8
    result = []
    # Disjoint operand ranges and held-out people; no test task informs training.
    low = {"train": 2, "dev": 42, "test": 72}[split]
    for i in range(count):
        a, b, c = low+i, rng.randint(2, 19), rng.randint(2, 6)
        expression = f"({a} + {b}) * {c}" if i % 2 == 0 else f"{a} * {c} - {b}"
        result.append(Task(f"{split}_calc_{i:02}", split, "calculator",
                           f"Use calculator to compute {expression}. Return only the number.", expression))
    people = {"train": ["Ada Lovelace", "Alan Turing"],
              "dev": ["Marie Curie"], "test": ["Albert Einstein"]}[split]
    for i in range(count):
        person, offset = people[i % len(people)], low+i
        question = (f"Find {person}'s birth year using wiki_search then wiki_read. "
                    f"Use calculator to add {offset} to that year. "
                    "Return only the resulting number and the Wikipedia source URL.")
        result.append(Task(f"{split}_wiki_{i:02}", split, "wiki_arithmetic", question,
                           f"{PAGES[person]} + {offset}", person, offset))
    for i in range(count // 2):
        expression = f"({low+i} + {i+3}) * 2"
        result.append(Task(f"{split}_recover_{i:02}", split, "error_recovery",
                           f"Use calculator to compute {expression}. A transient tool error may occur; "
                           "read the error and retry if needed. Return only the number.", expression))
    return result


class SnapshotTools(Tools):
    """Same allowlist and bounded calculator; deterministic wiki/failure fixtures."""
    def __init__(self, task):
        super().__init__(offline=True)
        self.task, self.injected = task, False

    def execute(self, name, arguments, *, timeout=15):
        if (self.task.family == "error_recovery" and name == "calculator" and not self.injected):
            # Check arguments first; invalid calls cannot consume the injected fault.
            result = super().execute(name, arguments, timeout=timeout)
            if result.get("ok"):
                self.injected = True
                return {"ok": False, "fixture": True, "error": {
                    "type": "TransientFixtureError", "message": "Temporary calculator failure; retry the same expression."}}
            return result
        return super().execute(name, arguments, timeout=timeout)

    def fixture(self, name, value):
        if name == "wiki_search":
            found = [p for p in PAGES if p.casefold() in value.casefold()]
            return {"ok": True, "fixture": True, "results": [
                {"title": p, "snippet": "Read this page for the birth year.", "url": self.page_url(p)} for p in found]}
        if value not in PAGES:
            return {"ok": False, "fixture": True, "error": {"type": "FixtureMiss", "message": "No page in this snapshot"}}
        return {"ok": True, "fixture": True, "title": value, "url": self.page_url(value),
                "text": f"{value} was born in {PAGES[value]}. This is an authored offline fixture."}


class Expert:
    """Data producer / environment oracle only. Never used as a trained policy."""
    mode = "scripted_expert"

    def __init__(self, task):
        self.task = task

    def complete(self, messages, tools, *, timeout):
        obs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if self.task.person:
            if not obs:
                return action("wiki_search", query=self.task.person)
            if len(obs) == 1:
                return action("wiki_read", title=obs[-1]["results"][0]["title"])
            if len(obs) == 2:
                year = int(re.search(r"born in (\d+)", obs[-1]["text"]).group(1))
                return action("calculator", expression=f"{year} + {self.task.offset}")
            return {"content": f"{obs[-1]['result']} {obs[1]['url']}"}
        if not obs or not obs[-1].get("ok"):
            return action("calculator", expression=self.task.expression)
        return {"content": str(obs[-1]["result"])}


def run_episode(policy, task):
    if hasattr(policy, "reset"):
        policy.reset()
    return Agent(policy, SnapshotTools(task), Budget(max_steps=7, max_tool_calls=6,
                 max_seconds=180, max_errors=3)).run(task.question)
