"""Collect decision-level supervision through Agent.run, with real tool results."""
import json
from pathlib import Path
from .tasks import Expert, run_episode, tasks
from .protocol import chat_messages, wire_message
from .reward import score


class Recorder:
    mode = "scripted_expert"

    def __init__(self, task):
        self.expert, self.rows = Expert(task), []

    def complete(self, messages, tools, *, timeout):
        response = self.expert.complete(messages, tools, timeout=timeout)
        self.rows.append({"messages": chat_messages(messages, tools), "completion": wire_message(response)})
        return response


def expert_data():
    rows = []
    for task in tasks("train"):
        recorder = Recorder(task)
        result = run_episode(recorder, task)
        if not score(task, result).success:
            raise RuntimeError(f"Expert failed task {task.id}")
        rows.extend(row | {"task_id": task.id, "split": task.split} for row in recorder.rows)
    return rows


def write_data(destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        (out/f"{split}_tasks.jsonl").write_text("".join(json.dumps(t.to_dict())+"\n" for t in tasks(split)))
    rows = expert_data()
    (out/"sft.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return len(rows)
