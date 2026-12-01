"""Scripted policies exercise the real control loop without credentials."""

import json


def action(name, **arguments):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "demo_" + name + "_" + str(len(json.dumps(arguments))), "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}


class DemoModel:
    mode = "scripted_demo"

    def __init__(self, case="research"):
        self.case = case

    def complete(self, messages, tools, *, timeout):
        observations = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        n = len(observations)
        if self.case == "research":
            if n == 0:
                return action("wiki_search", query="Ada Lovelace birth year")
            if n == 1:
                title = observations[-1]["results"][0]["title"]
                return action("wiki_read", title=title)
            if n == 2:
                return action("calculator", expression="1815 + 100")
            return {"role": "assistant", "content": f"Ada Lovelace 出生于 1815 年，100 年后是 {observations[-1]['result']} 年。\n来源：https://en.wikipedia.org/wiki/Ada_Lovelace"}
        if self.case == "recovery":
            if n == 0:
                return action("calculator", expression="12 / 0")
            if n == 1:
                assert observations[-1]["ok"] is False
                return action("calculator", expression="12 / 3")
            return {"role": "assistant", "content": f"第一次调用得到除零错误；改为 12 / 3 后，结果是 {observations[-1]['result']}。"}
        if self.case == "loop":
            return action("calculator", expression="1 + 1")
        raise ValueError("Unknown demo case")


QUESTIONS = {
    "research": "查找 Ada Lovelace 的出生年份，并用计算器算出 100 年后是哪一年，给出来源。",
    "recovery": "演示一次计算器错误，以及收到错误观察后的参数修正。",
    "loop": "演示重复工具调用如何被预算控制器终止。",
}

