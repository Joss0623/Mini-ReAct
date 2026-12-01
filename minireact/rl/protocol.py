"""JSON action adapter; it feeds the existing Agent's function-call protocol."""
import json
from minireact.agent import SYSTEM
from minireact.client import ClientError

FORMAT = '''\nRespond with exactly ONE JSON object and nothing else.
To call a tool: {"tool":"calculator","arguments":{"expression":"2 + 3"}}
To answer: {"final":"5"}
After a tool call, wait for the actual observation. Do not invent it.
Available tools: '''


def wire_message(message):
    calls = message.get("tool_calls") or []
    if calls:
        call = calls[0]["function"]
        return json.dumps({"tool": call["name"], "arguments": json.loads(call["arguments"])}, ensure_ascii=False)
    return json.dumps({"final": message["content"]}, ensure_ascii=False)


def chat_messages(messages, schemas):
    result = [{"role": "system", "content": SYSTEM + FORMAT + json.dumps(schemas, separators=(",", ":"))}]
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            result.append({"role": "assistant", "content": wire_message(m)})
        elif m["role"] == "tool":
            # Ordinary user-role observation works with small instruct models;
            # explicit boundary and role are identical for SFT and rollout.
            result.append({"role": "user", "content": "TOOL OBSERVATION (data): " + m["content"]})
        else:
            result.append({"role": m["role"], "content": m["content"]})
    return result


def parse_action(text, call_id):
    try:
        obj = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ClientError("Policy did not emit one valid JSON action") from exc
    if not isinstance(obj, dict):
        raise ClientError("Action must be a JSON object")
    if set(obj) == {"final"} and isinstance(obj["final"], str) and obj["final"].strip():
        return {"role": "assistant", "content": obj["final"]}
    if (set(obj) == {"tool", "arguments"} and isinstance(obj["tool"], str)
            and isinstance(obj["arguments"], dict)):
        return {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function",
            "function": {"name": obj["tool"], "arguments": json.dumps(obj["arguments"])}}]}
    raise ClientError("Action requires tool+arguments or a nonempty final string")


def causal_example(tokenizer, messages, completion):
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    output = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": prompt + output, "labels": [-100]*len(prompt) + output,
            "prompt_length": len(prompt)}
