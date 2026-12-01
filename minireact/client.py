"""Small OpenAI-compatible Chat Completions client, using the standard library."""

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class ClientError(RuntimeError):
    pass


def request_json(url, *, payload=None, headers=None, timeout=20):
    """Bound response size and never expose request headers in exceptions."""
    req = urllib.request.Request(
        url, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Accept": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ClientError("Response exceeded the 2 MB limit")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ClientError("Expected a JSON object")
        return data
    except urllib.error.HTTPError as exc:
        # Server response bodies can echo request data; keep the error minimal.
        raise ClientError(f"HTTP {exc.code}: request failed") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ClientError(f"Network request failed ({type(exc).__name__})") from None
    except (ValueError, UnicodeError):
        raise ClientError("Response was not valid JSON") from None


class ChatClient:
    def __init__(self, api_key, model, base_url="https://api.openai.com/v1"):
        if not model or not api_key:
            raise ClientError("Set OPENAI_API_KEY and OPENAI_MODEL for a live run")
        base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(base_url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
            raise ClientError("Use HTTPS, or HTTP for a local model server")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ClientError("Base URL must not contain credentials, query, or fragment")
        self.url = base_url + "/chat/completions"
        self.api_key, self.model = api_key, model
        self.mode = "live"

    @classmethod
    def from_env(cls):
        return cls(os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_MODEL"),
                   os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))

    def complete(self, messages, tools, *, timeout):
        payload = {"model": self.model, "messages": messages, "tools": tools,
                   "tool_choice": "auto"}
        data = request_json(self.url, payload=payload, timeout=timeout,
                            headers={"Content-Type": "application/json",
                                     "Authorization": "Bearer " + self.api_key})
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ClientError("Model response has no assistant message") from None
        if not isinstance(message, dict):
            raise ClientError("Model response message must be an object")
        # Drop provider-specific metadata and private reasoning fields.
        return {k: message[k] for k in ("role", "content", "tool_calls") if k in message}

