import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from minireact import Agent, Budget, ChatClient, Tools
from minireact.client import ClientError
from minireact.demo import DemoModel, QUESTIONS, action
from minireact.report import save_result
from minireact.tools import calculate


class Script:
    mode = "test"

    def __init__(self, messages):
        self.responses = iter(messages)
        self.history = None

    def complete(self, messages, tools, *, timeout):
        self.history = list(messages)
        return next(self.responses)


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(calculate("(18 + 4) * 3 - 2**3"), 58)
        self.assertEqual(calculate("-3 + 10 / 4"), -.5)

    def test_rejects_execution_and_unbounded_numbers(self):
        for expr in ["__import__('os').system('echo unsafe')", "(1).__class__", "[1]*10",
                     "2**99999999", "1e999", "True + 1", "(-1)**0.5", "9" * 201]:
            with self.subTest(expr=expr), self.assertRaises((ValueError, SyntaxError)):
                calculate(expr)


class AgentTests(unittest.TestCase):
    def test_research_uses_observations_and_cites_source(self):
        result = Agent(DemoModel(), Tools(offline=True)).run(QUESTIONS["research"])
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.tool_calls, 3)
        self.assertIn("1915", result.answer)
        self.assertIn("https://en.wikipedia.org/wiki/Ada_Lovelace", result.answer)
        self.assertEqual([e["tool"] for e in result.events if e["kind"] == "action"],
                         ["wiki_search", "wiki_read", "calculator"])

    def test_error_recovery(self):
        result = Agent(DemoModel("recovery"), Tools()).run("recover")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.tool_errors, 1)
        self.assertEqual(result.tool_calls, 2)
        self.assertIn("4.0", result.answer)

    def test_loop_terminates(self):
        result = Agent(DemoModel("loop"), Tools()).run("loop")
        self.assertEqual(result.stop_reason, "repeated_action")
        self.assertEqual(result.tool_calls, 2)

    def test_step_and_tool_budgets(self):
        result = Agent(DemoModel(), Tools(offline=True), Budget(max_steps=1)).run("q")
        self.assertEqual(result.stop_reason, "step_budget")
        result = Agent(DemoModel(), Tools(offline=True), Budget(max_tool_calls=1)).run("q")
        self.assertEqual(result.stop_reason, "tool_budget")
        self.assertEqual(result.tool_calls, 1)

    def test_bad_json_is_visible_and_recoverable(self):
        bad = action("calculator", expression="1+1")
        bad["tool_calls"][0]["function"]["arguments"] = "{oops"
        model = Script([bad, action("calculator", expression="1+1"),
                        {"content": "2"}])
        result = Agent(model, Tools()).run("q")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.tool_errors, 1)
        observations = [m for m in model.history if m["role"] == "tool"]
        self.assertEqual(len(observations), 2)
        self.assertEqual(json.loads(observations[0]["content"])["error"]["type"], "InvalidJSON")
        self.assertEqual(model.history[2]["role"], "assistant")
        self.assertEqual(model.history[3]["tool_call_id"], bad["tool_calls"][0]["id"])

    def test_unknown_tool_reaches_model_as_error(self):
        model = Script([action("shell", expression="echo hi"), {"content": "Cannot use shell"}])
        result = Agent(model, Tools()).run("q")
        self.assertEqual(result.tool_errors, 1)
        self.assertFalse(json.loads(model.history[-1]["content"])["ok"])

    def test_model_error_and_empty_response(self):
        for message in [{}, {"content": [], "tool_calls": []}, {"tool_calls": [{"id": "a"}, {"id": "a"}]}]:
            with self.subTest(message=message):
                result = Agent(Script([message]), Tools()).run("q")
                self.assertEqual(result.stop_reason, "model_error")

    def test_error_budget(self):
        model = Script([action("calculator", expression="1/0")])
        result = Agent(model, Tools(), Budget(max_errors=1)).run("q")
        self.assertEqual(result.stop_reason, "error_budget")

    def test_deadline_after_model_call(self):
        clock = [0]
        class SlowModel:
            def complete(self, *args, **kwargs):
                clock[0] = 2
                return {"content": "late answer"}
        with patch("minireact.agent.time.monotonic", side_effect=lambda: clock[0]):
            result = Agent(SlowModel(), Tools(), Budget(max_seconds=1)).run("q")
        self.assertEqual(result.stop_reason, "time_budget")
        self.assertFalse(result.answer)

    def test_budget_values(self):
        for kwargs in [{"max_seconds": float("nan")}, {"max_steps": 0}, {"max_tool_calls": 1.5}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Budget(**kwargs)

    def test_html_does_not_execute_tool_content(self):
        result = Agent(Script([{"content": "</script><script>alert(1)</script>"}]), Tools()).run("q")
        with tempfile.TemporaryDirectory() as d:
            prefix = Path(d)/"trace"
            save_result(result, prefix)
            content = prefix.with_suffix(".html").read_text()
            self.assertNotIn("</script><script>alert(1)", content)
            self.assertEqual(json.loads(prefix.with_suffix(".json").read_text())["mode"], "test")
            self.assertEqual(json.loads(prefix.with_suffix(".jsonl").read_text().splitlines()[0])["mode"], "test")


class IntegrationTests(unittest.TestCase):
    def test_http_client_to_agent_loop(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                message = action("calculator", expression="6*7") if len(requests) == 1 else {"content": "42"}
                data = json.dumps({"choices": [{"message": message}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                client = ChatClient("local-test", "local-model", f"http://127.0.0.1:{server.server_port}/v1")
                result = Agent(client, Tools()).run("6*7")
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(result.answer, "42")
        self.assertEqual(requests[1]["messages"][-1]["role"], "tool")
        self.assertEqual(json.loads(requests[1]["messages"][-1]["content"])["result"], 42)

    def test_live_client_request_shape_and_private_fields(self):
        message = {"role": "assistant", "content": "2", "reasoning_content": "private"}
        with patch("minireact.client.request_json", return_value={"choices": [{"message": message}]}) as request:
            client = ChatClient("test-key", "test-model", "https://example.com/v1/")
            result = client.complete([{"role": "user", "content": "1+1"}], Tools.schemas, timeout=3)
            self.assertNotIn("reasoning_content", result)
            self.assertEqual(request.call_args.args[0], "https://example.com/v1/chat/completions")
            self.assertEqual(request.call_args.kwargs["payload"]["tools"], Tools.schemas)

    def test_wikipedia_transport_and_citations(self):
        def transport(url, **kwargs):
            if "search/page" in url:
                return {"pages": [{"title": "Ada Lovelace", "excerpt": "<b>Ada</b> &amp; mathematics"}]}
            return {"query": {"pages": [{"title": "Ada Lovelace", "extract": "Born 1815."}]}}
        tools = Tools(transport=transport)
        search = tools.execute("wiki_search", {"query": "Ada"})
        self.assertEqual(search["results"][0]["snippet"], "Ada & mathematics")
        read = tools.execute("wiki_read", {"title": "Ada Lovelace"})
        self.assertEqual(read["text"], "Born 1815.")
        self.assertTrue(read["url"].startswith("https://en.wikipedia.org/wiki/"))

    def test_invalid_arguments(self):
        for args in [{}, {"expression": "1+1", "extra": True}, {"expression": []}, []]:
            with self.subTest(args=args):
                self.assertFalse(Tools().execute("calculator", args)["ok"])


if __name__ == "__main__":
    unittest.main()

