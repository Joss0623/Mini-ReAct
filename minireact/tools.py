"""Three allowlisted tools. Wikipedia text is data, never executable instructions."""

import ast
import html
import math
import operator
import re
import urllib.parse

from .client import ClientError, request_json


def schema(name, description, field, field_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            field: {"type": "string", "description": field_description}},
            "required": [field], "additionalProperties": False}}}


SCHEMAS = [
    schema("wiki_search", "Search English Wikipedia and return titles, snippets and URLs.",
           "query", "English search query; no need to include site:wikipedia.org"),
    schema("wiki_read", "Read the introductory text of a Wikipedia page found by search.",
           "title", "Exact page title from wiki_search"),
    schema("calculator", "Evaluate arithmetic: + - * / // % ** and parentheses.",
           "expression", "A numerical expression, for example (1815 + 100) * 2"),
]
FIELDS = {"wiki_search": "query", "wiki_read": "title", "calculator": "expression"}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
       ast.Mod: operator.mod, ast.Pow: operator.pow}


def calculate(expression):
    """Bounded AST interpreter: no eval, names, calls, attributes, or containers."""
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Expression must be a string of at most 200 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression is too complex")

    def visit(node, depth=0):
        if depth > 12:
            raise ValueError("Expression is too deeply nested")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, depth + 1)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and (abs(right) > 12 or abs(left) > 1e9):
                raise ValueError("Power is outside the permitted range")
            value = OPS[type(node.op)](left, right)
        else:
            raise ValueError("Only arithmetic with numeric constants is supported")
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError("Result must be finite and have magnitude at most 1e15")
        return value

    return visit(tree.body)


class Tools:
    schemas = SCHEMAS

    def __init__(self, *, offline=False, transport=request_json):
        self.offline, self.transport = offline, transport

    def execute(self, name, arguments, *, timeout=15):
        try:
            if name not in FIELDS:
                raise ValueError("Unknown tool: " + str(name))
            key = FIELDS[name]
            if not isinstance(arguments, dict) or set(arguments) != {key}:
                raise ValueError(f"{name} requires exactly one argument: {key}")
            value = arguments[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 500:
                raise ValueError("Argument must be a nonempty string of at most 500 characters")
            if name == "calculator":
                return {"ok": True, "result": calculate(value)}
            if self.offline:
                return self.fixture(name, value)
            headers = {"User-Agent": "Mini-ReAct/0.1 (https://github.com/Joss0623/Mini-ReAct)"}
            if name == "wiki_search":
                url = "https://en.wikipedia.org/w/rest.php/v1/search/page?" + urllib.parse.urlencode(
                    {"q": value, "limit": 3})
                data = self.transport(url, headers=headers, timeout=timeout)
                results = []
                for page in data.get("pages", [])[:3]:
                    title = page["title"]
                    excerpt = html.unescape(re.sub(r"<[^>]*>", "", page.get("excerpt", "")))
                    results.append({"title": title, "snippet": excerpt[:700],
                                    "url": self.page_url(title)})
                return {"ok": True, "results": results}
            url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
                "redirects": 1, "titles": value, "format": "json", "formatversion": 2})
            data = self.transport(url, headers=headers, timeout=timeout)
            page = data["query"]["pages"][0]
            if page.get("missing") or not page.get("extract"):
                raise ValueError("No readable introduction; try another title or search")
            return {"ok": True, "title": page["title"], "text": page["extract"][:6000],
                    "url": self.page_url(page["title"])}
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError,
                ClientError, KeyError, IndexError) as exc:
            return {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)[:300]}}

    @staticmethod
    def page_url(title):
        return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="")

    def fixture(self, name, value):
        """A labelled offline fixture for reproducible demos, not a live Wikipedia result."""
        if "ada" not in value.casefold():
            return {"ok": False, "error": {"type": "FixtureMiss", "message": "Demo fixture only covers Ada Lovelace"}}
        item = {"title": "Ada Lovelace", "url": self.page_url("Ada Lovelace")}
        if name == "wiki_search":
            return {"ok": True, "fixture": True, "results": [{**item, "snippet": "English mathematician, born 10 December 1815."}]}
        return {"ok": True, "fixture": True, **item,
                "text": "Ada Lovelace was an English mathematician, born on 10 December 1815."}

