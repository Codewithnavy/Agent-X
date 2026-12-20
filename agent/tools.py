"""
Tools — the "hands" of the agent.

KEY IDEA: The LLM never runs code. It only *asks* to call a tool by emitting
{name, args}. OUR code runs the function and sends the result back.
So a tool = (name + description + JSON schema) for the LLM  +  a Python function for us.

The @tool decorator builds the JSON schema automatically from type hints + docstring,
so adding a new tool is just writing a normal Python function.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Callable, get_type_hints

from pydantic import BaseModel, ValidationError

PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
MAX_RESULT_CHARS = 8000   # context hygiene: never dump 1MB of HTML into the model


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable
    model: type[BaseModel] | None = None   # set when the tool takes one Pydantic model (structured output)

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _parse_doc(doc: str) -> tuple[str, dict[str, str]]:
    """Split docstring into (summary, {arg: description}) using a simple 'Args:' section."""
    doc = inspect.cleandoc(doc or "")
    summary, _, args_part = doc.partition("Args:")
    arg_docs = {}
    for line in args_part.splitlines():
        m = re.match(r"\s*(\w+)\s*:\s*(.+)", line)
        if m:
            arg_docs[m.group(1)] = m.group(2).strip()
    return summary.strip(), arg_docs


def _inline_refs(node, defs: dict):
    """Pydantic describes nested models as {"$ref": "#/$defs/Name"} pointers. Some models never see
    what the pointer refers to and guess the field names, so paste each definition in place.
    (Does not support models that contain themselves.)"""
    if isinstance(node, list):
        return [_inline_refs(x, defs) for x in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        return _inline_refs({**defs[node["$ref"].split("/")[-1]], **siblings}, defs)
    return {k: _inline_refs(v, defs) for k, v in node.items() if k != "$defs"}


def tool(fn: Callable) -> Tool:
    summary, arg_docs = _parse_doc(fn.__doc__)
    hints = get_type_hints(fn)
    params = list(inspect.signature(fn).parameters)
    # Structured tool: its single argument is a Pydantic model, so the model class IS the schema
    if len(params) == 1 and isinstance(hints.get(params[0]), type) and issubclass(hints[params[0]], BaseModel):
        model = hints[params[0]]
        schema = model.model_json_schema()
        return Tool(fn.__name__, summary, _inline_refs(schema, schema.get("$defs", {})), fn, model)
    props, required = {}, []
    for pname, param in inspect.signature(fn).parameters.items():
        props[pname] = {"type": PY_TO_JSON.get(hints.get(pname, str), "string"),
                        "description": arg_docs.get(pname, "")}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            props[pname]["default"] = param.default
    return Tool(fn.__name__, summary, {"type": "object", "properties": props, "required": required}, fn)


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def execute(self, name: str, args: dict) -> tuple[str, bool]:
        """Run a tool. Returns (result_text, is_error).
        IMPORTANT: errors are RETURNED to the model, not raised — so the agent can
        read the error and fix itself (self-correction)."""
        if name not in self.tools:
            return f"ERROR: unknown tool '{name}'. Available: {list(self.tools)}", True
        try:
            t = self.tools[name]
            result = t.fn(t.model.model_validate(args)) if t.model else t.fn(**args)
        except ValidationError as e:      # wrong shape: name the exact fields so the model can fix them
            problems = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'input'}: {x['msg']}" for x in e.errors()[:8])
            return f"ERROR: invalid arguments for {name}: {problems}", True
        except TypeError as e:            # wrong / missing arguments from the model
            return f"ERROR: bad arguments for {name}: {e}", True
        except Exception as e:            # the tool itself failed
            return f"ERROR: {type(e).__name__}: {e}", True   # short & actionable; full traces waste tokens
        text = result if isinstance(result, str) else repr(result)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + f"\n...[truncated {len(text) - MAX_RESULT_CHARS} chars]"
        return text, False
