"""The README's code runs as written, and it shows all that the package offers.

Only the model and the database are the tests' own.
"""

import json
import re
from importlib import import_module
from pathlib import Path
from pkgutil import iter_modules
from typing import Any, get_args, get_type_hints

import pytest
from conftest import MONGODB_URI, Document, ScriptedModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pymongo.database import Database

import agent_with_memory
from agent_with_memory import (
    Extractor,
    Memory,
    ModelExtractor,
    NewFact,
    UserMemoryMiddleware,
)

README = Path(__file__).parents[1] / "README.md"
URI = "mongodb://127.0.0.1:27017/?directConnection=true"


class ScriptedExtraction(ScriptedModel):
    """Stands for the model of the extractor. It knows that a user lives in one place."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        data = json.loads(messages[-1].text)
        said = data["message"]
        homes = [f["number"] for f in data["facts"] if f["text"].startswith("I live in ")]
        found = [{"text": said, "replaces": homes}] if said.startswith("I live in ") else []
        call = {"name": "FoundFacts", "args": {"facts": found}, "id": "1"}
        answer = ChatGeneration(message=AIMessage("", tool_calls=[call]))
        return ChatResult(generations=[answer])


def test_the_readme_code_runs_as_written(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "".join(re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL))
    assert URI in code and '"my_app"' in code, "the code would use a real database"
    book = AIMessage("", tool_calls=[{"name": "book", "args": {"city": "Paris"}, "id": "1"}])
    model = ScriptedModel(messages=iter(["ok"] * 4 + [book, "ok"]))
    models = {
        "anthropic:claude-sonnet-5-6": model,
        "anthropic:claude-haiku-5-5": ScriptedExtraction(messages=iter([])),
    }
    # The code makes its models itself, as a reader's would. Only here they are scripted.
    monkeypatch.setattr("langchain.chat_models.init_chat_model", lambda name, **_: models[name])
    names: dict[str, Any] = {}

    exec(code.replace(URI, MONGODB_URI).replace('"my_app"', repr(db.name)), names)

    names["client"].close()
    [own] = names["extractor"]("I live in Oslo.", previous_reply=None, current_facts=[])
    assert own == NewFact("I live in Oslo."), "the extractor that a reader would copy"
    assert "I live in Paris." in model.requests[1][-1].text
    assert names["asked"].receipt.search == "unused"
    assert [memory.newest for memory in names["asked"].receipt.facts] == [1]
    assert names["sent"].fact.text == "I live in Paris."
    assert names["corrected"].text == "I live in Rome, near the station."
    assert names["exported"]["events"] and names["exported"]["facts"]
    rome, paris = names["rome"], names["paris"]
    assert (rome.text, paris.text) == ("I live in Rome.", "I live in Paris.")
    assert [change.replaced_by for change in paris.changes] == [rome.id, None]
    assert model.requests[-1][-1].text == "Paris is booked."


def test_the_readme_shows_every_public_method_of_memory_and_no_other() -> None:
    public = {name for name in vars(Memory) if not name.startswith("_")}

    assert set(re.findall(r"\bmemory\.(\w+)\(", README.read_text())) == public


def met(thing: Any, found: set[type]) -> set[type]:
    """Adds the package's classes in this type, and those that they hold."""
    for part in get_args(thing):
        met(part, found)
    if getattr(thing, "__module__", "").startswith("agent_with_memory.") and thing not in found:
        found.add(thing)
        for held in get_type_hints(thing).values():
            met(held, found)
    return found


def test_the_package_exports_what_a_developer_meets_and_nothing_else() -> None:
    methods = [method for name, method in vars(Memory).items() if not name.startswith("_")]
    methods += [UserMemoryMiddleware.__init__, UserMemoryMiddleware.extract, Extractor.__call__]
    methods += [ModelExtractor.__init__, ModelExtractor.__call__]
    classes: set[type] = {UserMemoryMiddleware, ModelExtractor}
    for method in methods:
        for type_ in get_type_hints(method).values():
            met(type_, classes)
    for _, module, _ in iter_modules(agent_with_memory.__path__):
        inside = vars(import_module(f"agent_with_memory.{module}")).values()
        errors = {c for c in inside if isinstance(c, type) and issubclass(c, Exception)}
        errors = {error for error in errors if not error.__name__.startswith("_")}
        classes |= {error for error in errors if error.__module__.startswith("agent_with_memory.")}

    assert sorted(agent_with_memory.__all__) == sorted(c.__name__ for c in classes)
