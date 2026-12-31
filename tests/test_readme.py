"""The code of the README and of docs/ runs as written, and they show all that the package offers.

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
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pymongo.database import Database

import agent_with_memory
from agent_with_memory import (
    Extractor,
    Memory,
    ModelExtractor,
    NewFact,
    RememberExtractor,
    UserMemoryMiddleware,
)

ROOT = Path(__file__).parents[1]
README, DOCS = ROOT / "README.md", ROOT / "docs"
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


class Replies(ScriptedModel):
    """Books when it is asked to, and says "ok" to all else."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.requests.append(messages)
        asked = messages[-1]
        call = {"name": "book", "args": {"city": "Paris"}, "id": "1"}
        booking = isinstance(asked, HumanMessage) and "Book Paris." in asked.text
        reply = AIMessage("", tool_calls=[call]) if booking else AIMessage("ok")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def code_of(page: Path) -> str:
    return "".join(re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL))


def run_as_written(
    code: str, database: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Replies]:
    """Runs a reader's code on the test database, with scripted models."""
    model = Replies(messages=iter([]))
    models = {
        "anthropic:claude-sonnet-5-6": model,
        "anthropic:claude-haiku-5-5": ScriptedExtraction(messages=iter([])),
    }
    # The code makes its models itself, as a reader's would. Only here they are scripted.
    monkeypatch.setattr("langchain.chat_models.init_chat_model", lambda name, **_: models[name])
    names: dict[str, Any] = {}
    exec(code.replace(URI, MONGODB_URI).replace('"my_app"', repr(database)), names)
    return names, model


def test_the_readme_code_runs_as_written(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = code_of(README)
    assert URI in code and '"my_app"' in code, "the code would use a real database"

    names, model = run_as_written(code, db.name, monkeypatch)

    assert "I live in Paris." in model.requests[1][-1].text, "the fact crossed conversations"
    assert names["asked"].receipt.search == "unused"
    assert names["rome"].text == "I live in Rome."
    assert [message.text for message in names["preview"].messages] == ["I live in Paris."]
    assert not names["memory"].current_facts("alice"), "forget_user leaves nothing"
    names["client"].close()


def test_the_code_of_forgetting_runs_after_the_readmes(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = code_of(README) + code_of(DOCS / "forgetting.md")

    names, _ = run_as_written(code, db.name, monkeypatch)

    assert [message.text for message in names["preview"].messages] == ["I live in Paris."]
    assert names["exported"]["events"], "what stayed after the forget"
    assert not names["memory"].events("bob", "first")
    names["client"].close()


def test_the_code_of_recall_and_search_runs_after_the_readmes(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = code_of(README) + code_of(DOCS / "recall-and-search.md")

    names, _ = run_as_written(code, db.name, monkeypatch)

    assert names["sent"].fact.text == "I live in Paris."
    assert names["corrected"].text == "I live in Rome, near the station."
    rome, paris = names["rome"], names["paris"]
    assert (rome.text, paris.text) == ("I live in Rome.", "I live in Paris.")
    assert [change.replaced_by for change in paris.changes] == [rome.id, None]
    [own] = names["extractor"]("I live in Oslo.", previous_reply=None, current_facts=[])
    assert own == NewFact("I live in Oslo."), "the extractor that a reader would copy"
    assert names["asked"], "past messages were in search"
    left = {"kind": "event", "statement": {"$exists": True}}
    assert not db["memory"].count_documents(left), "the command that removes them"
    names["client"].close()


def test_the_code_of_conversations_runs_after_the_readmes(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = code_of(README) + code_of(DOCS / "conversations.md")

    names, model = run_as_written(code, db.name, monkeypatch)

    assert "Paris is booked." in [sent[-1].text for sent in model.requests], "the tool ran"
    assert names["memory"].events("erin", "fourth")[0].answered_by
    names["client"].close()


def anchors(page: Path) -> set[str]:
    """The addresses of a page's headings, as GitHub makes them."""
    headings = re.findall(
        r"^#+ (.+)$", re.sub(r"```.*?```", "", page.read_text(), flags=re.DOTALL), re.M
    )
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def test_every_link_to_a_file_of_the_repository_finds_it_and_its_heading() -> None:
    at_a_tag = (
        r"https://github\.com/romiluz13/agent_with_memory/blob/v[^/]+/([^)#\s]+)(?:#([^)\s]+))?"
    )
    links = [(ROOT / path, anchor) for path, anchor in re.findall(at_a_tag, README.read_text())]
    links += [(README, a) for a in re.findall(r"\]\(#([^)]+)\)", README.read_text())]
    for page in DOCS.glob("**/*.md"):
        for path, anchor in re.findall(
            r"\]\((?!https:)([^)#\s]*)(?:#([^)\s]+))?\)", page.read_text()
        ):
            links.append(((page.parent / path).resolve() if path else page, anchor))

    assert len(links) > 5
    for target, anchor in links:
        assert target.is_file(), target
        assert not anchor or anchor in anchors(target), f"{target.name}#{anchor}"


def prose() -> str:
    """The README as one line, so that a test of its words does not depend on its wrapping."""
    return " ".join(README.read_text().split())


def test_the_readme_is_short() -> None:
    assert len(README.read_text().split()) <= 1950


def test_the_readme_opens_with_the_promise_the_recording_the_demo_and_then_the_install() -> None:
    title, line, promise = README.read_text().split("\n\n")[:3]

    assert (title, line) == (
        "# agent_with_memory",
        "Agent memory your users can see, fix and delete.",
    )
    assert promise == (
        "For LangChain agents, on MongoDB. "
        "Delete removes the fact, the messages it came from and the LangGraph checkpoints that "
        "held them. You see the replies that this fact or its message could have shaped, and "
        "choose which to keep. MongoDB's log and backups keep older copies for a while. "
        "[Run the check and see.](#check-it-on-your-setup)"
    )
    places = [
        README.read_text().index(part)
        for part in (
            "[See it first](#see-it-first)",
            "docs/demo/demo.gif",
            "## See it first",
            "**No request has been sent",
            "## When not to use",
            "pip install",
        )
    ]
    assert places == sorted(places)
    assert README.read_text().split("\n\n")[4].startswith("<picture>")


def test_the_readme_works_inside_the_wheel_where_a_relative_link_is_dead() -> None:
    links = re.findall(r'\]\(([^)\s]+)\)|(?:src|srcset)="([^"]+)"', README.read_text())

    addresses = ["".join(pair) for pair in links]
    assert addresses
    assert not [a for a in addresses if not a.startswith(("https://", "#"))]


# What a reader must not have to find out. Each is some words of the sentence that says it.
MUST_SAY = (
    "in their next one, and to nobody else",
    "tried on Linux only",
    "It connects at once",
    "It replaces version 1",
    "not from PyPI: the name there is not ours",
    "one `Memory` collection in a database",
    "a call with an earlier checkpoint raises",
    "none that rewrites messages already sent",
    "cut off or refused halfway is stored like a whole one",
    "finishes deletes that were cut off",
    "too slow or too expensive",
    "no proxy and no other address",
    "No request has been sent to Claude or Voyage AI yet. The requests are checked against "
    "Anthropic's published rules, at a stand-in server.",
    "LangGraph's MongoDBStore keeps the latest value of a key. We need the history of a fact, "
    "search by words and meaning together, and deletion with the messages behind it.",
    "write them back with `update_state`",
    "https://romiluz13.github.io/agent_with_memory/",
    "The message itself is stored as it was said",
    "not been run on a real model",
    "a second model call on every turn, reading every message",
    "`PIIMiddleware` does not clean what memory stores",
    "`delete_thread` does not delete a conversation",
    'Build "see" and "delete" yourself',
    "about 49 commands, and 61 with one tool call",
    "3 such queries a minute",
    "on 8.0 the index never became ready",
    "installation/quick-start/",
    "may have its reply already",
    "`answered_by`",
    "**Never with Deep Agents:**",
    # Each limit of forgetting.
    "log and backups",
    "a search index's files",
    "model and embedding providers",
    "`LANGSMITH_TRACING`",
    "browsers",
    "files that other middleware or tools write",
    "only with its default backend",
    "Other messages that say the same, the replies to them",
    "`same_text`",
    "A reply you keep may repeat the fact",
    "another preview must list it",
    "another checkpointer stored",
    "left out only under its old id",
    "a tab still open sends its history",
    "tool calls and results are never recognised",
    "killed or MongoDB is lost in between",
    "killed right after writing a checkpoint",
    "`forget_user` that raised or died must be called again",
    "`ForgottenError`",
    "cannot be called back",
    "nor can what a subagent does",
    "a summary made meanwhile sends the old messages",
    "an unanswered question is stored again",
    "tools that ran have run",
    "retry middleware before `UserMemoryMiddleware`",
    "model calls by middleware after it are not checked",
    "turns errors into answers",
    "nothing is raised and no facts are saved",
    "earlier tool calls are gone",
    "turns that wait for approval end",
    "loses most of the conversation",
    "A message sent during a `forget` waits, then fails",
    "Replies newer than the preview go too",
    "has 50 seconds",
    '"Forget that" in chat deletes nothing',
    # What is new in 2.1, where a reader could be caught out.
    "forgetting is weaker with it",
    "only when every process runs version 2.1",
    "only messages that get their reply from then on",
    "not as a tool for the agent",
    "approximate count",
    "may miss the next turn",
    "lost with the process",
    "not for serverless",
    "`remember that`",
)


@pytest.mark.parametrize("words", MUST_SAY)
def test_the_readme_says(words: str) -> None:
    assert words.lower() in prose().lower()


def test_the_readme_shows_every_public_method_of_memory_and_no_other() -> None:
    public = {name for name in vars(Memory) if not name.startswith("_")}
    # `recalling` is the README's Memory with recall of past messages on.
    shown = re.findall(r"\b(?:memory|recalling)\.(\w+)\(", README.read_text())

    assert set(shown) == public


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
    methods += [ModelExtractor.__init__, ModelExtractor.__call__, RememberExtractor.__call__]
    classes: set[type] = {UserMemoryMiddleware, ModelExtractor, RememberExtractor}
    for method in methods:
        for type_ in get_type_hints(method).values():
            met(type_, classes)
    for _, module, _ in iter_modules(agent_with_memory.__path__):
        inside = vars(import_module(f"agent_with_memory.{module}")).values()
        errors = {c for c in inside if isinstance(c, type) and issubclass(c, Exception)}
        errors = {error for error in errors if not error.__name__.startswith("_")}
        classes |= {error for error in errors if error.__module__.startswith("agent_with_memory.")}

    assert sorted(agent_with_memory.__all__) == sorted(c.__name__ for c in classes)
