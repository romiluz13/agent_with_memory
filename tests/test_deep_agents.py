"""Beside Deep Agents, which has a memory of its own, in the place that it gives a middleware."""

from pathlib import Path
from typing import Any

import pytest
from conftest import MONGODB_URI, Document, ScriptedModel, scripted_extractor
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.monitoring import CommandListener
from raw_scan import places_holding

from agent_with_memory import Memory, UserMemoryMiddleware

TASK = AIMessage(
    "",
    tool_calls=[
        {
            "name": "task",
            "args": {"description": "I live in Oslo.", "subagent_type": "a"},
            "id": "1",
        }
    ],
)


class Watched(UserMemoryMiddleware):
    """Keeps what each model call was given, before this middleware changed it."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.given: list[str] = []

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self.given.append(str(request.messages))
        return super().wrap_model_call(request, handler)


def deep_agent(
    memory: Memory,
    root: Path,
    *replies: AIMessage | str,
    ours: UserMemoryMiddleware | None = None,
    **options: Any,
) -> tuple[Any, ScriptedModel]:
    (root / "AGENTS.md").write_text("Answer in one line.")
    model = ScriptedModel(messages=iter(replies))
    options.setdefault("subagents", [{"name": "a", "description": "Helps.", "system_prompt": "x"}])
    agent = create_deep_agent(
        model,
        backend=FilesystemBackend(root_dir=root, virtual_mode=True),
        memory=["/AGENTS.md"],
        middleware=[ours or UserMemoryMiddleware(memory, scripted_extractor)],
        checkpointer=memory.saver(),
        **options,
    )
    return agent, model


def test_both_memories_work_and_a_subagent_is_not_taken_for_the_user(
    memory: Memory, db: Database[Document], tmp_path: Path
) -> None:
    agent, model = deep_agent(memory, tmp_path, "Noted.", TASK, "The helper says hi.", "Done.")

    agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
    agent.invoke({"messages": [HumanMessage("Ask the helper.")]}, memory.config("alice", "second"))

    _, asked, helper, last = model.requests
    for request in (asked, last):
        assert "Answer in one line." in request[0].text, "Deep Agents' memory"
        assert "Lives in Paris" in request[-3 if request is last else -1].text, "ours"
    assert "Lives in Paris" in str(asked), "the scan finds it"
    assert "Lives in Paris" not in str(helper)
    assert [fact.text for fact in memory.current_facts("alice")] == ["Lives in Paris"]
    said = [e.text for e in memory.events("alice", "second")]
    assert said == ["Ask the helper.", "Done."]
    stored = str([*db["memory"].find()])
    assert "Ask the helper." in stored and "I live in Oslo." not in stored


def test_it_stands_after_deep_agents_summary_and_still_gives_the_facts(
    memory: Memory, tmp_path: Path
) -> None:
    long = "word " * 30_000  # Five of these are more than Deep Agents keeps unsummarized.
    replies = ["Noted."] * 5 + ["IN SHORT", "Done."]
    ours = Watched(memory, scripted_extractor)
    agent, model = deep_agent(memory, tmp_path, *replies, ours=ours)
    config = memory.config("alice", "first")
    for said in ("I live in Paris.", long, long, long, long):
        agent.invoke({"messages": [HumanMessage(said)]}, config)

    agent.invoke({"messages": [HumanMessage(long + "Where do I eat?")]}, config)

    request = model.requests[-1]
    assert "IN SHORT" in ours.given[-1], "it was summarized before it reached ours"
    assert "Lives in Paris" in request[-1].text and "Where do I eat?" in request[-1].text
    assert [e.text for e in memory.events("alice", "first")][-1] == "Done."


def test_with_the_default_backend_the_copies_of_a_summary_go_with_a_forget(
    memory: Memory, db: Database[Document]
) -> None:
    long = "word " * 30_000
    model = ScriptedModel(messages=iter(["Noted."] * 5 + ["IN SHORT", "Done."]))
    agent = create_deep_agent(
        model,
        middleware=[UserMemoryMiddleware(memory, scripted_extractor)],
        checkpointer=memory.saver(),
    )
    config = memory.config("alice", "first")
    for said in ("I live in Paris.", long, long, long, long, long):
        agent.invoke({"messages": [HumanMessage(said)]}, config)
    files = agent.get_state(config).values["files"]
    [history] = [str(file) for path, file in files.items() if "conversation_history" in path]
    assert "I live in Paris." in history, "Deep Agents copied the message that it took out"
    [fact] = memory.current_facts("alice")
    everywhere = {
        "memory.text",
        "memory.statement",
        "checkpoints.checkpoint",
        "checkpoint_writes.value",
    }
    assert places_holding("Paris", db) >= everywhere, "the scan is blind"

    memory.forget("alice", memory.preview("alice", fact.id), keep=())

    assert places_holding("Paris", db) == set()


def test_a_fork_is_refused_because_its_task_is_not_the_users(
    memory: Memory, db: Database[Document], tmp_path: Path
) -> None:
    fork = {"name": "a", "description": "Helps.", "mode": "fork"}
    agent, _ = deep_agent(memory, tmp_path, TASK, "I live in Rome.", "Done.", subagents=[fork])

    with pytest.raises(ValueError, match="A subagent's task is not the user's"):
        agent.invoke(
            {"messages": [HumanMessage("Ask the helper.")]}, memory.config("alice", "first")
        )

    stored = str([*db["memory"].find()])
    assert "Ask the helper." in stored, "the user's own message is kept"
    assert "I live in Oslo." not in stored and "I live in Rome." not in stored


class OwnReads(CommandListener):
    """Counts what only a beginning of a run asks for: Memory's own documents, and the newest."""

    own = 0

    def started(self, event: Any) -> None:
        command = event.command
        newest = command.get("find") == "checkpoints" and "checkpoint_id" not in command["filter"]
        self.own += newest or command.get(event.command_name) == "memory"

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_the_ancestors_that_deep_agents_reads_begin_no_run(
    db: Database[Document], tmp_path: Path, api: str
) -> None:
    """Deep Agents keeps messages as changes, so LangGraph reads checkpoint by checkpoint."""
    reads = OwnReads()
    client = MongoClient[Document](MONGODB_URI, event_listeners=[reads])
    memory = Memory(client[db.name]["memory"])
    agent, _ = deep_agent(memory, tmp_path, *["ok"] * 9)
    config = memory.config("alice", "first")
    per_turn = []
    for turn in range(6):
        before = reads.own
        given: Any = {"messages": [HumanMessage(f"Message {turn}")]}
        agent.invoke(given, config) if api == "invoke" else await agent.ainvoke(given, config)
        per_turn.append(reads.own - before)

    assert per_turn[1] > 0, "the listener is blind"
    assert per_turn[1:] == per_turn[1:2] * 5
    said = [message.text for message in agent.get_state(config).values["messages"]]
    assert said == [text for turn in range(6) for text in (f"Message {turn}", "ok")]
