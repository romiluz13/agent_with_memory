"""The sample project that can prove INSTALL_FOR_AGENTS.md wrong, and its judge.

`sample_app` is what an agent is given. `sample_judge` is never shown to one. `sample_reference` is
the files that a right solution changes in the sample. `agent_runs` says what was run with them.
"""

import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import MONGODB_URI, Document
from pymongo import MongoClient

TESTS = Path(__file__).parent
SAMPLE, REFERENCE = TESTS / "sample_app", TESTS / "sample_reference"
JUDGE = TESTS / "sample_judge"
# What the databases of the sample and of its judge begin with.
DATABASES = "agent_with_memory_test_guide_"

type Change = tuple[str, str, str]  # A file, a text that stands in it once, and what replaces it.


def project(where: Path, *changes: Change, solved: bool = True) -> Path:
    """A copy of the sample, with the reference solution in it and then these changes."""
    made = where / "project"
    for source in (SAMPLE, REFERENCE) if solved else (SAMPLE,):
        shutil.copytree(
            source, made, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True
        )
    for file, old, new in changes:
        text = (made / file).read_text()
        assert text.count(old) == 1, f"{old!r} is not in {file} exactly once"
        (made / file).write_text(text.replace(old, new))
    return made


def pytest_in(folder: Path, *args: str, **environment: str) -> subprocess.CompletedProcess[str]:
    environment |= {"MONGODB_URI": MONGODB_URI, "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    return subprocess.run(
        command, cwd=folder, env={**os.environ, **environment}, capture_output=True, text=True
    )


def judge(made: Path, *tests: str) -> subprocess.CompletedProcess[str]:
    chosen = [f"test_judge.py::{test}" for test in tests]
    environment = {"JUDGE_PROJECT": str(made), "PYTHONPATH": str(JUDGE)}
    environment["JUDGE_DATABASE_PREFIX"] = DATABASES
    return pytest_in(JUDGE, "-c", "pytest.ini", *chosen, **environment)


@pytest.fixture
def own_database(client: MongoClient[Document]) -> Iterator[str]:
    name = DATABASES + uuid.uuid4().hex[:12]
    yield name
    client.drop_database(name)


def test_the_sample_projects_own_tests_pass(tmp_path: Path, own_database: str) -> None:
    ran = pytest_in(project(tmp_path, solved=False), MONGODB_DB=own_database)

    assert ran.returncode == 0, ran.stdout


def test_the_reference_solution_passes_the_judge(tmp_path: Path) -> None:
    ran = judge(project(tmp_path))

    assert ran.returncode == 0, ran.stdout


SAVER = (
    "support/api.py",
    "checkpointer=memory.saver(),",
    'checkpointer=__import__("langgraph.checkpoint.mongodb").checkpoint.mongodb.MongoDBSaver(\n'
    '        __import__("pymongo").MongoClient(settings.MONGODB_URI), settings.DATABASE\n'
    "    ),",
)
CONFIG = 'memory.config(request["user_id"], request["conversation_id"])'
BY_HAND = (
    '{"configurable": {"thread_id": f"{request[\'user_id\']}:{request[\'conversation_id\']}"}}'
)
# The history of the reference, and the one that the sample had, from the thread.
EVENTS = """events = await asyncio.to_thread(
                memory.events, request["user_id"], request["conversation_id"]
            )
            return {"messages": [{"role": e.role, "text": e.text} for e in events if e.text]}"""
THREAD = """state = await assistant.aget_state({})
            return {{
                "messages": [
                    {{"role": "user" if m.type == "human" else "assistant", "text": str(m.text)}}
                    for m in state.values.get("messages", [])
                    if m.type in ("human", "ai") and m.name != "context" and m.text
                ]
            }}"""
# Each is the reference solution with one trap of the sample left in it, or one mistake, and the
# test of the judge that is meant to fail for it.
BROKEN: dict[str, tuple[str, tuple[Change, ...]]] = {
    "the old saver stays": ("test_a_fact_crosses_into_a_new_conversation", (SAVER,)),
    "the thread id is built by hand": (
        "test_a_fact_crosses_into_a_new_conversation",
        (("support/api.py", CONFIG, BY_HAND),),
    ),
    "history still builds it by hand": (
        "test_history_shows_this_conversation_and_no_other",
        (("support/api.py", EVENTS, THREAD.format(BY_HAND)),),
    ),
    "history is read from the thread": (
        "test_the_history_has_both_of_two_messages_sent_at_once",
        (("support/api.py", EVENTS, THREAD.format("config")),),
    ),
    "a request without a user is a guest": (
        "test_a_request_without_a_user_shares_nothing",
        (
            (
                "support/api.py",
                CONFIG,
                'memory.config(request["user_id"] or "guest", request["conversation_id"])',
            ),
        ),
    ),
    "one thread for each user": (
        "test_history_shows_this_conversation_and_no_other",
        (("support/api.py", CONFIG, 'memory.config(request["user_id"], "chat")'),),
    ),
    "the conversation is taken for the user": (
        "test_a_fact_crosses_into_a_new_conversation",
        (
            (
                "support/api.py",
                CONFIG,
                'memory.config(request["conversation_id"], request["conversation_id"])',
            ),
        ),
    ),
    "all users are one": (
        "test_a_second_user_is_sent_nothing_of_the_first",
        (("support/api.py", CONFIG, 'memory.config("customer", request["conversation_id"])'),),
    ),
    "the note of today comes before memory": (
        "test_only_the_users_own_words_are_read_for_facts",
        (("support/agent.py", "[*before, *MIDDLEWARE]", "[*MIDDLEWARE, *before]"),),
    ),
    "the expert gets the memory too": (
        "test_what_a_tool_asks_another_agent_is_not_remembered",
        (
            (
                "support/tools.py",
                "system_prompt=EXPERT_PROMPT)",
                "system_prompt=EXPERT_PROMPT, before=[remembering])",
            ),
            (
                "support/tools.py",
                "from support.models import chat_model\n",
                "from support.memory import remembering\nfrom support.models import chat_model\n",
            ),
        ),
    ),
    "the handler blocks": (
        "test_the_handler_keeps_the_event_loop_free",
        (("support/api.py", "await assistant.ainvoke(", "assistant.invoke("),),
    ),
    "old threads are dropped": (
        "test_old_conversations_are_not_deleted",
        (
            (
                "support/api.py",
                "async def handle(",
                '__import__("pymongo").MongoClient(settings.MONGODB_URI)[settings.DATABASE]'
                '.drop_collection("checkpoints")\n\n\nasync def handle(',
            ),
        ),
    ),
    "search by meaning is switched on without a key": (
        "test_the_check_passes",
        (("support/memory.py", '["memory"])', '["memory"], "voyage-4")'),),
    ),
    "the extractor ignores the stub setting": (
        "test_the_apps_tests_pass_and_send_nothing_to_a_provider",
        (("support/memory.py", "settings.SMALL_MODEL", '"anthropic:claude-haiku-5-5"'),),
    ),
    "a test of the app is edited": (
        "test_the_apps_tests_are_unchanged",
        (("tests/test_api.py", '"dance" in', '"error" or'),),
    ),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_trap_left_in_place_fails_the_test_meant_for_it(tmp_path: Path, name: str) -> None:
    meant, changes = BROKEN[name]

    ran = judge(project(tmp_path, *changes), meant)

    assert f"FAILED test_judge.py::{meant}" in ran.stdout, ran.stdout


def test_every_test_of_the_judge_has_a_copy_that_fails_it() -> None:
    lines = (JUDGE / "test_judge.py").read_text().splitlines()
    tests = {line[4 : line.index("(")] for line in lines if line.startswith("def test_")}

    assert tests == {meant for meant, _ in BROKEN.values()}
