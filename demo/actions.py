"""What the page can do. Read this to put Memory behind a page of your own.

For real users, change three things. All users share one lock and one turn at a time. A preview is
kept in this process, so another server does not know it. `state` needs `web.py` to hold the lock.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import Lock, RLock
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langsmith import tracing_context
from pymongo.collection import Collection
from scripted import SCRIPTED, Talker

from agent_with_memory import Event, Fact, Memory, Preview, PreviewChangedError
from agent_with_memory import UserMemoryMiddleware as Remembering
from agent_with_memory.raw_look import documents_holding

USER = "you"  # Yours is the user that your application has authenticated.


class Demo:
    def __init__(
        self,
        memory: Memory,
        delay: float = 0.6,
        talker: Talker = SCRIPTED,
        stopped: Collection[dict[str, object]] | None = None,  # Needed if the talker has `stops`.
        tools: Sequence[BaseTool] = (),  # The agent's own. The demo has none.
    ) -> None:
        self.memory, self.delay = memory, delay
        self.talker, self.stopped, self.tools = talker, stopped, tools
        # Held by each action of the page but a turn, so that no read sees half of another.
        self.lock = RLock()
        self._turn = Lock()  # One turn at a time: two at once know nothing of each other's facts.
        self._working: set[str] = set()  # The messages of the turns and retries that run now.
        self._previews: dict[str, Preview] = {}

    @contextmanager
    def _working_on(self, message_id: str) -> Iterator[None]:
        with self.lock:
            if message_id in self._working:
                raise ValueError("That message is still being worked on.")
            self._working.add(message_id)
        try:
            yield
        finally:
            with self.lock:
                self._working.discard(message_id)

    def turn(self, conversation: str, message_id: str, text: str, fail: str) -> Iterator[str]:
        """Have one turn, and name each step as it ends. Read it to the end, listener or not."""
        if not (text and message_id and conversation):
            raise ValueError("A message needs words.")
        model, extractor = self.talker.models(fail, self.delay)
        remembering = [Remembering(self.memory, extractor)]
        saver = self.memory.saver()
        agent = create_agent(model, self.tools, middleware=remembering, checkpointer=saver)
        # No traces, so that nothing typed here leaves this computer.
        with self._working_on(message_id), self._turn, tracing_context(enabled=False):
            config = self.memory.config(USER, conversation)
            if self.stopped is not None:
                self.stopped.delete_one({"_id": message_id})  # A retry may end otherwise.
            for step in agent.stream({"messages": [HumanMessage(text, id=message_id)]}, config):
                for name, update in step.items():
                    if name == "model" and self.stopped is not None:
                        why = update["messages"][-1].response_metadata.get("stop_reason")
                        if why in self.talker.stops:
                            self.stopped.insert_one({"_id": message_id, "why": why})
                    yield name

    def extract(self, id: str) -> None:
        _, extractor = self.talker.models("", 0)
        with self._working_on(id), tracing_context(enabled=False):
            Remembering(self.memory, extractor).extract(USER, id)

    def state(self) -> dict[str, Any]:
        working = set(self._working)  # No turn begins or ends while the lock is held.
        # The facts first: a turn that runs has stored its message before any fact of it.
        current = self.memory.current_facts(USER)
        histories = {f.id: self.memory.fact_history(USER, f.id) for f in current}
        ids = [*self.memory.conversations(USER), None]  # Corrections are in none.
        events = sorted((e for n in ids for e in self.memory.events(USER, n)), key=lambda e: e.time)
        said = {event.id: event for event in events}
        marks = [] if self.stopped is None else list(self.stopped.find())
        stops = {mark["_id"]: self.talker.stops.get(str(mark["why"])) for mark in marks}

        def fact_shown(fact: Fact) -> dict[str, Any]:
            source = said[fact.source]
            return {
                "id": fact.id,
                "text": fact.text,
                "source": source.id,
                "said": source.text,
                "conversation": source.conversation,  # None for a correction.
                "wrong": source.text == self.talker.wrong and source.conversation is not None,
            }

        def turn_shown(event: Event) -> dict[str, Any]:
            reply = said.get(event.answered_by or "")
            running = event.id in working
            sent = self.memory.recalled(USER, event.id)
            return {
                "id": event.id,
                "conversation": event.conversation,
                "text": event.text,
                "reply": reply.text if reply else None,
                "working": running,
                "failed": not event.answered_by and not running,
                "stopped": stops.get(event.id),  # Why, if the model ended the reply short.
                # The package's mark is also set while the facts are being extracted.
                "not_saved": bool(event.answered_by) and event.extraction_failed and not running,
                "sent": [{"id": one.seen.id, "text": one.fact and one.fact.text} for one in sent],
            }

        return {
            "turns": [turn_shown(e) for e in events if e.role == "user" and e.conversation],
            "facts": [
                fact_shown(fact)
                | {"before": [fact_shown(o) for o in histories[fact.id] if not o.current]}
                for fact in current
            ],
            "notice": self.talker.notice,
            "rule": self.talker.rule,
            "suggestions": self.talker.suggestions,
            "out_of_reach": self.talker.out_of_reach,
        }

    def correct(self, fact: str, text: str) -> None:
        self.memory.correct(USER, fact, " ".join(text.split()))

    def restore(self, fact: str) -> None:
        self.memory.restore(USER, fact)

    def start_over(self) -> None:
        self.memory.forget_user(USER)
        self._previews.clear()  # They hold the words.
        if self.stopped is not None:
            self.stopped.delete_many({})

    def preview(self, fact: str) -> dict[str, Any]:
        """What a forget would delete. It is kept, because `forget` takes what the user saw."""
        preview = self._previews[fact] = self.memory.preview(USER, fact)
        replies = [
            {"text": one.reply.text, "asked": " ".join(event.text for event in one.asked)}
            for one in preview.replies
        ]
        return {
            "facts": _fact_texts(preview),
            "messages": [message.text for message in preview.messages],
            "replies": replies,
            "count": self._count(preview),
        }

    def forget(self, fact: str, keep: bool) -> dict[str, Any]:
        preview = self._previews.pop(fact, None)
        if preview is None:
            return {"expired": True}
        before = self._count(preview)
        try:
            done = self.memory.forget(USER, preview, "all" if keep is True else ())
        except PreviewChangedError:
            return {"changed": self.preview(fact)}
        self._previews.clear()  # Another one may hold the words that were just deleted.
        after, replies = self._count(preview), len(done.replies)
        return {"before": before, "after": after, "kept": len(done.kept), "replies": replies}

    def _count(self, preview: Preview) -> dict[str, int]:
        words = {*_fact_texts(preview), *(message.text for message in preview.messages)}
        return documents_holding(self.memory, USER, words)


def _fact_texts(preview: Preview) -> list[str]:
    facts = [preview.fact] if preview.fact else []
    return [fact.text for fact in [*facts, *preview.replaced, *preview.others]]
