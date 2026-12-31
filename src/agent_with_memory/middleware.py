"""`UserMemoryMiddleware`: how a turn goes.

1. `before_agent` finds what the user said in this call, stores it, and recalls facts for it. If the
   last turn failed, the thread is new or it lacks a turn that ran at the same time, the thread is
   made again from the completed turns.
2. `wrap_model_call` puts those facts in the user's message, for this request only, and takes
   thinking and old messages out of the history. A turn that uses tools calls the model several
   times.
3. `wrap_tool_call` refuses a tool that has waited for approval if the user has said more since.
   Both of these end the turn if something was forgotten, before the call and after it.
4. `after_agent` stores the reply, which completes the turn, and then extracts facts from what the
   user said. With `background_extractors`, a background thread does that, and also tries older
   failed extractions of the user again.

If anything fails before the reply is stored, nothing of the turn is in a later request. The user's
messages stay stored, unless `before_agent` failed before it could store them. All that a turn reads
and stores goes through one `Turn`. What must last from one step to the next is in `TurnState`, but
for what was recalled, which stays in the middleware. What the model is sent is in
`model_request`.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from functools import partial
from typing import Annotated, Any, NotRequired, Protocol, cast
from weakref import WeakKeyDictionary

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite

from agent_with_memory.background import Background
from agent_with_memory.documents import Event, Fact, NewFact
from agent_with_memory.memory import Memory
from agent_with_memory.model_request import (
    BEGUN,
    for_model,
    history_of,
    is_reply,
    questions_in_a_long_summary,
)
from agent_with_memory.saver import NO_TURN
from agent_with_memory.thread_keys import Run
from agent_with_memory.turn import Turn

logger = logging.getLogger(__name__)

# What one message of a turn carries: the facts, and the past messages.
type Recalls = tuple[list[Fact], list[dict[str, Any]]]

# How often a failed extraction is tried again by itself.
RETRIES = 3

NOTHING_NEW = (
    "There is no new message. One that failed may have its reply all the same: look at its "
    "`answered_by` in `memory.events`, and send it again if there is none. But a message that was "
    "forgotten is not stored again under its old id, one whose reply was forgotten is answered "
    "already, and a turn that waited for approval cannot go on after something was forgotten. "
    "Send a new message."
)


class Extractor(Protocol):
    """Finds facts in what the user said.

    `message` is the only source of facts. `previous_reply` is context, so that "yes, that one"
    can be understood. `current_facts` holds every current fact of the user,
    the last stored or restored first.

    Return a `NewFact` for each fact found. Name in `replaces` the ids of the facts it makes untrue,
    and leave out a fact that may still be true.
    """

    def __call__(
        self, message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> Sequence[NewFact]: ...


class TurnState(AgentState[Any]):
    """What this middleware keeps for one turn. No field is returned to the caller."""

    # The ids of the user's messages in this turn, and empty once their reply is stored. Chosen
    # once: other middleware may add a HumanMessage later in the turn. Checkpointed, so that a turn
    # which pauses still knows them, and the next one knows whether this one was completed. None
    # is the same as no value: the thread is new or was emptied.
    asked: NotRequired[Annotated[list[str] | None, PrivateStateAttr]]
    # When the turn began. A turn that was paused goes on in a run that began later.
    began: NotRequired[Annotated[datetime, PrivateStateAttr]]
    # How many replies of the conversation this thread has held. They may be gone from its messages,
    # because other middleware puts a summary in their place. A thread holds only replies that are
    # stored, and a forget starts new threads. So if as many are stored, they are the same ones.
    replies: NotRequired[Annotated[int, PrivateStateAttr]]
    # The ids of what the model has answered in this turn. One that is gone at a later call was
    # taken in by a summary.
    model_made: NotRequired[Annotated[list[str], PrivateStateAttr]]
    # What `for_model` returned at the last model call of the turn.
    prefix_digest: NotRequired[Annotated[tuple[str, str | None] | None, PrivateStateAttr]]
    # Why the turn could not begin.
    error: NotRequired[Annotated[Exception, UntrackedValue, PrivateStateAttr]]


class UserMemoryMiddleware(AgentMiddleware[TurnState, Any, Any]):
    """Gives a LangChain agent memory across conversations.

    Before a turn it stores the user's messages and recalls facts for them, and past messages with
    `recall_messages`. Each model request carries what was recalled. After the reply it stores the
    reply and extracts new facts.

    If a turn fails, send the same message again, or go on with another one. Either way the failed
    attempt is not part of the conversation. If only the extraction failed, call `extract`.

    Put it before any middleware that adds a message, so that the last user message it sees is the
    user's own.

    `max_history_tokens` limits the messages before the current turn that a request carries, as
    LangChain's `count_tokens_approximately` counts them without their thinking. The oldest go
    first, a whole turn at a time, and a summary that is longer than the limit goes too. The system
    prompt, the tools, the recalled facts and the current turn are not counted and never cut, nor
    is a summary that holds what the model did in this turn.

    With `background_extractors`, so many threads extract facts after the reply has been given, so
    a fact may be missing in the next turn. All of one user's work is done by one of them. Call
    `wait` before the process ends. Not for serverless, where nothing runs after the reply.
    """

    state_schema = TurnState

    def __init__(
        self,
        memory: Memory,
        extractor: Extractor,
        *,
        max_history_tokens: int | None = None,
        background_extractors: int = 0,
    ) -> None:
        super().__init__()
        if max_history_tokens is not None and max_history_tokens < 1:
            raise ValueError("max_history_tokens must be at least 1, or None for no limit")
        if background_extractors < 0:
            raise ValueError("background_extractors must be 0 or more")
        self._background = Background(background_extractors) if background_extractors else None
        self._max_history_tokens = max_history_tokens
        self._memory = memory
        self._extractor = extractor
        # What each run has recalled for each message that carries facts: two turns may share a run,
        # in a graph that calls the agent twice at once. Never in the state: stream modes show that
        # to the caller, and checkpoints keep it also after an extraction has deleted the fact. So
        # when a turn goes on after a pause, its new run has nothing here until the model is called.
        self._recalled: WeakKeyDictionary[Run, dict[str, Recalls]] = WeakKeyDictionary()

    def before_agent(self, state: TurnState, runtime: Runtime[Any]) -> dict[str, Any]:
        config = get_config()
        if config["configurable"].get("ls_agent_type") == "subagent":  # Set by Deep Agents.
            why = "A subagent's task is not the user's. Leave UserMemoryMiddleware out of subagents"
            raise ValueError(why + ', and do not use mode="fork", which gives one the agent\'s.')
        turn = self._memory._turn(config)
        # An error is raised later, by the model call or after_agent. A hook that raises cannot
        # change the thread, and what this call brought would go out with the next message. The
        # thread is only a cache, so it is emptied, and the next call builds it again.
        try:
            return self._begin_turn(state, turn)
        except Exception as error:
            return {"messages": Overwrite([]), "asked": None, "error": error}

    def _begin_turn(self, state: TurnState, turn: Turn) -> dict[str, Any]:
        left_open = state.get("asked") or []
        # A caller that sends the whole conversation may still have what the user has deleted, and
        # questions whose replies are gone. Those are answered already, and are not asked again.
        lost, left_out = turn.questions_that_lost_a_reply([str(m.id) for m in state["messages"]])
        messages = [m for m in state["messages"] if m.id not in turn.run.forgotten | left_out]
        came_back = len(messages) < len(state["messages"])
        if left_open:
            added = turn.added(left_open[-1])
            messages = [message for message in messages if message.id not in added]
        # If the call brought nothing new, the whole failed turn is tried again.
        # What is new is told from the history as it was sent: without the forgotten replies, the
        # questions before them would look new.
        kept = {m.id for m in messages}
        said = [m for m in _said_now(state["messages"], left_open) if m.id in kept - lost]
        said = said or [m for m in messages if m.id in left_open]
        try:
            if not said:
                raise ValueError(NOTHING_NEW)
            turn.remember(*said)
        except ValueError as refusal:
            # Read back at once, because in an empty thread a message that has its reply is new,
            # and sending it once more would answer it again.
            return {**_read_back(turn, []), "asked": [], "error": refusal}
        asked = [str(message.id) for message in said]
        begun = [_begun(message) for message in said]
        update: dict[str, Any] = {"asked": asked, "began": turn.run.began, "model_made": []}
        complete = state.get("asked") == [] and state.get("replies") == turn.count_replies()
        if complete and not came_back:
            thread = state["messages"]
            update["messages"] = begun
        else:
            is_new = state.get("asked") is None
            sent = [*messages[: -len(begun)], *begun] if is_new else begun
            update |= _read_back(turn, sent)
            thread = update["messages"].value
        history = history_of(thread, asked, self._max_history_tokens)
        held = {str(message.id) for message in history}
        recalled = turn.recall(asked, held)
        self._recalled.setdefault(turn.run, {})[asked[-1]] = recalled
        return update

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ExtendedModelResponse[Any]:
        request, update, turn = self._prepare(request)
        response = handler(request)
        _note_made(request, response, update)
        turn.refuse_if_forgotten()  # Before another middleware's hook sends a model the history.
        return ExtendedModelResponse(response, Command(update=update))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ExtendedModelResponse[Any]:
        request, update, turn = await asyncio.to_thread(self._prepare, request)
        response = await handler(request)
        _note_made(request, response, update)
        await asyncio.to_thread(turn.refuse_if_forgotten)
        return ExtendedModelResponse(response, Command(update=update))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        turn = self._refuse_tool(request)
        result = handler(request)
        # Again, before a hook such as a summary sends a model the history with this result.
        turn.refuse_if_forgotten()
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        turn = await asyncio.to_thread(self._refuse_tool, request)
        result = await handler(request)
        await asyncio.to_thread(turn.refuse_if_forgotten)
        return result

    def after_agent(self, state: TurnState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        asked = _asked(state)  # Raises if other middleware ended the turn before the model call.
        turn = self._memory._turn(get_config())
        reply = state["messages"][-1]
        completed = is_reply(reply)
        if completed:
            # Raises if something was forgotten meanwhile, and then no facts are extracted either.
            statements = turn.remember_reply(reply, asked, state["began"])
            if statements:
                self._do(turn.run.user, partial(turn.add_message_vectors, statements))
        for message_id in asked:
            if self._background:
                job = partial(self._extract_quietly, turn, message_id)
                self._background.add(turn.run.user, job)
                continue
            try:
                self._extract(turn, message_id)
            except Exception:
                logger.exception("No facts were saved from message %s", message_id)
        if completed and self._background:
            older = partial(self._retry, turn.run.user, state["began"])
            self._background.add(turn.run.user, older)
        return {"asked": [], "replies": state["replies"] + 1} if completed else None

    def extract(self, user: str, message_id: str) -> None:
        """Find the facts in one stored message of the user, and store them.

        Every turn ends with this. Call it to try again when an event says `extraction_failed`. It
        replaces what an earlier attempt stored for the message, and raises if it fails as well.
        """
        self._extract(self._memory._turn_of(user, message_id), message_id)

    def extract_failed(self, user: str) -> list[str]:
        """Try the user's failed extractions again, oldest first, and give the ids still failing.

        It takes a message only if its reply is stored and its turn began after the user's last
        forget. Those that it leaves stay in `memory.failed_extractions`, and `extract` reads one
        all the same. There is no limit to how often this tries.
        """
        failing = [
            message_id
            for turn, message_id in self._memory._retries(user)
            if not self._extract_quietly(turn, message_id)
        ]
        # One that was forgotten meanwhile is gone, and fails no longer.
        still = {event.id for event in self._memory.failed_extractions(user)}
        return [message_id for message_id in failing if message_id in still]

    def _retry(self, user: str, before: datetime) -> None:
        """What the background thread does after a turn: the older failed messages once more.

        Only of turns that began before that one. A newer message may say that it failed only
        because its own extraction still waits, and must not spend a try on that.
        """
        for turn, message_id in self._memory._retries(user, RETRIES, before):
            if turn.count_try(message_id, RETRIES):
                self._extract_quietly(turn, message_id)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until the background threads have done all their work, for shutdown.

        False if `timeout` seconds pass first. Without `background_extractors` there is none.
        """
        return self._background.wait(timeout) if self._background else True

    def _do(self, user: str, job: Callable[[], object]) -> None:
        """Do it on the user's background thread, or here if there is none."""
        if self._background:
            self._background.add(user, job)
        else:
            job()

    def _extract_quietly(self, turn: Turn, message_id: str) -> bool:
        """Extract from a message that still says `extraction_failed`. False if that failed."""
        try:
            if turn.has_failed(message_id):
                self._extract(turn, message_id, only_failed=True)
        except Exception as error:
            # Only the type: the rest may hold the user's words.
            why = type(error).__name__
            logger.warning("No facts were saved from message %s (%s)", message_id, why)
            return False
        return True

    def _extract(self, turn: Turn, message_id: str, *, only_failed: bool = False) -> None:
        text, previous_reply, facts = turn.start_extraction(message_id)
        turn.refuse_if_forgotten()
        found = self._extractor(text, previous_reply=previous_reply, current_facts=facts)
        # Raises if something was forgotten meanwhile, because what was found may repeat it.
        turn.set_facts(message_id, found, only_failed=only_failed)

    # MongoDB and the extractor block, so every async hook uses a thread, those above too.

    async def abefore_agent(self, state: TurnState, runtime: Runtime[Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self.before_agent, state, runtime)

    async def aafter_agent(self, state: TurnState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.after_agent, state, runtime)

    def _refuse_tool(self, request: ToolCallRequest) -> Turn:
        """Every tool passes here, but only the first ones after a pause have waited."""
        state = cast(TurnState, request.state)
        turn = self._memory._turn(get_config())
        if _asked(state)[-1] not in self._recalled.get(turn.run, {}):
            turn.refuse_if_older(state["began"])
        turn.refuse_if_forgotten()  # Last, so that nothing comes between it and the call.
        return turn

    def _prepare(
        self, request: ModelRequest[Any]
    ) -> tuple[ModelRequest[Any], dict[str, Any], Turn]:
        """The request as the model gets it, what to keep for the next one, and the turn."""
        state = cast(TurnState, request.state)
        asked = _asked(state)
        carrier = asked[-1]  # The one that the reply follows.
        turn = self._memory._turn(get_config())
        if added := _added_after(carrier, request.messages):
            # If this call fails, nothing in the thread tells them from what the user says next.
            turn.note_added(carrier, added)
        cache = self._recalled.setdefault(turn.run, {})
        recalled = cache.get(carrier)
        if recalled is None:
            # The turn was paused and has resumed. What it recalled was never checkpointed.
            recalled = cache[carrier] = turn.recalled(carrier), turn.past_messages(carrier)

        messages = request.messages
        if gone := questions_in_a_long_summary(messages, asked, self._max_history_tokens):
            turn.refuse_if_forgotten()  # Else a question that is gone raises something else.
            # The summary goes too, unless it alone still holds what the model did in this turn.
            here = {message.id for message in messages}
            made = state.get("model_made", [])
            summary = messages[:1] if any(id not in here for id in made) else []
            # As text, because nothing else of them is stored.
            messages = [*map(_message, turn.questions(gone)), *summary, *messages[1:]]

        messages, digest = for_model(
            messages,
            asked,
            *recalled,
            state.get("prefix_digest"),
            self._max_history_tokens,
        )
        turn.refuse_if_forgotten()  # Last, so that nothing comes between it and the call.
        return request.override(messages=messages), {"prefix_digest": digest}, turn


def _note_made(
    request: ModelRequest[Any], response: ModelResponse[Any], update: dict[str, Any]
) -> None:
    before = cast(TurnState, request.state).get("model_made", [])
    update["model_made"] = [*before, *(m.id for m in response.result if m.id)]


def _read_back(turn: Turn, sent: Sequence[AnyMessage]) -> dict[str, Any]:
    """The thread made again from the completed turns in the events, and then what was sent.

    For a thread that is new, deleted or emptied, that lacks a turn which ran at the same time, or
    whose last turn is open or was refused.
    """
    past, replies = turn.completed_turns(frozenset(str(message.id) for message in sent))
    return {"messages": Overwrite([*map(_message, past), *sent]), "replies": replies}


def _asked(state: TurnState) -> list[str]:
    """The ids of the user's messages in this turn. Raises what kept the turn from beginning."""
    if error := state.get("error"):
        raise error
    if asked := state.get("asked"):
        return asked
    # The graph was resumed after such an error, which is never checkpointed.
    raise ValueError(NO_TURN)


def _said_now(messages: Sequence[AnyMessage], begun: Sequence[str]) -> list[AnyMessage]:
    """The user's messages that came with this call. `begun` are those of a turn that failed.

    A new message is at the end of the thread. One that is sent again takes its old place there,
    without the mark.
    """
    old = [i for i, m in enumerate(messages) if not isinstance(m, HumanMessage) or m.id in begun]
    end = old[-1] + 1 if old else 0
    return [
        message
        for i, message in enumerate(messages)
        if (BEGUN not in message.additional_kwargs if message.id in begun else i >= end)
    ]


def _added_after(message_id: str, messages: Sequence[AnyMessage]) -> list[str]:
    """The ids of the messages that other middleware added as if the user had said them."""
    ids = [str(message.id) for message in messages]
    later = messages[ids.index(message_id) + 1 :] if message_id in ids else []
    return [str(message.id) for message in later if isinstance(message, HumanMessage)]


def _begun(message: AnyMessage) -> AnyMessage:
    marked = {**message.additional_kwargs, BEGUN: True}
    return message.model_copy(update={"additional_kwargs": marked})


def _message(event: Event) -> AnyMessage:
    """An event as a message. Providers refuse one without text, such as a picture alone."""
    text = event.text if event.text.strip() else "[no text]"
    return (HumanMessage if event.role == "user" else AIMessage)(text, id=event.id)
