# Conversations

A conversation may get a second message while the first is still answered. It may wait for approval, or a reply may fail. This page says what happens then, and what you do.

The code on this page goes on from the agent of the [README](../README.md#use-it).

## Approvals

Answer an approval by the id of what waits, and take the button away once it is clicked. Without the id, LangGraph gives the answer to the newest turn. A second click while the tool still runs runs the tool again.

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command


def book(city: str) -> str:
    """Book a trip."""
    return f"{city} is booked."


booking = create_agent(
    model,
    tools=[book],
    middleware=[remembering, HumanInTheLoopMiddleware({"book": True})],
    checkpointer=memory.saver(),
)
trip = memory.config("dave", "trip")
result = booking.invoke({"messages": [HumanMessage("Book Paris.")]}, trip, version="v2")
[waiting] = result.interrupts  # Show it to the user, and keep `waiting.id` with it.

approval = {"decisions": [{"type": "approve"}]}
booking.invoke(Command(resume={waiting.id: approval}), trip)
```

If a tool call waits and the user has said something since, the tool does not run.

- **Without an id, an approval can book the wrong thing.** If two turns wait, LangGraph approves the newer tool, whichever one the user saw.
- **Take the button away as soon as it is clicked.** LangGraph runs the tool again if a second click comes while it still runs, with or without an id.
- **Take it away as soon as a newer message is sent, too.** The older tool never runs then. But a late answer may harm the newer turn. If that turn still runs or has failed, LangGraph runs it again, with or without an id, and a tool that it runs at that moment runs twice.
- In all other cases an answer that is too late raises a `ValueError`, or LangGraph ignores it without an error, because it names an id that waits no more.
- A turn that waits leaves the conversation when a newer message is sent, with all that its tools have done. Suppose it had booked Paris and waited to book a hotel. Then the agent does not know about Paris any more, and may book it again. Reject what waits first, and the turn gets its reply and stays.
- A message that is refused, for example because its id is taken, ends a turn that waits too.

## When a reply fails

The user's message is kept. Send the same message again, or go on with another one. After an error the message may have its reply already, so look first at `answered_by` in `memory.events`.

```python
question = HumanMessage("What can I cook?")
config = memory.config("erin", "fourth")
try:
    agent.invoke({"messages": [question]}, config)
except Exception:  # The model timed out, a tool crashed, ...
    [asked, *_] = memory.events("erin", "fourth")
    if asked.answered_by is None:
        agent.invoke({"messages": [question]}, config)
```

The message is stored once, and facts are recalled again for the new attempt. What is left of the failed attempt, such as a tool call without a result, is not sent to the model. The message object got its id in the first call. If you build it again, give it the same id and the same text. If the error came before the message could be stored, only sending it again keeps it. An id that already belongs to something else is refused with a `ValueError`.

Three limits:

- A call that is cancelled before the model is called may leave its message in the thread. It then goes out with the next message.
- If the process is killed while the model is called, the message is stored, and may go out together with the next one.
- If a turn fails, a `HumanMessage` that other middleware added after the last model call, or put in place of the user's own message, may be stored as the user's.

## When saving a fact fails

The user still gets the reply, and the message says that its facts are missing. `memory.failed_extractions(user)` lists such messages. It also lists messages of turns that failed, were cancelled or still run. So leave the recent ones: a turn may still work on them.

```python
for event in memory.failed_extractions("erin"):
    try:
        remembering.extract("erin", event.id)
    except Exception as error:  # It stays in the list, and the others go on.
        print(event.id, type(error).__name__)
```

Or let the middleware do it: `remembering.extract_failed("erin")` tries the failed messages of the user, oldest first, and returns the ids that still fail. It takes a message only if its reply is stored and its turn began after the user's last forget, because an older one may say again what was forgotten. It also leaves messages that version 2.0 stored. `extract` reads any of these. `extract_failed` has no limit on tries, so it asks again for a message that the model refused.

With [`background_extractors`](recall-and-search.md#extract-in-the-background), the middleware also makes extraction retries by itself: it extracts again, without your sending anything. After a completed turn, it tries again the user's failed messages of turns that began before that one, each at most 3 times after the first. A turn that began earlier and whose own extraction still waits, as when two turns of one user run at once, can be tried too. A message that is extracted later can add a fact next to a newer one that says otherwise, because it may replace only older facts. Run extraction retries, these or `extract_failed`, only once every process that uses the collection runs version 2.1: a forget by version 2.0 does not record its time.

`extract` raises if it fails again. A message that the model refused stays in the list. Asking again costs again and most likely ends the same. A job that runs often should remember those that raised `ModelRefusalError` (from `langchain_core.exceptions`) and skip them. `extract` replaces whatever an earlier attempt stored for that message. A fact that was said later, or that the user restored later, is not replaced. If one of the message's own facts was replaced or restored since, nothing changes. A message that repeats a fact you have since forgotten is listed too if its facts are missing, and extracting it stores the fact again.

A user's message without a reply has `answered_by` set to `None`. If the reply was forgotten, its id stays there. That message is answered already: it is not asked again, and sent alone it is refused with a `ValueError`. To ask it again, send it with a new id.

## The thread is a cache

Show a user their history from `memory.events`, not from the LangGraph thread. The thread is made again from the stored messages if you delete it, if memory fails before a turn begins, or if two turns ran at once. It then holds the turns that have a reply, as plain text without tool calls.

`delete_thread` does not delete a conversation. Its messages stay in memory, and the next call brings them back. To delete, use [`forget`](forgetting.md).

Anything else that you put in the thread yourself is gone when the thread is made again. So give the agent its instructions with `system_prompt`, not with a `SystemMessage` in the thread. Send only the new message: a history that is sent again reaches the model twice.

## When a user does not wait

A second message may come while the first is still being answered, on the same server or on another. Nothing is locked, and the first turn is not cancelled. Both get an answer and both are stored. The next request holds both, in the order in which the turns began. So "Book Paris", then "No, Rome" ends with Rome, whichever answer came last.

What it costs:

- Each turn counts the replies of its conversation, in an index that `create_indexes` makes. In an earlier build this took 3 ms for 5,000 replies.
- After two turns at once, the next one makes the LangGraph thread again from the stored messages. The tool calls of earlier turns are gone from it, and a summary that `SummarizationMiddleware` had made is made again.

What it does not do:

- The second turn is not told that the first is still running. The model may be sent "No, Rome" without "Book Paris".
- A tool that needs no approval still runs in the first turn.
- If the later message's facts are saved first, "I live in Paris" cannot replace "I live in Rome". Both are current then, each with its date.
- A conversation has no branches. A call with the config of an earlier checkpoint is refused with a `ValueError`, whether it brings a new message or a second approval. Nothing of it is stored. Call without the checkpoint id, or in a new conversation. You can still read earlier checkpoints.

## Your agent's setup

Give each call the config from `memory.config(user, conversation)`. It keeps users apart, and the middleware refuses a thread id of any other form. The user name is not authentication, so check who is calling before you use it. `memory.config` refuses a user that is `None`, empty or not a string. So never `str()` an id that may be missing: `str(None)` is one user for everybody without one.

Put `UserMemoryMiddleware` before any middleware that adds a message. Otherwise that message can be taken for the user's.

A call may hold several user messages. Each is stored and gives its own facts. A search is for all of them together, and the last one carries the facts, because the reply follows it.

`ainvoke` and `astream` work, and do not block the event loop. `Memory` takes a `MongoClient` there too, not an `AsyncMongoClient`.

## Deep Agents and other agents

Pass `UserMemoryMiddleware` in `middleware=` of `create_deep_agent`, with `checkpointer=memory.saver()`. Deep Agents' own `MemoryMiddleware`, which reads files such as `AGENTS.md`, is another thing, and both work. Deep Agents puts ours after its summarization, which was tested. A subagent with a context of its own does not get it. A subagent that does get it, such as one with `mode="fork"`, is refused with a `ValueError`, because its task is not the user's. Do not use `memory.saver(ttl=...)` with Deep Agents: see [forgetting](forgetting.md#the-database-it-needs).

If a tool calls another agent, give that one a config from `memory.config`, not the tool's own. An expert agent that a tool calls gets no memory middleware: its task is not the user's.
