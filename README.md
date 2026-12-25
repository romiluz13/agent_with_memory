# agent_with_memory

Memory for [LangChain](https://docs.langchain.com/oss/python/langchain/agents) agents, stored in MongoDB. A fact a user states in one conversation is known in their next one, and only to them.

> Version 2 is under construction on this branch. What is described here works and is tested with scripted models. It has not been run with a real one yet. Version 1 is at the tag `v1`.

## Use it in your agent

Start MongoDB with `docker compose up -d --wait`, then add one middleware:

```python
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

from agent_with_memory import Memory, MemoryMiddleware, NewFact

client = MongoClient("mongodb://127.0.0.1:27017/?directConnection=true")
memory = Memory(client["my_app"]["memory"])


def extractor(message, *, previous_reply, current_facts):
    """Return a NewFact for each fact in what the user said. A real one asks a model."""
    if not message.startswith("I live in "):
        return []
    homes = (fact.id for fact in current_facts if fact.text.startswith("I live in "))
    return [NewFact(message, replaces=tuple(homes))]


remembering = MemoryMiddleware(memory, extractor)
agent = create_agent(
    model,  # any LangChain chat model
    middleware=[remembering],
    checkpointer=MongoDBSaver(client, "my_app"),
)

agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("alice", "second"))
```

The second request carries the fact and the time it was said. `current_facts` holds all of the user's current facts, so the extractor can replace an older one too.

A call may hold several user messages. Each is stored and gives its own facts. Recall searches for all of them together, and the last one carries the memories, because the reply follows it.

Always get the config from `memory.config(user, conversation)`. It keeps users apart, and the middleware refuses a thread id of any other form. The user name is not authentication, so check who is calling before you use it.

Put `MemoryMiddleware` first in the middleware list. Otherwise a message that another middleware adds can be taken for the user's.

`ainvoke` and `astream` work too, and do not block the event loop.

## Find old memories

Each request gets the 10 facts that became current last, and up to 10 more that search finds for the message. Search needs indexes, which you create once:

```python
memory.create_indexes()  # waits until they are ready
```

Without them the agent still works, but only the newest facts are recalled, and a warning in the log says so. If search fails, the turn goes on with what is left. A fact that was just replaced is never recalled, although the indexes lag a little behind.

The second argument of `Memory` decides how search works:

| | Finds | Needs |
| --- | --- | --- |
| `Memory(collection)` | the same words | nothing more |
| `Memory(collection, "voyage-4")` | also the same meaning. MongoDB makes the vectors. | Atlas. On your own MongoDB this is a [preview](https://www.mongodb.com/docs/search/self-managed/current/installation/docker/). It needs a Voyage AI key and the image `mongodb/mongodb-atlas-local:preview`, which this repository does not use. |
| `Memory(collection, embeddings)` | also the same meaning. Your LangChain embeddings object makes the vectors. | whatever that object needs |

Words are the default because they need no key. For "What can I cook tonight?" to find "Allergic to shellfish", you need one of the other two. The second has not been run yet: without a key we could only check the index and the query that are sent.

An embeddings object gives a vector only to what is stored from then on. Older memories are still found by their words. If you change the model later, start a new collection.

Search needs MongoDB 8.0 or newer with MongoDB Search, as in Atlas and in the Docker image used here. It creates two search indexes at most, and a free Atlas cluster allows three.

## See what was recalled

Each user message keeps a receipt of the memories that were sent with it, stored before the model is called:

```python
asked, reply = memory.events("alice", "second")
asked.receipt.memories  # the id of each, and its place among the newest and in the search results
asked.receipt.search  # "text" here: which search answered, or "unavailable"
```

`MemoryMiddleware(memory, extractor, mode="log")` sends messages from the user's other conversations instead of facts: the 5 newest, and up to 5 more that search finds. A message without text is left out, and one of more than 2,000 characters is shortened and says so. `mode="none"` sends nothing. Messages and facts are stored in every mode, so you can compare them.

## When a fact changes

A new fact names the facts it replaces. They are no longer recalled, but they are kept:

```python
agent.invoke({"messages": [HumanMessage("I live in Rome.")]}, memory.config("alice", "third"))

[rome] = memory.current_facts("alice")
rome, paris = memory.fact_history("alice", rome.id)
paris.time  # when Alice said it
paris.changes  # when it was replaced, and by which fact

memory.restore("alice", paris.id)  # both are current now
rome, paris = memory.fact_history("alice", rome.id)
paris.changes  # now also when it was restored
```

The extractor only proposes. A fact is replaced only if it is the same user's, still current, said earlier than the new one, and not restored since. Otherwise both stay, so a wrong proposal cannot reach another user or undo something newer.

## When something fails

If a reply fails, the user's message is kept. Send the same message again, or go on with another one:

```python
question = HumanMessage("What can I cook?")
try:
    agent.invoke({"messages": [question]}, memory.config("alice", "fourth"))
except Exception:  # The model timed out, a tool crashed, ...
    agent.invoke({"messages": [question]}, memory.config("alice", "fourth"))
```

The message is stored once, and memories are recalled again for the new attempt. Whatever is left of the failed attempt, such as a tool call without a result, is not sent to the model. The message object got its id in the first call. If you build it again, give it the same id and the same text. If the error came before the message could be stored, only sending it again keeps it. An id that already belongs to something else is refused with a `ValueError`.

Two limits:

- A call that is cancelled before the model is called may leave its message in the thread. It then goes out with the next message.
- If a turn fails, a `HumanMessage` that other middleware added after the last model call, or put in place of the user's own message, may be stored as the user's.

If only saving the facts fails, the user still gets the reply, and the message says so. Try it again on its own:

```python
for event in memory.events("alice", "fourth"):
    if event.extraction_failed:
        remembering.extract("alice", event.id)
```

`extract` raises if it fails again. It replaces whatever an earlier attempt stored for that message. A fact that was said later, or that the user restored later, is not replaced. If one of the message's own facts was replaced or restored since, nothing changes.

A user's message without a reply has `event.answered_by` set to `None`. The LangGraph thread is only a cache of these events: if you delete it, or memory fails before a turn begins, the conversation goes on from the turns that have a reply, as plain text without tool calls. Anything else you put in the thread yourself is gone then, so give the agent its instructions with `system_prompt`, not with a `SystemMessage` in the thread.

## Develop

See [CLAUDE.md](CLAUDE.md) for the commands, the modules and the rules the tests hold.
