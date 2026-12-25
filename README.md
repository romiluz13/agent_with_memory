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


agent = create_agent(
    model,  # any LangChain chat model
    middleware=[MemoryMiddleware(memory, extractor)],
    checkpointer=MongoDBSaver(client, "my_app"),
)

agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("alice", "second"))
```

The second request carries the fact and the time it was said. Each request gets the 10 facts that became current last. `current_facts` holds all of the user's current facts, so the extractor can replace an older one too. Send one user message per call: for now, only the last one is remembered.

Always get the config from `memory.config(user, conversation)`. It keeps users apart, and the middleware refuses a thread id of any other form. The user name is not authentication, so check who is calling before you use it.

Put `MemoryMiddleware` first in the middleware list. Otherwise a message that another middleware adds can be taken for the user's.

`ainvoke` and `astream` work too, and do not block the event loop.

## When a fact changes

A new fact names the facts it replaces. They are no longer recalled, but they are kept:

```python
agent.invoke({"messages": [HumanMessage("I live in Rome.")]}, memory.config("alice", "third"))

[rome] = memory.recall("alice")
rome, paris = memory.fact_history("alice", rome.id)
paris.time  # when Alice said it
paris.changes  # when it was replaced, and by which fact

memory.restore("alice", paris.id)  # both are current now
rome, paris = memory.fact_history("alice", rome.id)
paris.changes  # now also when it was restored
```

The extractor only proposes. A fact is replaced only if it is the same user's, still current, and said earlier than the new one. Otherwise both stay, so a wrong proposal cannot reach another user or undo something newer.

## Develop

See [CLAUDE.md](CLAUDE.md) for the commands, the modules and the rules the tests hold.
