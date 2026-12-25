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

from agent_with_memory import Memory, MemoryMiddleware

client = MongoClient("mongodb://127.0.0.1:27017/?directConnection=true")
memory = Memory(client["my_app"]["memory"])


def extractor(message: str, *, previous_reply: str | None) -> list[str]:
    """Find facts in what the user said. A real one asks a model."""
    return [message] if message.startswith("I ") else []


agent = create_agent(
    model,  # any LangChain chat model
    middleware=[MemoryMiddleware(memory, extractor)],
    checkpointer=MongoDBSaver(client, "my_app"),
)

agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("alice", "second"))
```

The second request carries the fact. Each request gets the user's 10 newest facts. Send one user message per call: for now, only the last one is remembered.

Always get the config from `memory.config(user, conversation)`. It keeps users apart, and the middleware refuses a thread id of any other form. The user name is not authentication, so check who is calling before you use it.

`ainvoke` and `astream` work too, and do not block the event loop.

## Develop

See [CLAUDE.md](CLAUDE.md) for the commands, the modules and the rules the tests hold.
