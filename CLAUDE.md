# agent_with_memory

Memory for LangChain agents, on LangGraph and MongoDB. People read this code to learn from it, so keep it small and clear.

Version 2 is being built on the `v2` branch. Version 1 is at the tag `v1`; nothing from it is reused.

## Commands

```bash
uv sync                          # install, from uv.lock
docker compose up -d --wait      # start local MongoDB on 127.0.0.1:27017
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest                    # needs MongoDB, no API key

# The same on the oldest supported Python. Run it after the above: both use one test database.
uv run --isolated --python 3.12 ruff check
uv run --isolated --python 3.12 mypy
uv run --isolated --python 3.12 pytest

docker compose down -v           # remove MongoDB and its data
```

If port 27017 is taken, set `MONGODB_PORT` for Docker Compose and `MONGODB_URI` for the tests. The tests empty the database `agent_with_memory_test`.

## Modules

- `src/agent_with_memory/memory.py`: `Memory`, the only code that queries the collection. Every query names its user.
- `src/agent_with_memory/middleware.py`: `MemoryMiddleware`, the only code that knows the shape of messages and requests. It stores each message, recalls facts before a turn and extracts facts after the reply. `Extractor` is the callable it takes.

One collection holds two kinds of document. An event is one message as it was said, and its id is the LangChain message id. A fact is one statement about a user, with the event it came from, whether it is current, and its changes: each time it was replaced or restored.

## Rules the tests hold

- `memory.config(user, conversation)` makes the thread id, and the middleware reads the user and conversation back from it. A thread id of any other form is refused. The check catches mistakes; it does not prove who made the id. Never build one by hand.
- `MemoryMiddleware` comes first in the middleware list. After another middleware that adds a message, it would take that message for the user's.
- `before_agent` decides which message is the user's, and its id is kept for the turn. Never look for "the last HumanMessage" later, because other middleware may have added one.
- Recalled text goes into the current user message of the request only. It never enters the graph's messages, so it is never checkpointed.
- Recall gives the 10 current facts that became current last, each with the time it was said, and reads the collection directly, so a fact is there in the next turn without waiting for a search index.
- Facts come from the user's own message. The previous reply and the current facts are context; tool results are never passed to the extractor.
- The extractor sees all current facts and proposes; `Memory` decides. A new fact may name several facts to replace. Each is replaced only if it is the same user's, still current and said earlier; the others stay as they are.
- New facts are stored before old ones are closed, and each is closed by a conditional update. A crash or a second writer can leave both current, but never loses one.
- `restore` leaves both facts current. A fact's changes are only ever added to, and they hold ids, never text.
- `NewFact` refuses anything but a text and a tuple of ids, because a model fills it in. One malformed fact fails the whole extraction, and nothing is stored.
- `fact_history` follows every fact that was replaced, restored or not, and lists each once.
- A failed extraction, or one that returns a plain string, keeps the reply and marks the user's event.
- LangGraph calls sync hooks inline on the async path. Hooks that touch MongoDB or the extractor therefore have an async version that runs in a thread.

## Tests

There is one seam: a real `create_agent` with the middleware, on a real MongoDB, with a scripted model that keeps the requests it was sent (`tests/conftest.py`). Test what the model was sent, what `Memory` returns and what the raw database holds. When a test claims text is absent, first show that the same scan finds text that is there.

`tests/test_readme.py` runs the README's Python code as written, so keep its blocks runnable from top to bottom.
