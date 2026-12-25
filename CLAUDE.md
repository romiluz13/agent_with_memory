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

- `src/agent_with_memory/memory.py`: `Memory`, the only way to the collection. Every query names its user.
- `src/agent_with_memory/search.py`: `Search`, used only by `Memory`. It holds the search indexes and the hybrid query.
- `src/agent_with_memory/vectors.py`: the two ways to get vectors, `MadeByMongoDB` and `MadeHere`. `Search` uses one of them, or none.
- `src/agent_with_memory/middleware.py`: `MemoryMiddleware`, the only code that knows the shape of messages and requests. It stores each message, recalls memories before a turn and extracts facts after the reply. `Extractor` is the callable it takes.

One collection holds two kinds of document. An event is one message as it was said, and its id is the LangChain message id. A user's event also holds the receipt: what recall chose for it. A fact is one statement about a user, with the event it came from, whether it is current, and its changes: each time it was replaced or restored.

## Rules the tests hold

- `memory.config(user, conversation)` makes the thread id, and the middleware reads the user and conversation back from it. A thread id of any other form is refused. The check catches mistakes; it does not prove who made the id. Never build one by hand.
- `MemoryMiddleware` comes first in the middleware list. After another middleware that adds a message, it would take that message for the user's.
- `before_agent` decides which message is the user's, and its id is kept for the turn. Never look for "the last HumanMessage" later, because other middleware may have added one.
- Recalled text goes into the current user message of the request only. It never enters the graph's messages, so it is never checkpointed.
- A turn that resumes after a pause reads its memories back by the ids in its receipt, also those replaced meanwhile. It never recalls again, because a turn goes on with the request it began with. A memory that no longer exists is left out.
- Recall gives the 10 current facts that became current last, and 10 that search finds for the message, each once and with the time it was said. The newest are read from the collection, so a fact is there in the next turn without waiting for a search index.
- In log mode the same holds for the 5 newest and 5 found messages of the user's other conversations. A message without text is not sent, and a long one is shortened and marked. The mode decides only what a request carries. Messages and facts are stored in every mode.
- The search indexes lag. Each search therefore filters by user, kind and currency (in log mode, conversation), fetches more than it needs, and matches the same filter again on the documents as they are now.
- Search may fail, lack its indexes or lack its vectors. The turn then goes on with what is left: text search if only vectors fail, otherwise the newest. The log and the receipt say so.
- The receipt is stored when the memories are chosen, before the model is called. It holds ids, places and how search went, never text.
- Creating indexes is a step of its own. Opening `Memory` never creates one. There are at most two search indexes.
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

The search indexes are built once and kept between runs. Call `wait_for_search(db)` before a test expects search to find something. A test about a lagging index checks afterwards that the index was still behind, and tries again if it was not.

`tests/test_readme.py` runs the README's Python code as written, so keep its blocks runnable from top to bottom.
