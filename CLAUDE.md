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
uv run --no-dev demo             # the demo page. It starts a MongoDB of its own
uv run demo --claude             # the same with Claude and your key. `--atlas`: your own Atlas
uv run docs/demo/record.py       # makes the README's recording again, from the running demo
tests/install.sh                 # installs a tag of a clone into an empty environment, needs MongoDB

# The same on the oldest supported Python. Run it after the above: both use one test database.
uv run --isolated --python 3.12 ruff check
uv run --isolated --python 3.12 mypy
uv run --isolated --python 3.12 pytest

docker compose down -v           # remove MongoDB and its data
```

If port 27017 is taken, set `MONGODB_PORT` for Docker Compose and `MONGODB_URI` for the tests. The tests empty the database `agent_with_memory_test`.

## Modules

All are in `src/agent_with_memory/`. What a developer uses comes first, and `__init__.py` lists it in the order in which they meet it:

- `memory.py`: `Memory`, all that an application calls. Its public methods are those that the README shows, and a test holds that. What only a turn needs belongs in `Turn`.
- `middleware.py`: `UserMemoryMiddleware`, which with `model_request.py` is the only code that knows the shape of a turn and its requests, but for `asked`, which `saver.py` reads. Its first lines tell how a turn goes. `extract` does the last step again for one message. `Extractor` is the callable it takes.
- `model_extractor.py`: `ModelExtractor`, the `Extractor` that comes with the package, with the instructions that the model gets. It knows nothing of the database.
- `documents.py`: what the collection holds, as dataclasses: `Event`, `Fact` and `Change`, `NewFact`, `Receipt` and `Seen`, `Recalled`. `NewFact` and `Recalled` are not stored.
- `check.py`: `python -m agent_with_memory.check`, which tells an adopter whether the promises hold on their database, and `check(memory)` behind it. It is not exported from `__init__`, or `python -m` would warn.
- `raw_look.py`: what the package has to find where a user's text is still stored, `holding` and over it `places_holding` and the demo's count `documents_holding`, and `anything_of`. `tests/raw_scan.py` is the tests' own, which scans every collection.

What they are made of:

- `model_request.py`: `for_model`, what the model is sent and why, as one function of the messages, the facts and what it returned the last time. It touches neither the database nor LangGraph.
- `turn.py`: `Turn`, what one turn reads and stores. `Memory` makes it from the `Run`, so it holds the user, the conversation and the thread key, and no call can leave one out. For `extract`, which is called outside a run, it is made from the stored message.
- `search.py`: `Search`, with the search indexes and the hybrid query.
- `vectors.py`: the two ways to get vectors, `MadeByMongoDB` and `MadeHere`. `Search` uses one of them, or none.
- `forgetting.py`: `Forgetting`, which finds what goes with a fact or a message and deletes it. For `forget_user` it sets the mark, and has `ThreadKeys` clear until the user is gone.
- `thread_keys.py`: `ThreadKeys`, with the transactions, and `Run`, what a run began with. `clear` deletes what a forget leaves: old threads, and everything of a user who is marked. It is here because the saver finishes that too, when it asks for the key of a run.
- `saver.py`: `ForgettingSaver`, the checkpointer that `memory.saver()` gives. Of messages it knows only their ids, and of a turn only whether it has its reply, which it reads from the middleware's `asked`. It reads the ancestors of a checkpoint with a plain `MongoDBSaver`, because none of them begins a run.
- `thread_ids.py`: how a thread id names its user and conversation.
- `time_limits.py`: how long a turn and a forget may wait.
- `queries.py`: the queries that several of these need. Every query of the package names its user, and a part such as `closed_by` goes into one that does. Only `check.py` looks across users: for forgets that were not finished, for users that a killed check left, for threads that lack a key, and whether the application has stored any message.

One collection holds four kinds of document. An event is one message as it was said, in the field `text`, and its id is the LangChain message id. A user's event also holds the id of its reply, the receipt: what recall chose for it in its last try, `ever_sent`: the facts that any try sent, and `extraction_failed`. A correction is an event of the user too, made by `correct`: its `conversation` is None, and it has no reply and no receipt. A fact is one statement about a user, in the field `statement`, with the event it came from, whether it is current, and its changes: each time it was replaced or restored. A marker, of the kind "forgotten", is what stays of a deleted event: its id and its user. A user document, of the kind "user", holds the user's thread key, `threads_left` while old threads are not deleted yet, `writes`, a count that makes two transactions of one user collide, and `leaving` if the whole user is being forgotten.

An event has two times. `time` is when it was said, by the clock of the server that stored it, and it never changes. Users see it, and it decides which of two facts is newer. `began` is when the turn began that stored it: for a reply, the turn that gave it, and for a user's message, its last try. It comes from MongoDB's clock, which all servers share, in the read that begins a run. It decides the order of turns, and whether an approval is too old. A fact's `time` is that of its message, and `current_since` is when it was stored or last restored: a fact that is current again after a forget or a repeated extraction keeps it.

The **thread key** is the key under which a user's LangGraph threads are stored. Every forget changes it. The decision is in `docs/adr/0001-a-saver-of-our-own.md`.

## The demo

`demo/` is one page on the real package with a scripted model and extractor, which `uv run --no-dev demo` starts, or with Claude, with `--claude`. It is not in the package, and imports only what `__init__` exports, and the count of `raw_look.py`. Keep it small enough to read: at most 660 lines of Python in all, one HTML, one CSS and one JS file, no build step, nothing from another host.

- A `Talker` is who replies and extracts, and what the page says of them: `scripted.py` has the scripted one, `models.py` makes the one of Claude. The scripted model answers from the request that it was sent, so a reply holds a fact only if memory sent it. `actions.py` is what the page can do, `web.py` the HTTP server, `__main__.py` the command.
- The page keeps no memory of its own: it makes a message's id before it sends it, and reads the whole state again after each action. A turn is read to its end also if its page is gone.
- The server is on 127.0.0.1, refuses a foreign `Host`, and a POST that lacks its own `Origin` or is not JSON. Text is shown as text.
- Without its flags it reads no key and no `MONGODB_URI`. It turns tracing off.
- `models.py` holds all that is sent to Anthropic, each number with the page it comes from. It gives the client the address, and no proxy or telemetry from the environment. What Anthropic says of an error is shown on the page and never logged.
- What was typed to the script is never sent to Claude: each has its own database.
- Why Claude ended a reply short is kept by the demo, by the message's id, in the collection `stopped`.
- `tests/test_demo.py` tests it over HTTP. The journeys in a browser are not part of `uv run pytest`.

## Rules the tests hold

- `memory.config(user, conversation)` makes the thread id, and the saver reads the user and conversation back from it. A thread id of any other form is refused. The check catches mistakes; it does not prove who made the id. Never build one by hand.
- `UserMemoryMiddleware` comes before any middleware that adds a message, or it would take that message for the user's. Deep Agents puts it after its summarization, which is tested.
- `before_agent` decides which messages are the user's, and their ids are kept for the turn. Never look for "the last HumanMessage" later, because other middleware may have added one.
- Several user messages in one call are one turn. Each is stored and gives its own facts. The last one carries the facts and the receipt, because the reply follows it.
- A turn is open until its reply is stored. A thread is only a cache of events. It is left as it is if its last turn is complete and it has held as many replies as are stored in the conversation. Otherwise it is made again from the completed turns in the events. So nothing of a failed turn reaches a later request, and nothing of a turn that ran at the same time is missing.
- That count is in the thread's state. Never compare the messages instead: SummarizationMiddleware removes old ones on purpose, and would summarize again at every turn. A reply counts also if its question was forgotten. It does not count if the thread that is made again lacks it, or would have it in the wrong place, so that the next turn makes the thread once more.
- Two turns may run at once, on two servers. There is no lock, and neither knows of the other. LangGraph keeps the thread of the run that wrote last. The second run may find the first one's message in the thread before that turn has begun, and answer both.
- Completed turns are read back by the replies, in the order in which their turns began, and by the messages that each answers. Never use `answered_by` for this: it keeps one reply, and a message may have two. The message then stands once, before the first.
- An approval is refused if the user has said anything in the conversation since its turn began. `wrap_tool_call` does it, because it runs before every tool, whichever way another middleware pauses. It asks only until the model is called again, which it knows by the run having recalled nothing yet. So a turn whose approved tool has run is finished.
- An answer without an id to a thread whose last turn is complete is refused by the saver, because LangGraph runs nothing then. One with an id is ignored by LangGraph, and a test notices if that changes. If the newer turn failed or still runs, LangGraph runs that turn again, whatever the answer names, and nothing of ours can tell.
- The conversation has no branches. The saver notes in the `Run` that the caller named a checkpoint which is not the newest. It cannot refuse the call there, because reading an old state looks the same to it. So it refuses every write of such a run, and the thread stays as it was. A checkpoint id that names nothing, because the thread was forgotten or deleted, is no newer. LangGraph may write only after the model or a tool has run, so `Memory._turn` refuses it first. Else a new message would be sent with all that was said since, which the caller does not show, and a second click on an approval would run its tool again.
- A retry is the same message sent again. It never resumes the graph, because what was recalled is gone.
- After a failed turn the thread still holds its messages. `before_agent` marks each message it begins with, so one that is sent again, without the mark, can be told from one that was left behind.
- Other middleware may add a HumanMessage to a turn. Its id is noted on the user's event before the model is called, because after a failure it would look like something the user said next. The limit: if a turn fails, a HumanMessage that other middleware added after the last model call, or put in place of the user's own message, may be stored as the user's. Nothing in the thread tells the two apart.
- The turns read back are put in the thread with `Overwrite`. LangGraph would stream them to the caller as new messages if they were returned as a list.
- A message id comes from the caller. It is a retry only if the user, the conversation and the text are the same too. Any other message with a stored id is refused, and the error does not say whose id it is.
- An error in `before_agent` is kept, and raised by the model call, or by `after_agent` if other middleware ends the turn first. A hook that raises cannot change the thread, and what the call brought would go out with the next message. The thread is not repaired: it is emptied and counts as new, so the next call builds it again from the completed turns. A message that was stored stays stored. After a refusal the thread is built again at once, because in an empty thread a message that already has its reply would be answered again.
- A model call or `after_agent` without a turn raises a plain error. This happens when a graph is resumed after its turn could not begin.
- A call that is cancelled or killed in `before_agent` cannot change the thread. Its message goes out with the next one.
- Recalled text goes into the current user message of the request only. It never enters the graph's messages or state, so it is never checkpointed and no stream mode shows it. What a run has recalled is kept in the middleware, under the run's `Run` and the message that carries the facts, because a graph may run the agent twice at once.
- Claude refuses a request in which anything before a thinking block has changed. So a request has no thinking from earlier turns, and the thread keeps all of it. The current turn's thinking goes out unchanged while all that goes before the turn's first reply is unchanged: the thread's state holds a digest of the ids and contents. When that changes, the thinking up to then is left out, and what the model thinks later is sent. Thinking blocks that are sent are an unbroken run. Nothing else in a request may change what was already sent in the same turn.
- A request has at most 40 messages of the history before the current turn, cut before a message of the user, and the current turn whole. A turn begins with the first message in `asked`. A summary of `SummarizationMiddleware` stays, because it stands for all that was cut. If the last turn alone is longer than 40, it is sent as what the user said and its final reply. What the user said is told by the mark `BEGUN`, because other middleware adds messages without it.
- A turn that resumes after a pause reads its facts back once, by the ids in its receipt, also those replaced meanwhile. It never recalls again, because a turn goes on with the request it began with. A fact that no longer exists is left out.
- Recall gives all current facts if there are 20 or fewer, and then searches nothing and makes no vector for the message. Of more it gives 20: up to 10 that search finds, and the newest for the rest. Each is sent once, with the time it was said. The newest are read from the collection, so a fact is there in the next turn without waiting for a search index. A fact gets its vector when it is stored, also if its user has few.
- Recall gives facts, never messages. The search indexes read `statement` and `embedding`, and only facts have these fields. Never give another kind of document one of them: with vectors made by MongoDB, whoever uses the package would pay for a vector of each.
- The search indexes lag. Each search therefore filters by user, kind and currency, fetches more than it needs, and matches the same filter again on the documents as they are now.
- A search has one time limit for all it does in MongoDB, the second try included. A timeout or a lost connection is a failure like any other. The second try, by words, is for errors: a hang leaves no time for it. An embeddings object is outside the limit.
- Missing search indexes are logged in the first turn of a process. A turn with nothing to search tries the look once in a process. A search looks again as long as it has not found them all ready. A role that may not list search indexes is the exception: the log says so once, nobody looks again, and every search is tried, so a receipt may say "text" although the index is missing and nothing was searched.
- An error of an embeddings object is logged by its type only, because it may repeat the text.
- One ranking runs by itself, without `$rankFusion`, which MongoDB 8.0 may refuse. Where both are asked and it is refused, search remembers that, says so once and makes no more vectors for questions. `check` then says that it searches by words.
- Search may fail, lack its indexes or lack its vectors. The turn then goes on with what is left: text search if only vectors fail, otherwise the newest. The log and the receipt say so.
- The receipt is stored when the facts are chosen, before the model is called. It holds ids, places and how search went, never text.
- Creating indexes is a step of its own. Opening `Memory` never creates one. There are at most two search indexes.
- Facts come from the user's own message. The previous reply and the current facts are context. A tool's result is passed to the extractor only if it was the reply itself.
- The extractor sees all current facts and proposes; `Turn` decides. A new fact may name several facts to replace. Each is replaced only if it is the same user's, still current, said earlier and not restored since; the others stay as they are.
- A message has the facts of its last extraction only. The extractor is shown the facts as they were without the message's own. A fact that is found again keeps its id, the others are deleted, and what they replaced is current again. But once one of its facts was replaced or restored, extracting it again changes nothing.
- An extraction stores its facts and closes the old ones in one transaction, so a crash leaves nothing half done.
- `correct` makes the user's wording a fact that replaces the one named, whatever the clocks say, if it is current, and otherwise stores nothing. No extractor or model takes part, and `extract` refuses the id of a correction. It has no conversation, so no thread or request holds it as a message.
- `preview` takes the id of a fact or of a message of the user. A message goes with its facts, by the rule above. The id of a correction does what the id of its fact does, so the wrong fact does not come back. The error for any other id is the same, so it tells nothing of other users.
- `recalled` reads back the facts of a request by their ids. A deleted one is a gap, never made up.
- The readers ignore fields that they do not know, also inside a receipt and a change, so make no dataclass from a whole stored document.
- The export in the README is a loop over the public readers. A new field of an event or a fact must be in it, or be named there as left out.
- `restore` leaves both facts current. A fact's changes hold ids, never text. They are added to; a repeated extraction takes back its own, and a forget takes back or renames the last one.
- `NewFact` refuses anything but a text and a tuple of ids, because a model fills it in. One malformed fact fails the whole extraction, and nothing is stored.
- `fact_history` follows every fact that was replaced, restored or not, and lists each once.
- `ModelExtractor` takes an answer only if it is whole and in the form asked for. LangChain closes the brackets of a cut-off one, so the answer is read here: text must be valid JSON from its first brace to its last, a tool call must be the only one, and the model never streams, because nothing is left to see of a cut-off call that came in pieces. LangChain gets the schema and not the class, because it logs what does not fit a class. It raises outside of `except`, so that no error or log line holds what the user or the model said. Its call is tagged `nostream`.
- A run that Deep Agents marks as a subagent is refused before anything is stored, because its task is not the user's.
- A user's message is stored with `extraction_failed`, and only storing its facts clears it. So a turn that fails, is cancelled or is overtaken leaves a message that `failed_extractions` lists. A failed extraction, or one that returns a plain string, keeps the reply. `extract` of a message that has its facts does not mark it again: its error reaches the caller.
- A turn needs `memory.saver()`. When a run begins, the saver puts a `Run` in LangGraph's config: the user, their thread key, what they have forgotten and the time. The middleware reads it there, and refuses to work without it. A sub-graph keeps the `Run` of its parent. An agent that a tool calls may get its caller's config, so a `Run` counts only for its own thread id and its own Memory: otherwise one user would be sent what another said.
- Every write of a `Turn` that holds text or a receipt (message, receipt, reply, facts) is a transaction that also changes the user document, and fails if the thread key is no longer the one the run began with. Vectors are made before the transaction, because they can take long.
- `correct` is such a transaction too, so one that meets a forget stores nothing.
- A turn changes the user document last in its transaction, because if the process dies, the lock on it blocks the user until MongoDB gives up, after a minute. Other calls wait 5 seconds and raise a `TimeoutError`.
- A forget changes it first, so that messages wait for it. Otherwise each would make a long forget begin again. It has 50 seconds, because MongoDB ends a transaction after 60. The preview reads all events of the user in one query: one for each conversation is too slow for thousands of them.
- A forget is one transaction that deletes and changes the thread key. The old threads are out of use from then on. They are deleted afterwards, by the forget, or by the user's next turn or forget if it was killed: `threads_left` on the user document says so. The list of threads is made before the key is read, so a newer thread is never deleted. `Memory` tries `clear` once more if it fails, the second time within 50 seconds. If a forget cannot delete them either time it logs a warning, because it has happened.
- `forget_user` is not one transaction, because a long history would never fit in one. It first gives the user document a new key and marks it `leaving`, then deletes in batches, and the user document last. Whoever finds the mark finishes: `begin` gives nobody a key before that. Each batch is a transaction under the key of the mark, so a slow call deletes nothing of a user who is back, not even a message with an old id.
- The saver looks at the key after every write, and deletes what it wrote if the key has changed. If the process is killed in between, a checkpoint stays that no one reads, until the next forget.
- The preview is made again inside the transaction. A reply that is new since then goes, unless all are kept. More facts than shown refuse the forget, and more messages cannot come without more facts.
- A reply may repeat a fact if the fact or its message was in its conversation before it, said there or sent there. A reply holds the ids of the messages it answers, because two turns at once may answer one message.
- When a fact goes only because its message goes, what it had replaced is current again, unless a fact that stays has overtaken the deleted one. Then it stays replaced, now by that one, so that history, export and forget still reach it. The fact that replaced a forgotten one is otherwise never touched.
- `answered_by` keeps the id of a forgotten reply. The message is not a failed one. It is left out of the thread, because it may say again what was forgotten, and it is never one of a turn again: sent alone it is refused, and in a history it is left out unless another reply of it is still there. The events decide this, not the thread, and by user, so in any conversation. What is new in a call is told from the history as it was sent, forgotten replies included, or the questions before them would look new.
- A turn asks for the thread key right before and right after each call of the model and each tool, and before each extraction, and ends with a `ForgottenError` if it changed. After the call too, so that no hook of another middleware sends the history on. What is on its way cannot be called back, and there is no lock for the gap between the look and the call.
- What a message was sent in an earlier try stays in `ever_sent`, which is what the preview reads.
- A message with the id of a marker is refused if it is new, and left out of a history that the caller sends. The saver leaves it out of every checkpoint too, also inside an `Overwrite`, because LangGraph stores a run's input before any hook runs.
- The Memory collection and the transactions take no concern from the client. PyMongo would send its write concern with each write inside a transaction, which MongoDB refuses, so an address with `w=majority` would store nothing; and `$search` and transactions refuse most read concerns. A commit and the delete of old threads ask for a majority. The saver keeps the client's settings. One test gives a client all of them.
- An `AsyncMongoClient` is refused when `Memory` is made.
- `check` says PASS only for what it saw. A promise whose proof needs another one, such as a second user who gets nothing of the first, is UNKNOWN if that one did not pass. It prints no text and no user of the application, and of an error that is not ours only the type, and MongoDB's `codeName` for it.
- No object of the running application keeps an error: its traceback holds the words of a turn, also after `forget_user`.
- The `check` command advises to delete a search index only if it FAILED or keeps not finding the fact, never for an error of a search.
- Only a name that is wholly of the check's own form is one of its users: the prefix, 12 hex digits, `-a` or `-b`. A user of the application may begin the same way.
- `check` asks each search index alone, so that a hit of one does not hide that the other finds nothing.
- No way out of the `check` command gives 0 without all its verdicts.
- A signal to the `check` command ends it between two turns. An exception raised by the signal can arrive inside LangGraph's threads, and then Python never exits.
- LangGraph calls sync hooks inline on the async path. Hooks that touch MongoDB or the extractor therefore have an async version that runs in a thread.

## Tests

GitHub runs lint, types and all tests on Python 3.12 and 3.15 for each push to `main` or `v2` and each pull request (`.github/workflows/tests.yml`). Once a week `newest.yml` runs the types and the tests on Python 3.15 with the newest versions of all dependencies, and on MongoDB 8.0 without the tests marked `both_rankings` or `made_by_mongodb`. GitHub starts a schedule from the default branch only, so it starts with the release.

`tests/extraction_cases.json` holds messages for a run of the extractor's instructions on a real model, with what may be saved from each and what must not. It is judged so: a missing `save`, anything of `not` and a wrong `replaces` are errors; a further fact is counted and shown, not an error. `tests/test_live_claude.py` counts what a machine can and prints the rest. No model has run them yet.

There is one main seam: a real `create_agent` with the middleware, on a real MongoDB, with a scripted model that keeps the requests it was sent (`tests/conftest.py`). `ModelExtractor` has a seam of its own, called directly with a `ChatAnthropic` whose call to Anthropic is scripted (`tests/test_model_extractor.py`). Test what the model was sent, what `Memory` returns and what the raw database holds. When a test claims text is absent, first show that the same scan finds text that is there.

Claude's rules about thinking are checked on what `langchain-anthropic` would send (`Claude` in `tests/test_claude_requests.py`). `tests/test_live_claude.py` asks Claude itself. It costs a little, so it is skipped unless both `ANTHROPIC_API_KEY` and `AGENT_WITH_MEMORY_LIVE=1` are set. `tests/test_live_voyage.py` has MongoDB ask Voyage AI, and runs only with its own address variables.

`tests/claude_stand_in.py` is a server on this computer that answers as Anthropic's API and refuses what its published rules refuse, thinking out of place included. `demo --claude` runs against it, and so does each live test, so no test needs a key. It shows that the rules are kept, never that Claude accepts a request.

`tests/proxy.py` stands between a client and MongoDB, and hangs or cuts the connection for the command that a test names.

The search indexes are built once and kept between runs. Call `wait_for_search(db)` before a test expects search to find something. A test about a lagging index checks afterwards that the index was still behind, and tries again if it was not.

`tests/test_readme.py` runs the README's Python code as written, so keep its blocks runnable from top to bottom.

`INSTALL_FOR_AGENTS.md` is what a coding agent follows to add the package to a project. `tests/test_agent_guide.py` runs its Python blocks, tries its known mistakes and holds its length and install line. The sample project, its judge and what agent runs showed are on the branch `agent-runs`.

The landing page is `site/`. Its numbers come from `site/run.json` (`uv run python tests/page_recording.py`), and `tests/page/` holds its browser tests (`npm ci && npm test`).
