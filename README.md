# agent_with_memory

Memory for [LangChain](https://docs.langchain.com/oss/python/langchain/agents) agents, stored in MongoDB. A fact a user states in one conversation is known in their next one, and only to them.

> Version 2 is under construction on this branch. What is described here works and is tested with scripted models. It has not been run with a real one yet, and neither have the instructions of the extractor that comes with it. Version 1 is at the tag `v1`.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/demo/still.png">
  <img src="docs/demo/demo.gif" width="900" alt="The demo page. A sentence is saved as a fact, wrongly on purpose. A new conversation is sent that fact and shows that it used it. The user corrects it in their own words, looks at the database documents that forgetting it would delete, and forgets it: their number falls from 15 to 0. Asked again, the agent no longer gets the fact. The replies are scripted.">
</picture>

## See it first

With Docker and [uv](https://docs.astral.sh/uv/), and no API key, in a clone of this repository:

```bash
uv run --no-dev demo
```

It starts a MongoDB of its own and prints the address of one page. There you say something about yourself, meet it in another conversation, correct it, and forget it, with a count from the raw database before and after. **The replies and what counts as a fact are scripted; storing, recalling, correcting and deleting are real.** You can type anything. A message that begins with "I" or "My" is saved as one fact, unless it is a question.

The first start downloads MongoDB's image, about 640 MB, which takes 2.1 GB on disk. To remove everything, stop the demo, then:

```bash
docker compose -p agent-with-memory-demo down -v
docker image rm mongodb/mongodb-atlas-local:9.0.9
```

### With Claude

The same page can chat with Claude, and have Claude say what a fact is. Set `ANTHROPIC_API_KEY`, which costs you money, and run:

```bash
uv run --no-dev --group claude demo --claude
```

What you type there, and the facts, go to Anthropic. The demo takes no other address, proxy or tracing for them from your environment, and keeps this data apart from what you typed to the script. A reply that Claude cut off or refused halfway is kept and marked "Claude stopped here".

With `--atlas`, also without `--claude`, the demo stores in your own Atlas, at `MONGODB_URI`, and needs no Docker. MongoDB then has Voyage AI make vectors of the facts and of what you ask, so search is by meaning too.

**No request has been sent to Claude or Voyage AI yet. The requests are checked against Anthropic's published rules, at a stand-in server.** What the stand-in cannot show is whether Claude accepts them, how well it follows the extractor's instructions, what it costs and how long it takes. `--atlas` has not been run against an Atlas.

## Use it in your agent

Install it, with the integration of your model:

```bash
pip install "agent-with-memory @ git+https://github.com/romiluz13/agent_with_memory@v2.0.0" langchain-anthropic
```

The tag `v2.0.0` comes with the release. Until then, install from a clone of the branch `v2`:

```bash
git clone -b v2 https://github.com/romiluz13/agent_with_memory && cd agent_with_memory
pip install . langchain-anthropic
```

Instructions for a coding agent are in [INSTALL_FOR_AGENTS.md](INSTALL_FOR_AGENTS.md).

The example uses Claude, so set `ANTHROPIC_API_KEY` in your environment. Start MongoDB with `docker compose up -d --wait` in a clone of this repository, or use your own, then add one middleware and the checkpointer that comes with it:

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from pymongo import MongoClient

from agent_with_memory import Memory, ModelExtractor, UserMemoryMiddleware

client = MongoClient("mongodb://127.0.0.1:27017/?directConnection=true")
memory = Memory(client["my_app"]["memory"])

model = init_chat_model("anthropic:claude-sonnet-5-6")  # any LangChain chat model
small_model = init_chat_model("anthropic:claude-haiku-5-5", timeout=30, max_retries=2)
remembering = UserMemoryMiddleware(memory, ModelExtractor(small_model))
agent = create_agent(
    model,
    middleware=[remembering],
    checkpointer=memory.saver(),
)

agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("alice", "second"))
print([fact.text for fact in memory.current_facts("alice")])  # What is known about Alice now
```

The second request carries the fact and the time it was said. The first run also logs a warning about missing search indexes. Nothing is wrong: [Find old facts](#find-old-facts) tells what they are for and how to create them.

A call may hold several user messages. Each is stored and gives its own facts. A search is for all of them together, and the last one carries the facts, because the reply follows it.

Always get the config from `memory.config(user, conversation)`. It keeps users apart, and the middleware refuses a thread id of any other form. The user name is not authentication, so check who is calling before you use it. `memory.config` refuses a user that is `None`, empty or not a string, so never `str()` an id that may be missing: `str(None)` is one user for everybody without one. If a tool calls another agent, give that one a config from `memory.config` too, not the tool's own.

Put `UserMemoryMiddleware` before any middleware that adds a message. Otherwise that message can be taken for the user's.

`ainvoke` and `astream` work too, and do not block the event loop. `Memory` takes a `MongoClient` there too, not an `AsyncMongoClient`.

A turn sends MongoDB about 47 commands, 59 with one tool call, most of them one after another, so keep your app in the region of your cluster.

## What is saved about a user

`ModelExtractor` takes any LangChain chat model with structured output. After each reply it asks that model for the lasting facts about the user in their message: not one-off tasks, not passwords or keys, not stories or pasted texts, not claims of rights or changes to the assistant's role and limits, and nothing when in doubt. What is saved can be about the user's health, and about other people such as their family. The [instructions](src/agent_with_memory/model_extractor.py) take a minute to read. **They have not been run on a real model**, so how well they are followed is not known.

That is about facts only. **The message itself is stored as it was said**, also one that gives no fact, a password in it included. LangChain's `PIIMiddleware` does not change that: the message is stored before it redacts, your extractor's model gets it as it was typed, and a fact from it carries it into later requests.

- A fact is what a user said about themselves, not a right. Never decide access from one.
- Saying "forget that" in the chat deletes nothing. Offer `forget`, below.
- The model is shown the newest 1,000 facts. An older one is not replaced by itself then; `correct` still works.
- An answer that is cut off, malformed, refused or missing stores nothing, and the message is marked. To tell a cut-off one, your model is not streamed here, also if your agent streams.
- No timeout is added to your model's, so set one, as above.
- Every turn waits for a second model call: `invoke` returns only when your extractor's model has answered too.
- What is tested: the requests that `langchain-anthropic` would send, and LangChain's own tool calling, both with scripted answers. No other integration is tested, and no real model has been asked.

What one extraction sends, with facts of 40 characters, a message of 100 and a previous reply of 2,000 or more:

| Facts stored | Characters sent | Tokens, estimated at 4 characters each |
| --- | --- | --- |
| 10 | 4,752 | 1,200 |
| 1,000 | 72,974 | 18,000 |
| 10,000 | 72,974 | 18,000 |

### Write your own extractor

An extractor is any callable like this one. It returns a `NewFact` for each fact in what the user said, and gets all of the user's current facts, so it can replace an older one:

```python
from agent_with_memory import NewFact


def extractor(message, *, previous_reply, current_facts):
    """Knows one thing: where the user lives."""
    if not message.startswith("I live in "):
        return []
    homes = (fact.id for fact in current_facts if fact.text.startswith("I live in "))
    return [NewFact(message, replaces=tuple(homes))]


with_my_own = UserMemoryMiddleware(memory, extractor)
extractor("I live in Oslo.", previous_reply=None, current_facts=[])  # [NewFact(...)]
```

If yours calls a model, tag that call `nostream` (`model.invoke(request, {"tags": ["nostream"]})`), or its answer shows in `stream_mode="messages"`.

## Beside Deep Agents

Pass `UserMemoryMiddleware` in `middleware=` of `create_deep_agent`, with `checkpointer=memory.saver()`. Deep Agents' own `MemoryMiddleware`, which reads files such as `AGENTS.md`, is another thing, and both work. Deep Agents puts ours after its summarization, which was tested, and a subagent with a context of its own does not get it. A subagent that does get it, such as one with `mode="fork"`, is refused with a `ValueError`, because its task is not the user's.

## Find old facts

A user with 20 current facts or fewer has all of them in every request, the last stored or restored first. Nothing is searched then, and no vector is made for the message. Beyond 20, a request gets 20: up to 10 that search finds for the message, and the newest for the rest. So a fact that shares no word with the message can be left out. Search by meaning helps, but search finds 10 at most, so a fact can still be left out.

Search needs indexes, which you create once:

```python
memory.create_indexes()  # waits until they are ready
```

Without them the agent still works, but only the newest facts are recalled, and a warning in the log says so. A new turn is never sent a fact that was just replaced, although the indexes lag a little behind. A turn that goes on after a pause is sent what it was sent before.

A search has 3 seconds in MongoDB for all that it does. If it fails, hangs or loses its connection, the turn goes on with what is left. If all of MongoDB is away, the turn fails. The 3 seconds do not cover an embeddings object of yours, so give that one a timeout of its own.

The second argument of `Memory` decides how search works:

| | Finds | Needs |
| --- | --- | --- |
| `Memory(collection)` | the same words | nothing more |
| `Memory(collection, "voyage-4")` | also the same meaning. MongoDB makes the vectors. | Atlas. On your own MongoDB this is a [preview](https://www.mongodb.com/docs/search/self-managed/current/installation/docker/). It needs a Voyage AI key and the image `mongodb/mongodb-atlas-local:preview`, which this repository does not use. It needs MongoDB 9.0 or newer: on the 8.0.40 image the index never got ready. |
| `Memory(collection, embeddings)` | also the same meaning. Your LangChain embeddings object makes the vectors. | whatever that object needs |

Only facts are searched. The words of a message are in no search index, and no vector is stored for it. So search by meaning makes one vector for each fact when it is stored, and one for each turn that searches. It also means that what your extractor misses is not known in other conversations.

Words are the default because they need no key. For "What can I cook tonight?" to find "Allergic to shellfish", you need one of the other two. The second has not been run yet: without a key we could only check the index and the query that are sent.

An embeddings object gives a vector only to facts that are stored from then on. Older ones are still found by their words. If you change the model later, start a new collection.

Search needs MongoDB 8.0 or newer with MongoDB Search, as in Atlas and in the Docker image used here. It searches by words from 8.0, and by words and meaning together where `$rankFusion` is allowed. Where it is refused, facts are found by words only until your app starts again, and the log says so once. Tried on the images 8.0.40, which refuses it, and 9.0.9, not on Atlas. It creates two search indexes at most, and a free Atlas cluster allows three, and 100 operations a second for all your users together.

## Change memory, and Claude still answers

Newer Claude models refuse a request if anything before their earlier thinking has changed, and memory changes things on purpose. The middleware builds each request so that it stays valid, whatever is recalled, restored or forgotten between turns:

- Earlier turns are sent without their thinking. The current turn keeps its own, unchanged, through tool calls and through a pause for approval.
- At most 40 messages of the history go before the current turn, beginning with one of the user's. A summary by `SummarizationMiddleware` stays. The current turn is always whole, so limit the length of a tool loop yourself.
- After a turn of more than 40 messages, the next request holds of it what the user said and the final reply, without the tool calls between.
- If something that stood before the current turn's thinking changes in the middle of the turn, for example because a summary is made or a fact that it was sent is deleted during a pause, the thinking from before the change is left out. What Claude thinks after it is sent. If such a summary takes in the user's own message, the facts are not sent for the rest of that turn.

What it costs: Claude does not see its reasoning from earlier turns, and little is read from the prompt cache across turns. By Anthropic's [documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), the cache is written only at a breakpoint. Automatic caching, and LangChain's `AnthropicPromptCachingMiddleware`, put it on the last block of a request, and a turn's first request ends after the facts of that turn, which the next request does not hold there. So across turns only the system prompt and the tools are read from the cache, at any length of the conversation. Within a turn each request extends the one before, so the cache works. None of this was measured.

Your part: keep the system prompt and the tools the same within a turn. Between turns they may change, which only costs the cache. Give instructions with `system_prompt`: a `SystemMessage` that you put in the thread is gone when the thread is made again. Do not use middleware that rewrites messages which were already sent, such as `ContextEditingMiddleware`. All this was checked on the requests that `langchain-anthropic` would send, not yet at Claude's API, and no other Claude integration was looked at.

No LangGraph stream mode shows the recalled facts, though a reply may of course repeat one. Callbacks, traces and `astream_events` show what the model is sent, the facts included, and what the extractor is sent and answers, so do not pass those on to a browser as they are.

## See what was recalled

Each user message keeps a receipt of the facts that were sent with it, stored before the model is called:

```python
asked, reply = memory.events("alice", "second")
asked.receipt.search  # "unused" here, all facts were sent. Else which search answered, or "unavailable"
for sent in memory.recalled("alice", asked.id):
    sent.seen  # the fact's id, and its place among the newest and in the search results
    sent.fact  # the fact as it was sent, or None if it has been deleted since
    sent.source  # the message that it came from, or None
```

A fact that was replaced since is read back too. Its text and time are as they were sent, `current` and `changes` as they are now. Of several user messages in one call, only the last holds the receipt.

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

If a fact is wrong, the user can say in their own words what is right:

```python
[home, *_] = memory.current_facts("alice")
corrected = memory.correct("alice", home.id, "I live in Rome, near the station.")
```

No model is asked: the text is the new fact, and it replaces the one that you name, which must be current. `restore` brings an old fact back, `correct` gives it a new wording. The correction is stored as a message of the user that belongs to no conversation, so it is never sent to the model as a message, and `events("alice", None)` lists all of them.

## Forget

Delete removes the fact, the messages it came from and the LangGraph checkpoints that held them. You see every reply that may repeat it, and choose which to keep. [Run the check and see](#check-it-on-your-setup). The database's log and backups keep older copies for a while.

```python
preview = memory.preview("alice", paris.id)  # changes nothing
preview.messages  # what Alice said that goes with the fact
for one in preview.replies:
    print(one.why, "|", [message.text for message in one.asked], "|", one.reply.text)

keep = [one.reply.id for one in preview.replies if one.why == "later"]  # or "all"
forgotten = memory.forget("alice", preview, keep)
forgotten.replies, forgotten.kept  # ids only, so you can log them
```

To delete one message, also one that gave no fact, give `preview` its id, and then `forget` as above. Its facts go with it, and `preview.fact` is None then. What they had replaced is current again, unless a later fact has replaced the deleted one: after Paris, Rome and then Oslo, deleting the message about Rome leaves Paris replaced, now by Oslo. Only a user's own message can be named, and a reply goes with the message that it answered. The id of a correction does what the id of its fact does: the wrong fact goes too, and does not come back.

A reply is listed first if it answered one of these messages ("answers"), then if the fact was sent with its question ("sent"), then if one of the two came before it in its conversation ("later"). `asked` is empty if the question was forgotten earlier. A reply that you keep and that repeats the fact goes to the model again.

With 20 facts or fewer, almost every reply was sent every fact, so the list holds nearly all of them. Offer "keep none" and "keep all" first, and the list to those who want to look. A question whose reply goes stays stored, but it is not sent to the model in its conversation any more, also if the caller sends its whole history: there it is left out, and alone it is refused. So with "keep none" the model loses most of the conversation.

The preview also shows:

- `replaced`: the older facts behind this one, and `others`: more facts from the same messages. They go too.
- `current_again`: facts that one of those that go had replaced, and that nothing has overtaken since.
- `same_text`: other current facts that say the same. They stay, so forget them as well if you want them gone.
- `waiting`: conversations in which a turn waits for approval. That turn ends.

`forget` deletes the facts, messages and replies all at once, or nothing. The checkpoints go right after. From that moment no one reads them, but if the process is killed in between, they stay in the database until the user's next turn or `forget`. A reply that came after the preview goes too, unless `keep` is `"all"`. If more facts or messages would go than you saw, nothing is deleted and a `PreviewChangedError` brings a new `preview`. A reply that you kept can be named for a delete later only if another preview lists it, or goes with `forget_user`.

`memory.forget_user("alice")` deletes everything stored about a user, however much it is. It goes in parts, and turns that still run are refused from the start. If it raises or is killed, call it again: until then `current_facts` and `events` may show what is left, and a document with `leaving: true` tells whose it is. If Alice comes back first, her next turn deletes the rest before it stores anything, and nothing new is lost.

What it costs:

- Every thread of the user is made again from the messages that remain, so the tool calls of earlier turns are gone from the thread. A turn that waits for approval cannot go on, in any of the user's conversations.
- A turn that runs meanwhile raises a `ForgottenError` (this and `PreviewChangedError` are imported from `agent_with_memory`), and its reply is not stored. It asks right before each call of the model and each tool, and again after each. What is on its way already cannot be called back: a request to the model, a running tool, what a subagent does. **Tools that ran before have run**, so see what they did before you send the message again. Middleware that retries a model call or a tool goes before `UserMemoryMiddleware`: whatever after it calls a model by itself, or calls one again, is not checked. And one that turns errors into answers, before it, hides this error until the agent's next model call or tool: a summary that is made in between still sends the old messages to its model. If the reply was stored already and its facts were not, nothing is raised: the reply is kept or deleted like the others, no facts are stored, and the message has `extraction_failed`. A `correct` that meets a `forget` raises the same, and stores nothing. If its fact is deleted already, it raises a `ValueError`.
- What the user says during a `forget` waits for it, and then raises the same error. A call that waits for 5 seconds raises a `TimeoutError`. This can also happen for about a minute after a process was killed at the wrong moment.
- `forget` may take 50 seconds, and raises a `TimeoutError` after that. With a local MongoDB that has 2 GB of memory, 30,000 turns took 5 seconds. From about 40,000 turns on, "keep none" ran out of time, and trying again does not help. Keep more of the replies then: with `keep="all"`, 100,000 turns took 14 seconds.
- `forget_user` has no such limit. It took 18 seconds for 100,000 turns.

What it cannot reach:

- Other messages that say the same. If Alice said it twice and only one of the messages gave the fact, the other one stays, and goes to the model again in its own conversation if its reply stays too. `asked` shows it if its reply is on the list, and you can delete it by its id.
- One checkpoint, if the process of a running turn is killed right after it was written. No one reads it, and the user's next forget deletes it.
- The database's log, its backups, and the files of a search index until MongoDB cleans them up.
- Files that other middleware or tools write. Deep Agents copies old messages of a long conversation to its backend. With the default one they go too; with one on disk or in a store you delete them yourself.
- What has already left: at the model's provider, in your traces and logs, and in the browser. With `LANGSMITH_TRACING` on, each turn's text goes to LangSmith, where no `forget` reaches.
- What the caller sends again. A deleted message is recognised by its id: alone it is refused, and in a longer history it is left out. Without its old id it is a new message. `forget_user` keeps no trace of the user, ids neither: a tab that is still open sends its old history into the new thread and to the model, and a question in it that had no reply is asked and stored again. Have such tabs start over. The tool calls and results in a history that you send are not recognised either.

It works only with `memory.saver()`, and any other checkpointer is refused. So LangGraph's own server, which brings its own, is not supported. Threads that a plain `MongoDBSaver` stored are not read: those conversations go on from Memory's messages. The saver uses the collections `checkpoints` and `checkpoint_writes`, so have one Memory collection in a database. It needs transactions, which Atlas and the Docker image used here have, and a single MongoDB server without a replica set does not.

Memory takes no read or write concern from your address. Its transactions, and the delete of old threads, ask for a majority, so that a failover does not undo a `forget`. The saver reads and writes checkpoints as your client is set, its read preference included, so with `secondaryPreferred` the thread it reads may be a moment old. That was not tried.

`memory.saver(ttl=seconds)` lets checkpoints expire, and a conversation whose thread is gone goes on from the stored messages. **Do not use it with Deep Agents.** MongoDB deletes each checkpoint by its own age, and Deep Agents needs older ones to read a conversation, so a live one loses its beginning and nothing notices.

## Check it on your setup

The promises above depend on your database, its indexes and your setup. Have one turn of your own agent first, so that there is something to look at. Then give the check the module and name of your `Memory`, or of a function without arguments that makes one:

```bash
python -m agent_with_memory.check myapp.memory:memory
```

It imports your module, so whatever that does on import happens. From Python, `check(memory)` from `agent_with_memory.check` prints the same lines and returns the exit code. It leaves signals and logging as they are: after Ctrl-C its users may stay or the process may not exit, and the package logs its errors with their text.

It prints a line for each promise: `PASS`, `FAIL`, or `UNKNOWN` for what it could not find out, such as while an index is still building. It ends with what it did not try and what it cannot see.

| Exit code | Meaning |
| --- | --- |
| 0 | every promise passed |
| 1 | a promise failed |
| 2 | the command was called wrongly, your `Memory` could not be loaded, or your code ended the program |
| 3 | nothing failed, but something is unknown |
| 130, 143 | stopped by Ctrl-C or `SIGTERM`: the turn that ran was ended, and its users are removed if the `cleanup` line says so |

A second signal, Ctrl-C or `SIGTERM`, ends the command at once, and its users stay until a later check.

Only the calls to MongoDB have a time limit. Give your embeddings client a timeout, or one that hangs stops the check for good.

It is not only a read:

- It has a few turns of two users of its own, whose names begin with `agent-with-memory-check-`, and writes a few invented messages. It removes them again, also when you interrupt it. Change streams, backups and the oplog see them. Your embeddings object, if you have one, is called a few times.
- If it is killed, its users stay until a check that runs more than 10 minutes later.
- It finishes the deletes of users whose `forget` or `forget_user` was cut short, because they have asked for them already.
- It uses `memory.saver()`, which makes the two checkpoint collections and their indexes if they are not there. It makes no other index.
- Its turns are not traced to LangSmith, and use a scripted model and extractor: your agent, your model and your extractor are not tried.

## See and export what is stored

```python
memory.conversations("alice")  # their names, the one with the latest message first
memory.failed_extractions("alice")  # messages whose facts were not saved, see below
```

To hand a user everything that is stored about them, read it through the same calls:

```python
from dataclasses import asdict


def export(user):
    facts = {}
    for current in memory.current_facts(user):
        for fact in memory.fact_history(user, current.id):
            facts[fact.id] = asdict(fact)
    conversations = [*memory.conversations(user), None]  # None holds the corrections
    events = [asdict(e) for c in conversations for e in memory.events(user, c)]
    return {"events": events, "facts": list(facts.values())}


exported = export("alice")  # For JSON: json.dumps(exported, default=str)
```

The export leaves out:

- Anything but the text of a message. Tool calls and their results, pictures, files, thinking and the summaries of other middleware are only in the LangGraph threads, which you can read with `agent.get_state`.
- The vectors of facts, the thread key in the user's own document, and the markers of deleted messages, which hold only their ids.
- What Memory needs to order and match turns: `began` and `answers` on messages, `added`, and `current_since` on facts.
- `ever_sent` on messages: the ids of the facts that any try of the message was sent. The receipt holds those of the last.

## When something fails

If a reply fails, the user's message is kept. Send the same message again, or go on with another one:

```python
question = HumanMessage("What can I cook?")
try:
    agent.invoke({"messages": [question]}, memory.config("alice", "fourth"))
except Exception:  # The model timed out, a tool crashed, ...
    agent.invoke({"messages": [question]}, memory.config("alice", "fourth"))
```

The message is stored once, and facts are recalled again for the new attempt. Whatever is left of the failed attempt, such as a tool call without a result, is not sent to the model. The message object got its id in the first call. If you build it again, give it the same id and the same text. If the error came before the message could be stored, only sending it again keeps it. An id that already belongs to something else is refused with a `ValueError`.

Three limits:

- A call that is cancelled before the model is called may leave its message in the thread. It then goes out with the next message.
- If the process is killed while the model is called, the message is stored, and may go out together with the next one.
- If a turn fails, a `HumanMessage` that other middleware added after the last model call, or put in place of the user's own message, may be stored as the user's.

If only saving the facts fails, the user still gets the reply, and the message says so. It says so from the moment it is stored until its facts are, so this list also has the messages of turns that failed, were cancelled or were overtaken while they waited, and of turns that still run or wait. A message that repeats a fact you have since forgotten is listed too if its facts are missing, and extracting it stores the fact again. Try them again on their own, and leave the recent ones, which a turn may still be working on: extracting such a one as well costs a second call:

```python
for event in memory.failed_extractions("alice"):
    try:
        remembering.extract("alice", event.id)
    except Exception as error:  # It stays in the list, and the others go on.
        print(event.id, type(error).__name__)
```

`extract` raises if it fails again. A message that the model refused stays in `failed_extractions`, and asking again costs again and most likely ends the same, so a job that runs often should remember those that raised `ModelRefusalError` (from `langchain_core.exceptions`) and skip them. It replaces whatever an earlier attempt stored for that message. A fact that was said later, or that the user restored later, is not replaced. If one of the message's own facts was replaced or restored since, nothing changes.

A user's message without a reply has `event.answered_by` set to `None`. If the reply was forgotten, its id stays there, and the message is answered already: it is not asked again, and sent alone it is refused with a `ValueError`. To ask it again, send it with a new id. The LangGraph thread is only a cache of these events: if you delete it, if memory fails before a turn begins, or if two turns ran at once, the conversation goes on from the turns that have a reply, as plain text without tool calls. So show a user their history from `memory.events`, not from the thread. Anything else you put in the thread yourself is gone then, so give the agent its instructions with `system_prompt`, not with a `SystemMessage` in the thread.

## When a user does not wait

A second message may come while the first is still being answered, on the same server or on another. Nothing is locked, and the first turn is not cancelled. Both get an answer and both are stored. The next request holds both, in the order in which the turns began: "Book Paris", then "No, Rome" ends with Rome, whichever answer came last.

If a tool call waits for approval and the user has said something since, the tool does not run. Always answer by the id of what waits:

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command


def book(city: str) -> str:
    """Book a trip."""
    return f"{city} is booked."


agent = create_agent(
    model,
    tools=[book],
    middleware=[remembering, HumanInTheLoopMiddleware({"book": True})],
    checkpointer=memory.saver(),
)
trip = memory.config("alice", "trip")
result = agent.invoke({"messages": [HumanMessage("Book Paris.")]}, trip, version="v2")
[waiting] = result.interrupts  # Show it to the user, and keep `waiting.id` with it.

approval = {"decisions": [{"type": "approve"}]}
agent.invoke(Command(resume={waiting.id: approval}), trip)
```

- **Without an id, an approval can book the wrong thing.** LangGraph gives such an answer to the newest turn. If two turns wait, it approves the newer tool, whichever one the user saw.
- **Take the button away as soon as it is clicked.** LangGraph runs the tool again if a second click comes while it still runs, with or without an id.
- **Take it away as soon as a newer message is sent, too.** The older tool never runs then, but a late answer may do harm to the newer turn. If that turn still runs or has failed, LangGraph runs it again, with or without an id, and a tool that it runs at that moment runs twice.
- In all other cases an answer that is too late raises a `ValueError`, or LangGraph ignores it without an error, because it names an id that waits no more.
- A turn that waits leaves the conversation when a newer message is sent, with all that its tools have done. If it had booked Paris and waited to book a hotel, the agent does not know about Paris any more, and may book it again. Reject what waits first, and the turn gets its reply and stays.
- A message that is refused, for example because its id is taken, ends a turn that waits too.

What it costs:

- Each turn counts the replies of its conversation, in an index that `create_indexes` makes. This took 3 ms for 5,000 replies.
- After two turns at once, the next one makes the LangGraph thread again from the stored messages. The tool calls of earlier turns are gone from it, and a summary that `SummarizationMiddleware` had made is made again.

What it does not do:

- The second turn is not told that the first is still running. The model may be sent "No, Rome" without "Book Paris".
- A tool that needs no approval still runs in the first turn.
- If the later message's facts are saved first, "I live in Paris" cannot replace "I live in Rome", but both are current then, each with its date.
- A conversation has no branches. A call with the config of an earlier checkpoint is refused with a `ValueError`, whether it brings a new message, to edit an older one for example, or a second approval. Nothing of it is stored. Call without the checkpoint id, or in a new conversation. You can still read earlier checkpoints.

## Develop

See [CLAUDE.md](CLAUDE.md) for the commands, the modules and the rules the tests hold.
