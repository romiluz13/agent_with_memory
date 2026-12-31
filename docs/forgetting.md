# Forgetting

`memory.forget` deletes a fact, the messages it came from and the LangGraph checkpoints that held them. You see first what goes. You choose which replies stay. It does not reach the database's log, backups or anything that already left your database. The [full list](#what-forgetting-does-not-reach) is below.

The code on this page goes on from the agent of the [README](../README.md#use-it).

## Forget a fact or a message

Call `preview` first. It changes nothing. It takes the id of a fact, or the id of a message of the user. Then give the preview to `forget`.

```python
agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("bob", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("bob", "second"))

[fact] = memory.current_facts("bob")
preview = memory.preview("bob", fact.id)  # changes nothing
preview.messages  # what the user said that goes with the fact
for one in preview.replies:
    print(one.why, "|", [message.text for message in one.asked], "|", one.reply.text)

keep = [one.reply.id for one in preview.replies if one.why == "later"]  # or (), or "all"
forgotten = memory.forget("bob", preview, keep)
forgotten.replies, forgotten.kept  # ids only, so you can log them
```

The preview also shows these:

- `replaced`: the older facts behind this one. They go too.
- `others`: more facts from the same messages. They go too.
- `current_again`: facts that one of the deleted facts had replaced. They are current again.
- `same_text`: other current facts that say the same. They stay. Forget them too if you want them gone.
- `waiting`: conversations in which a turn waits for approval. That turn ends.
- `similar`: only with [past messages](recall-and-search.md#past-messages) on. Up to ten other messages of the user that search finds for what goes, which may say the same. Search reads at most 1,000 characters of what goes, and finds only messages with a reply from a turn that had past messages on. With search by meaning it can list unrelated ones. `similar_search` says how the search went, so that none found can be told from none searched. With search by meaning, `preview` sends the text that would go to whoever makes your vectors, to make one for this search. Nothing here is deleted by itself: `preview` each one that you want gone.

`forget` deletes the facts, messages and replies all at once, or nothing. The old checkpoints go right after, and from that moment nobody reads them. If more facts or messages would go than the preview showed, nothing is deleted. You get a `PreviewChangedError`, which holds a new preview. A reply that arrived after the preview also goes, unless `keep` is `"all"`.

To delete one message, also one that gave no fact, give `preview` its id. Its facts go with it, and `preview.fact` is then `None`. What those facts had replaced is current again. There is one exception: a later fact may have replaced the deleted one. Take Paris, then Rome, then Oslo. If you delete the message about Rome, Paris stays replaced, now by Oslo. Only a message of the user can be named. A reply goes with the message that it answered. The id of a [correction](recall-and-search.md#when-a-fact-changes) does what the id of its fact does, so the wrong fact does not come back.

## Which replies to keep

A reply may repeat a fact in other words. `preview.replies` lists the replies that the fact or its message could have shaped. It does not find a reply that came only from another message saying the same. You choose which of them stay.

`why` says why a reply is on the list:

- `"answers"`: it answered one of the messages that go.
- `"sent"`: the fact, or a deleted past message, was sent with its question, or the reply was told it.
- `"later"`: one of the two came before it in its conversation, by when the turn began or by when it was said. Turns that ran at the same time are listed by either.

`asked` is empty if the question was forgotten earlier. A reply that you keep and that repeats the fact goes to the model again.

A reply keeps what its questions were sent, so it is listed also after the question was forgotten. `forget` gives this to the replies of a question before it deletes the question, also to replies that 2.0 stored. One exception: if version 2.0 forgot the question and you kept the reply, nothing says what it was sent. It is not listed as `"sent"`, only as `"later"` if its own conversation gives a reason. With 20 facts or fewer, almost every reply was sent every fact. So the list holds nearly all replies. Offer "keep none" and "keep all" first, and the list to people who want to look.

A question whose reply goes stays stored. It is not sent to the model in its conversation any more, and not recalled as a past message. If the caller sends the whole history, the question is left out, and sent alone it is refused. So with "keep none" the model loses most of the conversation.

You can name a reply that you kept for a later delete only if another preview lists it, or with `forget_user`.

## See and export what is stored

To give a user everything that is stored about them, read it through the public calls. `memory.conversations` names their conversations, with the latest first. `memory.failed_extractions` lists messages whose facts were not saved.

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


exported = export("bob")  # For JSON: json.dumps(exported, default=str)
```

The export leaves out these:

- Anything but the text of a message. Tool calls and their results, pictures, files, thinking and the summaries of other middleware are only in the LangGraph threads. You can read those with `agent.get_state`.
- The vectors, and `statement` on messages, which is the copy of at most 500 characters that search reads with past messages on.
- The thread key and the time of the last forget in the user's own document, and the markers of deleted messages, which hold only their ids.
- What Memory needs to order and match turns: `began` and `answers` on messages, `added`, `extraction_tries`, and `current_since` on facts.
- `ever_sent` on messages and replies: the ids of the facts and past messages that any try was sent. The receipt holds those of the last try.

## Forget everything about a user

`memory.forget_user(user)` deletes everything stored about a user, however much that is. It works in parts.

```python
memory.forget_user("bob")
```

Turns that still run are refused from the start. If the call raises or is killed, call it again. Until then `current_facts` and `events` may show what is left. A document with `leaving: true` tells whose it is. If the user comes back first, their next turn deletes the rest before it stores anything, and nothing new is lost.

## What it costs

A forget changes more than the deleted text. All of the user's conversations are affected.

- Every thread of the user is made again from the messages that remain. The tool calls of earlier turns are gone from the thread.
- A turn that waits for approval cannot go on, in any of the user's conversations.
- What the user says during a `forget` waits for it, and then raises a `ForgottenError`. A call that waits for 5 seconds raises a `TimeoutError`. That can also happen for about a minute after a process was killed at the wrong moment.
- `forget` may take 50 seconds, and raises a `TimeoutError` after that. In an earlier build, on a local MongoDB with 2 GB of memory, 30,000 turns took 5 seconds. From about 40,000 turns, "keep none" ran out of time, and trying again did not help. With `keep="all"`, 100,000 turns took 14 seconds.
- `forget_user` has no such limit. In the same build it took 18 seconds for 100,000 turns.

## A turn that runs during a forget

The turn raises a `ForgottenError` and its reply is not stored. `ForgottenError` and `PreviewChangedError` are imported from `agent_with_memory`.

The turn asks right before each call of the model and of a tool, and again after each. What is already on its way cannot be called back: a request to the model, a running tool, what a subagent does. **Tools that ran before have run.** Look at what they did before you send the message again.

- Put middleware that retries a model call or a tool before `UserMemoryMiddleware`. Middleware after it that calls a model by itself, or calls one again, is not checked.
- Middleware before it that turns errors into answers hides this error until the next model call or tool. A summary that is made in between still sends the old messages to its model.
- If the reply was stored already and its facts were not, nothing is raised. The reply is kept or deleted like the others, no facts are stored, and the message has `extraction_failed`.
- A `correct` that meets a `forget` raises the same error and stores nothing. If its fact is deleted already, it raises a `ValueError`.

## What forgetting does not reach

Forget deletes the documents that your application reads. Copies elsewhere stay.

- The database's log and its backups, and the files of a search index until MongoDB cleans them.
- What already left: the model and embedding providers, your traces and logs, and the browser. With `LANGSMITH_TRACING` on, the text of each turn goes to LangSmith, where no forget reaches.
- Files that other middleware or tools write. Deep Agents copies old messages of a long conversation to its backend. With the default backend they go too. With a backend on disk or in a store, you delete them yourself.
- Other messages that say the same. Suppose the user said it twice and only one message gave the fact. The other one stays. It goes to the model again in its conversation if its reply stays, and with past messages on also in other conversations. `asked` shows it if its reply is on the list, and you can delete it by its id.
- A fact that your extractor took from what a reply said. Suppose a reply repeats what you then forget, and the user had answered "Yes, that one." An extractor that reads the previous reply, as `ModelExtractor` does, can have saved that as a fact of the answer. It stays, and goes to the model again. `preview` does not list it, unless it says the very same as a fact that goes. The reply can be in any conversation, because facts and past messages are recalled in all of them. `current_facts` shows such a fact, and you can forget it by its id.
- One checkpoint, if the process of a running turn is killed right after it was written. Nobody reads it, and the user's next forget deletes it.
- Threads that a plain `MongoDBSaver` or another checkpointer stored. Memory does not read them.
- What the caller sends again. A deleted message is known by its id. Sent alone it is refused. In a longer history it is left out. Without its old id it is a new message. The tool calls and results in a history that you send are not recognised either.
- After `forget_user`, no id of the user is kept. A tab that is still open sends its old history into the new thread and to the model. A question in it that had no reply is asked and stored again. Make such tabs start over.

If the process is killed or MongoDB is lost between the delete and the removal of the old checkpoints, they stay in the database. Nobody reads them. The user's next turn or `forget` removes them.

## The database it needs

`forget` needs `memory.saver()`, and any other checkpointer is refused. So LangGraph's own server, which brings its own, does not work. The saver uses the collections `checkpoints` and `checkpoint_writes`, so keep one Memory collection in a database. With two, a forget in one also deletes the user's threads of the other, and turns there that wait for approval end. It needs transactions. Atlas and the Docker image of this repository have them. A single MongoDB server without a replica set does not.

Memory takes no read or write concern from your connection string. Its transactions, and the delete of old threads, ask for a majority, so a failover does not undo a forget. The saver reads and writes checkpoints as your client is set, its read preference included. With `secondaryPreferred`, the thread it reads may be a moment old. That was not tried.

`memory.saver(ttl=seconds)` lets checkpoints expire. A conversation whose thread is gone goes on from the stored messages. **Do not use it with Deep Agents.** MongoDB deletes each checkpoint by its own age, and Deep Agents needs older ones to read a conversation. A live conversation loses its beginning, and nothing notices.

## Check it on your setup

The check runs a few turns of users of its own on your database, and says `PASS`, `FAIL` or `UNKNOWN` for each promise. Have one turn of your own agent first, so that there is something to look at. Then give the check the module and name of your `Memory`, or of a function without arguments that makes one:

```bash
python -m agent_with_memory.check myapp.memory:memory
```

It imports your module, so whatever that does on import happens. From Python, `check(memory)` from `agent_with_memory.check` prints the same lines and returns the exit code. That form leaves signals and logging as they are: after Ctrl-C its users may stay or the process may not exit, and the package logs its errors with their text.

| Exit code | Meaning |
| --- | --- |
| 0 | every promise passed |
| 1 | a promise failed |
| 2 | the command was called wrongly, your `Memory` could not be loaded, or your code ended the program |
| 3 | nothing failed, but something is unknown |
| 130, 143 | stopped by Ctrl-C or `SIGTERM`. The turn that ran was ended. Its users are removed if the `cleanup` line says so |

A second signal ends the command at once, and its users stay until a later check.

It is not only a read:

- It writes a few invented messages for two users of its own, whose names begin with `agent-with-memory-check-`. It removes them again, also when you interrupt it. Change streams, backups and the oplog see them. Your embeddings object, if you have one, is called a few times.
- If it is killed, its users stay until a check that runs more than 10 minutes later.
- It finishes the deletes of users whose `forget` or `forget_user` was cut short, because they asked for them already.
- It uses `memory.saver()`, which makes the two checkpoint collections and their indexes if they are not there. It makes no other index.
- Its turns are not traced to LangSmith. They use a scripted model and extractor, so your agent, model and extractor are not tried.
- It does not try [past messages](recall-and-search.md#past-messages): not their recall, and not whether a forget reaches a reply that was told one.

Only the calls to MongoDB have a time limit. Give your embeddings client a timeout, or one that hangs stops the check for good.
