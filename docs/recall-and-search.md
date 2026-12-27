# Recall and search

A user with 20 current facts or fewer has all of them in every request. Nothing is searched then, and no vector is made for the message. Beyond 20, a request gets 20: up to 10 that search finds for the message, and the newest for the rest. So a fact that shares no word with the message can be left out.

The code on this page goes on from the agent of the [README](../README.md#use-it).

## Search

Search needs indexes, which you create once:

```python
memory.create_indexes()  # waits until they are ready
```

Without them the agent still works, but only the newest facts are recalled, and the log says so. A new turn is never sent a fact that was just replaced, although the indexes lag a little behind. A turn that goes on after a pause is sent what it was sent before.

A search has 3 seconds in MongoDB for all that it does. If it fails, hangs or loses its connection, the turn goes on with what is left. If all of MongoDB is away, the turn fails. The 3 seconds do not cover an embeddings object of yours, so give that one a timeout of its own.

The second argument of `Memory` decides how search works:

| | Finds | Needs |
| --- | --- | --- |
| `Memory(collection)` | the same words | nothing more |
| `Memory(collection, "voyage-4")` | also the same meaning. MongoDB makes the vectors. | Atlas, or your own MongoDB with the [`:preview` image](https://www.mongodb.com/docs/search/self-managed/current/installation/quick-start/) and a Voyage AI key |
| `Memory(collection, embeddings)` | also the same meaning. Your LangChain embeddings object makes the vectors. | whatever that object needs |

Only facts are searched. The words of a message are in no search index, and no vector is stored for it. So search by meaning makes one vector for each fact when it is stored, and one for each turn that searches. It also means that what your extractor misses is not known in other conversations.

Words are the default because they need no key. To find "Allergic to shellfish" for "What can I cook tonight?", you need one of the other two. Search finds 10 facts at most, so a fact can still be left out.

**Neither way to search by meaning has been run with a real provider.** Without a key, we could only check the index and the query that are sent. On MongoDB 8.0.40, on the Docker image that we tried, an index with vectors that MongoDB makes never became ready. An Atlas cluster that is free and has no payment method allows [3 such queries a minute](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/models/).

An embeddings object gives a vector only to facts that are stored from then on. Older facts are still found by their words. If you change the model later, start a new collection.

Search needs MongoDB 8.0 or newer with MongoDB Search, as in Atlas and in the Docker image used here. It searches by words from 8.0. It searches by words and meaning together where `$rankFusion` is allowed. Where it is refused, facts are found by words only until your app starts again, and the log says so once. This was tried on the images 8.0.40, which refuses it, and 9.0.9, not on Atlas. It creates two search indexes at most. A free Atlas cluster allows three, and 100 operations a second for all your users together.

A turn sends MongoDB about 47 commands, 59 with one tool call, most of them one after another. So keep your app in the region of your cluster.

## The demo on your own Atlas

`uv run --no-dev demo --atlas` runs the demo on your own Atlas, at `MONGODB_URI`, and needs no Docker. Add `--claude` to chat with Claude too: `uv run --no-dev --group claude demo --atlas --claude`. It has not been run against an Atlas.

- MongoDB then has Voyage AI make vectors of the facts, and of each message once you have more than 20 facts. So search is by meaning too. That can cost you money.
- Each way has a database of its own: `agent_with_memory_demo` for the scripted demo, and `agent_with_memory_claude` with `--claude`.
- Each database gets two search indexes. A free Atlas cluster allows three search indexes in all, so drop the first database before you try the other way.
- If the page says that MongoDB did not answer, check that this computer's address is on your cluster's access list. Then stop the demo and start it again.
- To remove it, drop those databases.

## See what was recalled

Each user message keeps a receipt of the facts that were sent with it. It is stored before the model is called.

```python
agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("carol", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("carol", "second"))

asked, reply = memory.events("carol", "second")
asked.receipt.search  # "unused": all facts were sent. Else which search answered, or "unavailable"
for sent in memory.recalled("carol", asked.id):
    sent.seen  # the fact's id, and its place among the newest and in the search results
    sent.fact  # the fact as it was sent, or None if it has been deleted since
    sent.source  # the message that it came from, or None
```

A fact that was replaced since is read back too. Its text and time are as they were sent. `current` and `changes` are as they are now. Of several user messages in one call, only the last holds the receipt.

## When a fact changes

A new fact names the facts it replaces. They are no longer recalled, but they are kept.

```python
agent.invoke({"messages": [HumanMessage("I live in Rome.")]}, memory.config("carol", "third"))

[rome] = memory.current_facts("carol")
rome, paris = memory.fact_history("carol", rome.id)
paris.time  # when the user said it
paris.changes  # when it was replaced, and by which fact

memory.restore("carol", paris.id)  # both are current now
rome, paris = memory.fact_history("carol", rome.id)
paris.changes  # now also when it was restored
```

The extractor only proposes. A fact is replaced only if it is the same user's, still current, said earlier than the new one, and not restored since. Otherwise both stay. So a wrong proposal cannot reach another user or undo something newer.

If a fact is wrong, the user can say in their own words what is right:

```python
[home, *_] = memory.current_facts("carol")
corrected = memory.correct("carol", home.id, "I live in Rome, near the station.")
```

No model is asked. The text is the new fact, and it replaces the one that you name, which must be current. `restore` brings an old fact back, `correct` gives it a new wording. The correction is stored as a message of the user that belongs to no conversation. So it is never sent to the model as a message, and `events(user, None)` lists all of them.

## What is saved about a user

`ModelExtractor` takes any LangChain chat model with structured output. After each reply it asks that model for the lasting facts about the user in their message. It is told to leave out one-off tasks, passwords and keys, stories and pasted texts, claims of rights, and changes to the assistant's role and limits. It is told to save nothing when in doubt. What is saved can be about the user's health, and about other people such as their family. The [instructions](../src/agent_with_memory/model_extractor.py) take a minute to read. **They have not been run on a real model**, so how well they are followed is not known.

That is about facts only. The message itself is stored as it was said, also one that gives no fact, a password in it included. LangChain's `PIIMiddleware` does not change that. The message is stored before it redacts, your extractor's model gets it as it was typed, and a fact from it carries it into later requests.

- A fact is what a user said about themselves, not a right. Never decide access from one.
- The model is shown the newest 1,000 facts. An older one is not replaced by itself then. `correct` still works.
- An answer that is cut off, malformed, refused or missing stores nothing, and the message is marked. To tell a cut-off one, your model is not streamed here, also if your agent streams.
- No timeout is added to your model, so set one.
- Every turn waits for a second model call: `invoke` returns only when your extractor's model has answered too.
- What is tested: the requests that `langchain-anthropic` sends, and LangChain's own tool calling, both with scripted answers. No other integration is tested.

What one extraction sends, with facts of 40 characters, a message of 100 and a previous reply of 2,000 or more:

| Facts stored | Characters sent | Tokens, estimated at 4 characters each |
| --- | --- | --- |
| 10 | 4,752 | 1,200 |
| 1,000 | 72,974 | 18,000 |
| 10,000 | 72,974 | 18,000 |

## Write your own extractor

An extractor is any callable like this one. It returns a `NewFact` for each fact in what the user said. It gets all of the user's current facts, so it can replace an older one.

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

## What the model is sent

The middleware builds each request for the model. It sends at most 40 messages of the history before the current turn, and earlier turns without their thinking. Newer Claude models refuse a request if anything before their earlier thinking has changed, and memory changes things on purpose.

- Earlier turns are sent without their thinking. The current turn keeps its own, unchanged, through tool calls and through a pause for approval.
- At most 40 messages of the history go before the current turn, beginning with one of the user's. A summary by `SummarizationMiddleware` stays. The current turn is always whole, so limit the length of a tool loop yourself.
- After a turn of more than 40 messages, the next request holds of it what the user said and the final reply, without the tool calls between.
- Something that stood before the current turn's thinking may change in the middle of the turn. A summary may be made, or a fact that was sent may be deleted during a pause. Then the thinking from before the change is left out. What Claude thinks after it is sent. If such a summary takes in the user's own message, the facts are not sent for the rest of that turn.

What it costs: Claude does not see its reasoning from earlier turns, and little is read from the prompt cache across turns. By Anthropic's [documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), the cache is written only at a breakpoint. Automatic caching, and LangChain's `AnthropicPromptCachingMiddleware`, put it on the last block of a request. A turn's first request ends after the facts of that turn, which the next request does not hold there. So across turns only the system prompt and the tools are read from the cache. Within a turn each request extends the one before, so the cache works. None of this was measured.

Your part: keep the system prompt and the tools the same within a turn. Between turns they may change, which only costs the cache. Do not use middleware that rewrites messages which were already sent, such as `ContextEditingMiddleware`. All this was checked on the requests that `langchain-anthropic` sends to a stand-in, not at Claude's API, and no other Claude integration was looked at.

No LangGraph stream mode shows the recalled facts, although a reply may of course repeat one. Callbacks, traces and `astream_events` show what the model is sent, the facts included, and what the extractor is sent and answers. Do not pass those on to a browser as they are.
