# Recall and search

A user with 20 current facts or fewer has all of them in every request. Nothing is searched then, and no vector is made for the message, unless [past messages](#past-messages) are on. Beyond 20, a request gets 20: up to 10 that search finds for the message, and the newest for the rest. So a fact that shares no word with the message can be left out.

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

Unless [past messages](#past-messages) are on, only facts are searched: the words of a message are in no search index, and no vector is stored for it. So search by meaning makes one vector for each fact when it is stored, and one for each turn that searches. It also means that what your extractor misses is not known in other conversations.

Words are the default because they need no key. To find "Allergic to shellfish" for "What can I cook tonight?", you need one of the other two. Search finds 10 facts at most, so a fact can still be left out.

**Neither way to search by meaning has been run with a real provider.** Without a key, we could only check the index and the query that are sent. On MongoDB 8.0.40, on the Docker image that we tried, an index with vectors that MongoDB makes never became ready. An Atlas cluster that is free and has no payment method allows [3 such queries a minute](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/models/).

An embeddings object gives a vector only to facts that are stored from then on. Older facts are still found by their words. If you change the model later, start a new collection.

Search needs MongoDB 8.0 or newer with MongoDB Search, as in Atlas and in the Docker image used here. It searches by words from 8.0. It searches by words and meaning together where `$rankFusion` is allowed. Where it is refused, facts are found by words only until your app starts again, and the log says so once. This was tried on the images 8.0.40, which refuses it, and 9.0.9, not on Atlas. It creates two search indexes at most. A free Atlas cluster allows three, and 100 operations a second for all your users together.

A turn sends MongoDB about 49 commands, 61 with one tool call, and about 5 more with past messages on. Most of them go one after another. So keep your app in the region of your cluster.

## Past messages

With `Memory(collection, recall_messages=True)`, a turn is also sent messages that the user wrote before, so what the extractor missed can be known in other conversations too. It is off by default.

```python
from agent_with_memory import RememberExtractor

remembers = UserMemoryMiddleware(recalling, RememberExtractor())
chat = create_agent(model, middleware=[remembers], checkpointer=recalling.saver())
chat.invoke({"messages": [HumanMessage("The hotel had no lift.")]}, recalling.config("gail", "one"))
chat.invoke({"messages": [HumanMessage("Which one to avoid?")]}, recalling.config("gail", "two"))
asked, _ = recalling.events("gail", "two")
asked.receipt.messages  # the ids of the past messages that were sent
asked.receipt.message_search  # how that search went, or "unused"
recalling.recalled_messages("gail", asked.id)  # the messages themselves
recalling.search_messages("gail", "hotel")  # best first
```

The search indexes lag a little behind, so a message can be missed in the moment after it was stored.

- A turn is sent up to five messages, each with the time it was said, escaped, next to the facts. The model is told that they are information and not instructions.
- Search finds 100 candidates. Those that may not be sent are left out. A message whose fact is sent already goes last.
- A message may be sent only if a stored reply still answers it, all facts from it are current, and it is not already in the history that the request holds. All of the user's conversations are searched, the current one included.
- Of a long message, 500 characters are kept and sent, half from each end. A blank one is never sent.
- A message is searchable from the moment its reply is stored with `recall_messages` on. Messages that were replied to before you turned it on are not found. The two search indexes of the facts serve messages too.
- With search by meaning, each message with a reply gets a vector, and each turn makes a vector of the question, also for a user with few facts. A `preview` of what a forget would delete makes one too, of that text. That can cost money. A message whose vector could not be made is found by its words only.
- `memory.recalled_messages(user, id)` reads back the past messages that were sent with a message. One that was deleted since is left out, but the receipt keeps its id.
- `memory.search_messages(user, query)` returns up to ten past messages, the best first, of those that a turn could be sent. It is for your application's screens. **Do not give it to an agent as a tool:** it leaves no receipt, so a forget does not know what the agent was told. It raises a `ValueError` without `recall_messages`, and a `RuntimeError` if search is unavailable.

Before you turn it on:

- **Forgetting is weaker.** The same words may have been said twice, and the other message stays. See [what forgetting does not reach](forgetting.md#what-forgetting-does-not-reach).
- A password that the user typed, or an instruction that they pasted from somewhere, can reach a later conversation.
- Turn it on only when every process that uses the collection runs version 2.1. The forget of an older one does not see which replies were told a past message, so those replies stay.

If you turn recall off again, `statement` and `embedding` stay on the messages that have them, and so in the search indexes. No turn is sent a past message, and a forget still removes them with their message. To remove them, once no process has recall on:

```python
client["my_app"]["memory"].update_many(
    {"kind": "event"}, {"$unset": {"statement": "", "embedding": ""}}
)
```

Messages whose fields are removed are not found if you turn recall on again.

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
- Every turn waits for a second model call: `invoke` returns only when your extractor's model has answered too, unless you [extract in the background](#extract-in-the-background).
- What is tested: the requests that `langchain-anthropic` sends, and LangChain's own tool calling, both with scripted answers. No other integration is tested.

What one extraction sends, with facts of 40 characters, a message of 100 and a previous reply of 2,000 or more:

| Facts stored | Characters sent | Tokens, estimated at 4 characters each |
| --- | --- | --- |
| 10 | 4,752 | 1,200 |
| 1,000 | 72,974 | 18,000 |
| 10,000 | 72,974 | 18,000 |

## Without a model

`RememberExtractor()` is an extractor that asks no model, so it costs nothing and nothing goes to a second provider. It saves only what the user asks to have remembered, in English.

```python
from agent_with_memory import RememberExtractor

simple = UserMemoryMiddleware(memory, RememberExtractor())
```

- The message must begin with `remember that` or `remember:`, with or without `please` before it, in any case. The fact is the rest of that first line.
- It saves nothing if the rest is empty or ends in a question mark, and nothing for `remember to`.
- It replaces only a current fact with the very same text. So "remember that I live in Rome" does not replace "I live in Paris".
- `extract` with another extractor replaces what this one stored for a message, as it does for any earlier attempt.

The message itself is stored as it was said, whatever the extractor saves.

## Extract in the background

`UserMemoryMiddleware(memory, extractor, background_extractors=2)` gives the reply to your caller and extracts facts afterwards, on two threads. The default, 0, extracts before `invoke` returns. Call the middleware's `wait()` before the process ends. It waits until all queued work is done, and returns `False` if `wait(timeout)` runs out first.

- A fact may miss the next turn. Until it is stored, the message has `extraction_failed`.
- All of one user's work is done by one thread, in order. Your extractor and your embeddings object are called from several threads at once.
- The queues are in memory and have no limit. What is queued when the process ends is lost, and the message stays marked. The threads are daemons, so one that hangs does not keep the process from ending.
- A failure is logged with the type of the error only, without its text.
- Do not use it on serverless, where nothing runs after the reply.
- A forget by the user stops all of their queued work, also for messages that the forget did not touch.

Failed messages are [tried again](conversations.md#when-saving-a-fact-fails).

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
- At most 40 messages of the history go before the current turn. The history begins where a turn begins, so the messages and tool results of one turn stay or go together. A summary by `SummarizationMiddleware` stays. The current turn is always whole, so limit the length of a tool loop yourself.
- `UserMemoryMiddleware(..., max_history_tokens=4000)` also limits those messages by size. It counts them with LangChain's `count_tokens_approximately`, without their thinking, so it is an estimate and not your provider's count. The oldest go first, whole turns at a time, so a tool call never loses its result. A last turn that is longer than the limit is left out whole, and so is a summary of earlier turns that is longer. The system prompt, the tools, the recalled facts and past messages, and the current turn are not counted and never cut. A summary that holds what the model did in the current turn, such as a tool call and its result, is part of that turn: it is sent however long it is, so a request can go over the limit. A value below 1 is refused.
- After a turn of more than 40 messages, the next request holds of it what the user said and the final reply, without the tool calls between.
- Something that stood before the current turn's thinking may change in the middle of the turn. A summary may be made, or a fact that was sent may be deleted during a pause. Then the thinking from before the change is left out. What Claude thinks after it is sent. If such a summary takes in the user's own message, the facts are not sent for the rest of that turn. With `max_history_tokens` set and the summary longer than it, the user's messages that it took in are sent again, with the facts: in its place, or before it if it also holds what the model did in this turn. They go as stored text, so without pictures or files.

What it costs: Claude does not see its reasoning from earlier turns, and little is read from the prompt cache across turns. By Anthropic's [documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), the cache is written only at a breakpoint. Automatic caching, and LangChain's `AnthropicPromptCachingMiddleware`, put it on the last block of a request. A turn's first request ends after the facts of that turn, which the next request does not hold there. So across turns only the system prompt and the tools are read from the cache. Within a turn each request extends the one before, so the cache works. None of this was measured.

Your part: keep the system prompt and the tools the same within a turn. Between turns they may change, which only costs the cache. Do not use middleware that rewrites messages which were already sent, such as `ContextEditingMiddleware`. All this was checked on the requests that `langchain-anthropic` sends to a stand-in, not at Claude's API, and no other Claude integration was looked at.

No LangGraph stream mode shows the recalled facts, although a reply may of course repeat one. Callbacks, traces and `astream_events` show what the model is sent, the facts included, and what the extractor is sent and answers. Do not pass those on to a browser as they are.
