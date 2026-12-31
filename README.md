# agent_with_memory

Agent memory your users can see, fix and delete.

For LangChain agents, on MongoDB. Delete removes the fact, the messages it came from and the LangGraph checkpoints that held them. You see the replies that this fact or its message could have shaped, and choose which to keep. MongoDB's log and backups keep older copies for a while. [Run the check and see.](#check-it-on-your-setup)

[See it first](#see-it-first), with one command and no API key, or [add it to your agent](#use-it).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/romiluz13/agent_with_memory/v2.1.0/docs/demo/still.png">
  <img src="https://raw.githubusercontent.com/romiluz13/agent_with_memory/v2.1.0/docs/demo/demo.gif" width="900" alt="The demo. A fact is saved, used, corrected and forgotten. The count of database documents that hold it falls from 15 to 0. The replies are scripted.">
</picture>

## See it first

With Docker, [uv](https://docs.astral.sh/uv/) and no API key:

```bash
git clone https://github.com/romiluz13/agent_with_memory && cd agent_with_memory
uv run --no-dev demo
```

Open the printed address. **The replies and what counts as a fact are scripted; storing, recalling, correcting and deleting are real.** The first start downloads MongoDB's image, about 620 MB (2.1 GB on disk). To remove the demo, stop it, run these and delete the folder:

```bash
docker compose -p agent-with-memory-demo down -v
docker image rm mongodb/mongodb-atlas-local:9.0.9
```

To chat with Claude there, set `ANTHROPIC_API_KEY` and run `uv run --no-dev --group claude demo --claude`. It costs money and sends what you type to Anthropic, with no proxy and no other address from your environment. See [the demo on your own Atlas](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/recall-and-search.md#the-demo-on-your-own-atlas).

This library is for [LangChain](https://docs.langchain.com/oss/python/langchain/agents) agents. The facts from what a user says in one conversation are known in their next one, and to nobody else. When saving or search fails, you can see it.

It has been tried on Linux only. It replaces version 1 (tag `v1`); no code or data carries over.

**No request has been sent to Claude or Voyage AI yet. The requests are checked against Anthropic's published rules, at a stand-in server.**

## When not to use this

- Your agent runs on LangGraph's own server, or keeps another checkpointer.
- You have no replica set of MongoDB 8.0 or newer with Search, such as Atlas or the `mongodb-atlas-local` image.
- You use TypeScript, or Python older than 3.12.
- Nothing tells you who the user is, or your app only ever has one conversation.
- Memory would decide who may do what.
- A second model call for each message is too slow or too expensive, and [`RememberExtractor`](#what-is-saved) saves too little.
- Your app is far from its database. A turn sends MongoDB about 49 commands, and 61 with one tool call, about 30 ms on one computer without the model.

LangGraph's MongoDBStore keeps the latest value of a key. We need the history of a fact, search by words and meaning together, and deletion with the messages behind it.

LangGraph alone can also remove a message from all checkpoints: read the messages that stay, call `delete_thread`, and write them back with `update_state`. This library finds what goes in all of a user's conversations, and shows it first. [Its forget has a price](#forgetting-has-limits). See [what an ordinary delete leaves behind](https://romiluz13.github.io/agent_with_memory/).

## Use it

Install from this address, not from PyPI: the name there is not ours. `uv add` writes only the bare name into `dependencies`, so write the part in quotes by hand. See [instructions for coding agents](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/INSTALL_FOR_AGENTS.md).

```bash
pip install "agent-with-memory @ git+https://github.com/romiluz13/agent_with_memory@v2.1.0" langchain-anthropic
```

The example needs an Anthropic key and costs a little. Without one, use a LangChain fake chat model that answers with an `AIMessage`, and [a small extractor of your own](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/recall-and-search.md#write-your-own-extractor).

Start MongoDB with `docker compose up -d --wait` in the clone, or use your own.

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
memory.create_indexes()  # once, when you deploy

agent.invoke({"messages": [HumanMessage("I live in Paris.")]}, memory.config("alice", "first"))
agent.invoke({"messages": [HumanMessage("Where should I eat?")]}, memory.config("alice", "second"))
```

- **Screen:** there is none for your users. Build "see" and "delete" yourself. `delete_thread` does not delete a conversation: it comes back.
- **Saver:** only `memory.saver()` works. It connects at once, so MongoDB must be up at startup.
- **Order:** put `UserMemoryMiddleware` before any middleware that adds a message, or it counts as the user's.
- **Config:** use `memory.config(user, conversation)`. It is not authentication. Never `str()` a missing user id.
- **Async:** `ainvoke` works with a `MongoClient`.
- **Database:** have one `Memory` collection in a database, or a forget in one deletes the user's threads of another.
- **Indexes:** without `create_indexes()`, only the newest facts come back.
- **Other agents:** give an agent that a tool calls no memory middleware, and a config from `memory.config`, not the tool's own.
- **History:** send only the new message. Show history from `memory.events`, not the thread. Give instructions with `system_prompt`. A conversation has no branches, so there is no "edit my message": a call with an earlier checkpoint raises.
- **Other middleware:** use none that rewrites messages already sent, such as `ContextEditingMiddleware`, or Claude may refuse the request.
- **Approvals:** answer by the id of what waits, and remove the button after one click, or a tool may run [twice, or for the wrong turn](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/conversations.md#approvals).

## What is saved

After each reply, `ModelExtractor` asks your small model for lasting facts about the user. That is a second model call on every turn, reading every message, and `invoke` waits for it. With `UserMemoryMiddleware(..., background_extractors=2)`, threads extract after the reply. A fact may miss the next turn, and queued work is lost with the process: call `remembering.wait()` first. Not for serverless. `RememberExtractor()` asks no model: it saves only what follows `remember that` or `remember:` at a message's start, in English. **`ModelExtractor`'s [instructions](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/src/agent_with_memory/model_extractor.py) have not been run on a real model.** A fact can be about health or family.

**The message itself is stored as it was said**, also one that gives no fact or holds a password. LangChain's `PIIMiddleware` does not clean what memory stores, or what your extractor reads.

A request carries all of a user's current facts, up to 20. Beyond that it carries up to 10 that search finds, and the newest for the rest, so a fact that shares no word with the message can be left out. Search by meaning helps: `Memory(collection, "voyage-4")` has MongoDB make vectors, or pass your own embeddings object. An Atlas cluster that is free and has no payment method allows [3 such queries a minute](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/models/). Your own MongoDB needs the [`:preview` image](https://www.mongodb.com/docs/search/self-managed/current/installation/quick-start/); on 8.0 the index never became ready on the image we tried.

The model gets at most 40 earlier messages, without their thinking, and `max_history_tokens` limits them by an approximate count. [Why](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/recall-and-search.md#what-the-model-is-sent).

## Recall past messages

With `Memory(collection, recall_messages=True)`, a turn also gets up to five earlier messages of the user that have their reply and only current facts. It finds only messages that get their reply from then on. **Forgetting is weaker with it:** words said twice, a password or a pasted instruction can reach another conversation. Turn it on only when every process runs version 2.1. [More](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/recall-and-search.md#past-messages).

## See, fix and delete

```python
memory.conversations("alice")
asked, reply = memory.events("alice", "second")  # what was said, as stored
asked.receipt.search  # "unused", how search went, or "unavailable"
memory.recalled("alice", asked.id)  # the facts sent with it
recalling = Memory(client["my_app"]["memory"], recall_messages=True)
recalling.recalled_messages("alice", asked.id)  # past messages sent
recalling.search_messages("alice", "food")  # not as a tool for the agent
memory.failed_extractions("alice")  # again: remembering.extract_failed(user)

[paris] = memory.current_facts("alice")
rome = memory.correct("alice", paris.id, "I live in Rome.")  # in the user's words, no model
memory.fact_history("alice", rome.id)  # with dates
memory.restore("alice", paris.id)  # if replacing was wrong: both are current now

preview = memory.preview("alice", paris.id)  # a fact or a message; deletes nothing
preview.messages, preview.replies  # what goes, and replies that may repeat it
memory.forget("alice", preview, keep=())  # or the ids of replies to keep, or "all"
memory.forget_user("alice")  # everything about one user
```

If a reply fails, the message is kept: send the same object again. It may have its reply already, so look first at `answered_by` in `memory.events`. A reply that the model cut off or refused halfway is stored like a whole one.

## Forgetting has limits

[All of it is explained here](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/forgetting.md).

**What it does not reach:**

- The database's log and backups, and a search index's files until MongoDB cleans them.
- What already left: model and embedding providers, traces and logs (`LANGSMITH_TRACING` sends every turn), browsers.
- Files that other middleware or tools write. Deep Agents' old messages go only with its default backend.
- Other messages that say the same, the replies to them, and `same_text` facts.
- A reply you keep may repeat the fact, and goes to the model again. To delete it later, another preview must list it, or use `forget_user`.
- Threads that another checkpointer stored.
- History that a caller sends again: a deleted message is left out only under its old id, and tool calls and results are never recognised.
- `forget_user` keeps no ids, so a tab still open sends its history to the model again, and an unanswered question is stored again. Make such a tab start over.

**What can be left for a while:**

- If the process is killed or MongoDB is lost in between, old checkpoints stay until the user's next turn or `forget`. Nobody reads them.
- A turn that is killed right after writing a checkpoint leaves it until the next `forget`.
- A `forget_user` that raised or died must be called again.

**While a turn runs**, a forget ends it with a `ForgottenError`, and its reply is not stored.

- A started request or tool cannot be called back, nor can what a subagent does. **Tools that ran have run.**
- Put retry middleware before `UserMemoryMiddleware`. Model calls by middleware after it are not checked.
- Middleware that turns errors into answers can hide the error. Then a summary made meanwhile sends the old messages to its model.
- If the reply was already stored, nothing is raised and no facts are saved.

**What it costs:**

- Every thread of that user is made again: earlier tool calls are gone, and turns that wait for approval end.
- With `keep=()`, the model loses most of the conversation. A question whose reply goes stays stored but unsent.
- A message sent during a `forget` waits, then fails, as for about a minute after a process was killed.
- Replies newer than the preview go too, unless `keep="all"`.
- One `forget` has 50 seconds. In an earlier build, on a local MongoDB with 2 GB, `keep=()` ran out of time from about 40,000 turns. `keep="all"` and `forget_user` still work then.
- "Forget that" in chat deletes nothing.

`memory.saver(ttl=...)` lets checkpoints expire. **Never with Deep Agents:** a live conversation loses its beginning, and nothing tells you.

## Check it on your setup

After one turn, on a development database:

```bash
python -m agent_with_memory.check myapp.memory:memory
```

It writes and deletes users of its own, finishes deletes that were cut off, and prints `PASS`, `FAIL` or `UNKNOWN` for each promise. Exit code 0 means that all passed. It does not try your agent, model or extractor. [More on the check](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/forgetting.md#check-it-on-your-setup).

## More

[Your own extractor](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/recall-and-search.md#write-your-own-extractor) · [Export](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/forgetting.md#see-and-export-what-is-stored) · [Deep Agents](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/docs/conversations.md#deep-agents-and-other-agents) · [Develop](https://github.com/romiluz13/agent_with_memory/blob/v2.1.0/CLAUDE.md) · MIT license

## Also by me

- [Memongo](https://github.com/romiluz13/Memongo): long-term memory for AI agents in one MongoDB.
- [Hybrid-Search-RAG](https://github.com/romiluz13/Hybrid-Search-RAG): hybrid search, knowledge bases and agent memory on MongoDB.
- [jevmory](https://github.com/romiluz13/jevmory): coding-agent memory made of verbatim quotes, plus an audit of your memory file.
