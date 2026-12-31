# Instructions for a coding agent: give a LangChain agent memory of each user, in MongoDB

## 1. When not to use it
Stop and tell the person if one of these is true:
- The agent runs on LangGraph's own server (`langgraph.json`, `langgraph dev`, LangSmith Deployment).
- There is no replica set of MongoDB 8.0 or newer with Search (Atlas, or the image `mongodb/mongodb-atlas-local`), or Python is older than 3.12.
- Nothing tells who the user is, or the app only ever has one conversation.
- The project is TypeScript, or memory would decide who may do what.

## 2. Ask a person, before you change anything
Wait for the answers. If you run with nobody to answer, use a development database and the models the project already uses, and put the questions in your report. Never by yourself: open an account, set an API key, or delete stored threads.
1. "Conversations stored until now do not carry over to the new saver, and `forget` does not delete them. Is that all right?"
2. "A model reads every message of every user to find facts. Which model, and who pays for it? Or no model: `RememberExtractor()` saves only what follows `remember that` or `remember:`."
3. "Which database? I suggest a development one first."
4. If the project's own model loop streams: "Words will no longer show as they are typed. Is that all right?"

## 3. Steps
1. Run the project's tests before and after. Do not edit or delete one.
2. Install, from this address only and not from PyPI: the name there is not ours.
   `pip install "agent-with-memory @ git+https://github.com/romiluz13/agent_with_memory@v2.1.0" langchain-anthropic`
   `langchain-anthropic` is for Claude: put your model's integration in its place.
   Add the part in quotes to the project's dependencies. Never write the bare name `agent-with-memory` there. With uv, write it into `dependencies` by hand: `uv add` writes the bare name.
3. Read the package's README whole, in parts if your tool cuts it, and build as it shows, by the lines of section 6. `client` is a `pymongo.MongoClient`, not an async one. Print the README with `python -c "from importlib.metadata import metadata; print(metadata('agent-with-memory')['Description'])"`

### If the project calls its model itself
Keep the loop, and give it to `create_agent` as the model, with `ModelExtractor(small_model)` from the README as `extractor`:
```python
from collections.abc import Callable
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from agent_with_memory import UserMemoryMiddleware


class YourLoop(BaseChatModel):
    run_loop: Callable[[list[dict[str, str]]], str]  # your code: messages in, answer out

    @property
    def _llm_type(self) -> str:
        return "your-loop"

    def _generate(self, messages: list[BaseMessage], *args, **kwargs) -> ChatResult:
        roles = {"system": "system", "human": "user", "ai": "assistant"}
        said = [{"role": roles[m.type], "content": m.text} for m in messages]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.run_loop(said)))])


def remembering_agent(run_loop, memory, extractor, system_prompt=None):
    middleware = [UserMemoryMiddleware(memory, extractor)]
    model = YourLoop(run_loop=run_loop)
    saver = memory.saver()
    return create_agent(
        model, system_prompt=system_prompt, middleware=middleware, checkpointer=saver
    )
```
Your loop gets up to 40 earlier messages and the current one: send it no history of your own, but leave a store that something else reads. The last user message may begin with a `<memory>` block: send it on as it is. For an async loop, add an `_agenerate` that awaits it, and call `ainvoke`. Limits: your loop gets text only, so pictures and files are dropped; one question and one answer are stored, not your tool calls; a retry runs your loop again as a whole, so make its actions safe to repeat; a forget cannot stop a loop that runs, and the call then raises `ForgottenError`; words do not stream.
## 4. Prove it
Send one message through the app, then run `python -m agent_with_memory.check your.module:memory`: every line `PASS`, exit code 0. `UNKNOWN` is not a pass. The check and the test below write to the database they run on, and delete there: use a development one. The check does not call your handler, so write this test too, with `handle(user, conversation, text)` as one request to it (run an async one with `asyncio.run`). It needs the real models: without a key, mark it skipped and report it as not run.
```python
def test_a_fact_crosses_conversations_and_stays_with_its_user(handle, memory):
    memory.forget_user("test-alice")  # First, or what a failed run left is read as this run's.
    memory.forget_user("test-bob")
    handle("test-alice", "one", "My boat is called Pelican.")
    handle("test-alice", "two", "What is my boat called?")
    handle("test-bob", "one", "What is my boat called?")
    alice, bob = memory.events("test-alice", "two")[0], memory.events("test-bob", "one")[0]
    assert any("Pelican" in r.fact.text for r in memory.recalled("test-alice", alice.id))
    assert memory.recalled("test-bob", bob.id) == []
```
## 5. Known mistakes
- A "clear chat" button that calls `delete_thread` no longer clears: the conversation comes back. Ask the person: a new conversation, or `memory.preview` and `memory.forget`, which also delete the facts from the messages.
- A `SystemMessage` that you put in the thread can be lost. Use `system_prompt=`.
- `check` says `FAIL threads`: an agent has another checkpointer, or had one. Threads it stored under a `memory.config` id stay until that user's next `forget`: ask. Older ones, such as `user:conversation`, are only named as not ours. Delete none yourself.
- History for a screen: read `memory.events(user, conversation)`. The thread misses a turn that ran at the same time as another.

## 6. Add these lines to the project's AGENTS.md
Or to its CLAUDE.md, if that is what it has. Fill in `<module>`. If the markers are there already, replace what is between them.
<!-- agent-with-memory: begin -->
- `UserMemoryMiddleware` stays before any middleware that adds a message, and after one that retries a model call or a tool. It is only on the agent that talks to the user: an added message, or a task given to another agent, is saved as the user's words.
- The user in `memory.config` is who your authentication says is signed in, never a name from a message. A request without a user must fail: never `str()` an id that may be missing.
- Send the agent only the new message: a history that is sent again reaches the model twice.
- `delete_thread` does not delete a conversation. Deleting is `memory.forget` and `memory.forget_user`.
- A new store of what users say is out of reach of `forget`: tell a person before you add one.
- A fact is what a user said, never a right. Decide no access from one.
- After a change to the agent, run the test that a fact crosses conversations, and `python -m agent_with_memory.check <module>:memory`, both on a development database.
<!-- agent-with-memory: end -->
