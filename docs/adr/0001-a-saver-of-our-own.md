# A saver of our own, with a thread key for each user

LangGraph writes checkpoints at any moment of a run, the last one after every hook, and they hold the text of the conversation. So a forget that only deletes them can be undone by a turn that is slow. `memory.saver()` is a small subclass of `MongoDBSaver` that stores a user's threads under their thread key. A forget changes the key in the same transaction that deletes the text, and all older threads are out of use at once, whoever still writes to them.

## Considered Options

- **Delete the threads through a plain `MongoDBSaver`.** It passed every ordinary case in a prototype, and left text behind when a run was slow or its process was killed.
- **Stamp each thread and check the stamps before and after each write.** This held too, but it took more ideas to explain.
- **Wait until no turn runs.** A process that was killed never says that it has finished.

## Consequences

- An agent needs `memory.saver()`. Another checkpointer is refused, and LangGraph's own server cannot be used.
- A forget ends all of the user's threads, not only those that held the text. Their conversations go on from the stored messages, without tool calls, and turns that wait for approval are lost.
- Each write of a checkpoint reads the user's key once more, and each write of text is a transaction, which MongoDB must support. In the prototype, on a local MongoDB, a turn took about 20 more round trips and 4 ms.
- The subclass depends on how LangGraph calls a saver: `get_tuple` first in each run, with the same config handed on, an answer to what waits written as `RESUME` through `put_writes`, and ancestors read by `get_delta_channel_history`, which begins no run. An upgrade of LangGraph has to pass `tests/test_saver.py`, `tests/test_forgetting.py`, `tests/test_forget_meets_a_turn.py`, `tests/test_deep_agents.py` and `tests/test_two_messages_at_once.py`.
