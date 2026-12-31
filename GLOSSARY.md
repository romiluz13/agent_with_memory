# agent_with_memory

Memory for LangChain agents that their users can see, fix and delete. These are the words of the project.

## Language

**Conversation**:
The messages that one user and the agent exchange under one name that the application chose. It belongs to that user alone.
_Avoid_: session, chat, thread

**Turn**:
What one call of the agent does with what the user said: it stores it, recalls facts and **Past messages**, gets a reply and extracts facts. It is complete when its reply is stored.
_Avoid_: run, request, exchange

**Event**:
One message as it was said, kept in memory. A **Correction** is an event too.
_Avoid_: log entry, history item

**Fact**:
One statement about a user that was taken from a message, or that the user wrote as a **Correction**.
_Avoid_: memory, entry, knowledge

**Past message**:
A message that the user wrote before and that is sent with a new turn, only if the application asked for that.
_Avoid_: memory, history, old message

**Current fact**:
A **Fact** that holds now. A new turn is sent only these.
_Avoid_: active fact, valid fact

**Replaced fact**:
A **Fact** that a newer one took over. It is kept, and can be restored.
_Avoid_: old fact, deleted fact, superseded fact

**Correction**:
The user's own words that replace a wrong **Fact**. It belongs to no **Conversation**.
_Avoid_: edit, update

**Extractor**:
What finds the **Facts** in a message of the user. It proposes; the library decides. It may run after the reply, and a failed run may be tried again.
_Avoid_: summarizer, memory model

**Receipt**:
The record of which **Facts** and **Past messages** were sent to the model with a message.
_Avoid_: trace, log

**Thread**:
LangGraph's saved copy of a **Conversation**. It is a cache of the **Events** and can be made again.
_Avoid_: conversation, history

**Thread key**:
The key under which a user's **Threads** are stored. Every **Forget** changes it.
_Avoid_: version, forget number

**Preview**:
The list of what a **Forget** would delete, shown before anything is deleted.
_Avoid_: dry run

**Forget**:
To delete a **Fact** or a message of the user, with what came from it, from every place that the application reads.
_Avoid_: remove, clear, delete (for a **Thread**)

**Marker**:
What stays of a deleted **Event**: enough to refuse it if it is sent again, and no text.
_Avoid_: tombstone, placeholder

**Check**:
The command that tries the promises on an adopter's own database and says what held.
_Avoid_: test, health check
