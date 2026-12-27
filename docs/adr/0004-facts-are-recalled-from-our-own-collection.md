# Facts are recalled, not messages, from our own collection

A turn is sent facts about the user, never earlier messages of other conversations. Facts and events are stored in one collection of our own, not in LangGraph's `MongoDBStore`. The store keeps the latest value of a key. We need the history of a fact, search by words and by meaning together, and deletion that follows a fact back to its messages.

## Considered Options

- **Recall messages too.** It cost a vector for every message, made the preview much harder, and gave a deleted sentence a way back into a request.
- **LangGraph's `MongoDBStore`.** It has no history of a value and no link from a value to the message it came from.

## Consequences

- What the extractor misses is not known in other conversations.
- The package looks after its own indexes, and an application that already uses the store has two places for what it knows about a user.
