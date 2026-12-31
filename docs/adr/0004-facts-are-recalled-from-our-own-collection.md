# Facts are recalled from our own collection, and messages only if asked

A turn is sent facts about the user. With `recall_messages`, which is off by default, it is also sent up to five messages that the user wrote before. Facts and events are stored in one collection of our own, not in LangGraph's `MongoDBStore`. The store keeps the latest value of a key. We need the history of a fact, search by words and by meaning together, and deletion that follows a fact back to its messages.

## Considered Options

- **Never recall messages.** Version 2.0 did this. It costs no vector for a message, keeps the preview of a forget simple and gives a deleted sentence no way back into a request. But what the extractor misses is then not known in other conversations.
- **Always recall messages.** An application that needs forgetting to be as strong as it can be would have to take the weaker one.
- **LangGraph's `MongoDBStore`.** It has no history of a value and no link from a value to the message it came from.

## Consequences

- With recall of messages off, what the extractor misses is not known in other conversations.
- With it on, forgetting is weaker: the same words said twice stay, and a password or a pasted instruction can reach another conversation. So a message is checked against the collection before it is sent, a receipt and `ever_sent` hold the ids of messages too, and the preview of a forget lists similar messages.
- A message has no search field until its reply is stored, so older messages and unanswered ones are never found.
- The package looks after its own indexes, and an application that already uses the store has two places for what it knows about a user.
