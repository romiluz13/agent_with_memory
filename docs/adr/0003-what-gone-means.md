# What gone means

"Forgotten" means that what was deleted is in no document that the application reads, checkpoints included. It does not mean that no copy exists anywhere. The database's log, its backups, the files of a search index, traces and the model and embedding providers are out of reach, and the library says so instead of promising more. Text that only repeats the same thing in other words is not found either: the preview lists the replies that may, and the user chooses. With recall of past messages on, it also lists similar messages, and deletes none of them by itself.

## Considered Options

- **Say "the agent has forgotten".** A reply that is kept may repeat the fact, so this would not be true.
- **Delete every reply after the fact.** The list is long with few facts, and the user would lose most of the conversation without being asked.
- **Search for the words of the fact and delete what matches.** A repeated fact in other words would be missed, and unrelated text would go.

## Consequences

- A forget takes a preview first, and the caller says which replies stay.
- Deleted messages leave a marker without text, so that a sent history does not bring them back. `forget_user` leaves none, because keeping ids of a user who left is not deleting them.
