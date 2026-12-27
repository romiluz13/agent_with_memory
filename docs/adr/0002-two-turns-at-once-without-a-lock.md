# Two turns at once, without a lock

A user may send a second message before the first is answered, on the same server or on another. We lock nothing and cancel nothing. Both turns store their replies, and the next turn builds the thread from the stored events if it lacks one. A turn counts the replies of its conversation to find that out.

## Considered Options

- **A lock for each conversation.** A process that is killed never releases it, so it needs a time limit, and a limit that is too short lets two turns run anyway.
- **Cancel the first turn when a second message arrives.** A tool of the first turn may have run already, and cancelling cannot undo it.

## Consequences

- The second turn does not know that the first one still runs. The model may be sent "No, Rome" without "Book Paris".
- The second turn may find the first one's message in the thread before that turn has begun, and answer both.
- A tool that needs no approval runs in both turns. An approval that is older than the newest message is refused.
- After two turns at once, the tool calls of earlier turns are gone from the thread.
