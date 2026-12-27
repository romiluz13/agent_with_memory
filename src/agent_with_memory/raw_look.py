"""Where a user's text is still stored, seen in the raw documents and not as the package reads them.

`check` asks it whether what it had forgotten is gone, and the demo counts with it.
"""

from collections.abc import Iterable, Iterator

import bson
from pymongo import ReadPreference

from agent_with_memory.memory import Memory
from agent_with_memory.thread_ids import threads_of
from agent_with_memory.thread_keys import CHECKPOINTS, WRITES


def places_holding(memory: Memory, user: str, text: str) -> set[str]:
    """Every "collection.field" of this user whose raw value holds the text. See `holding`."""
    return {place for place, _ in holding(memory, user, text)}


def documents_holding(memory: Memory, user: str, texts: Iterable[str]) -> dict[str, int]:
    """How many documents of each collection that `holding` reads hold one of these texts."""
    words = (text for text in texts if text.strip())  # `holding` finds an empty one everywhere.
    found = {(place, id) for text in words for place, id in holding(memory, user, text)}
    documents = {(place.rsplit(".", 1)[0], id) for place, id in found}
    names = (memory._collection.name, CHECKPOINTS, WRITES)
    return {name: sum(where == name for where, _ in documents) for name in names}


def anything_of(memory: Memory, user: str) -> bool:
    """Whether a document of this user is left, the user's own document too."""
    document = memory._collection.find_one({"_id": {"user": user}}, {"_id": 1})
    return bool(document or places_holding(memory, user, ""))  # Every document holds "".


def holding(memory: Memory, user: str, text: str) -> Iterator[tuple[str, str]]:
    """Each place of this user whose raw value holds the text, with the id of its document.

    It reads the user's documents in Memory's collection and their threads in both checkpoint
    collections, whatever their thread key, and no other collection.
    """
    collection = memory._collection
    database = collection.database.with_options(read_preference=ReadPreference.PRIMARY)
    of_user = {
        collection.name: {"user": user},
        CHECKPOINTS: threads_of(user),
        WRITES: threads_of(user),
    }
    for name, where in of_user.items():
        for document in database[name].find(where):
            for field, value in document.items():
                # As BSON, because text stays plain UTF-8 there, also inside a checkpoint's bytes.
                if text.encode() in bson.encode({"value": value}):
                    yield f"{name}.{field}", str(document["_id"])
