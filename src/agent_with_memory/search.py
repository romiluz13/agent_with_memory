"""Hybrid search over the collection of events and facts. Only `Memory` uses it.

Text search finds shared words, vector search finds shared meaning, and MongoDB joins the two by
rank. Both indexes hold events and facts, because a free Atlas cluster allows only three.
"""

import logging
from contextlib import suppress
from time import monotonic, sleep
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from pymongo.collection import Collection
from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from agent_with_memory.vectors import MadeByMongoDB, MadeHere

logger = logging.getLogger(__name__)

INDEXES = {"text": "memory_text", "vector": "memory_vector"}
# What a search may filter by, with the type that the text index needs for an exact match.
FILTERS = {"kind": "token", "user": "token", "conversation": "token", "current": "boolean"}

# A query of more than 1,024 words is refused, and a word has at least one character.
QUERY_CHARACTERS = 1000
# How many times more to fetch than asked for, because some results turn out to be out of date.
OVER_FETCH = 5

type Document = dict[str, Any]

# Which searches answered. "unused" means that there was nothing to search for.
Searched = Literal["hybrid", "text", "vector", "unavailable", "unused"]


class Search:
    def __init__(
        self, collection: Collection[Document], embeddings: Embeddings | str | None
    ) -> None:
        self._collection = collection
        self._vectors: MadeByMongoDB | MadeHere | None = None
        if isinstance(embeddings, str):
            self._vectors = MadeByMongoDB(embeddings)
        elif embeddings is not None:
            self._vectors = MadeHere(embeddings)
        self._kinds = {"text", "vector"} if self._vectors else {"text"}
        self._missing = self._kinds  # Until the first search has looked.
        self._warned = False

    def create_indexes(self, timeout: float) -> None:
        """Create the indexes that are missing, and wait until all of them answer queries."""
        self._collection.create_search_index(_text_index())
        # On its own, so that search by words remains if MongoDB refuses to make vectors.
        if self._vectors:
            self._collection.create_search_index(_vector_index(self._vectors.index_field()))
        deadline = monotonic() + timeout
        while missing := self._not_ready():
            if monotonic() > deadline:
                raise TimeoutError(
                    f"Not ready after {timeout} seconds, still building: {_names(missing)}"
                )
            sleep(0.1)

    def add_vectors(self, documents: list[Document]) -> None:
        """Give each document the vector of its text, if they are made here and not by MongoDB."""
        if self._vectors:
            self._vectors.add_to(documents)

    def find(self, text: str, where: Document, limit: int) -> tuple[list[Document], Searched]:
        """The documents that satisfy `where`, those that fit the text best first.

        The indexes lag behind the collection, so a fact that was just replaced still looks current
        to them. `where` is therefore matched again, on the documents as they are now.
        """
        query = _both_ends(text.strip())
        if not query:
            return [], "unused"
        candidates = limit * OVER_FETCH
        ready = self._ready()
        pipelines: dict[str, list[Document]] = {}
        if "text" in ready:
            pipelines["text"] = [_text_stage(query, where), {"$limit": candidates}]
        if "vector" in ready and self._vectors and (vector := self._vectors.query(query)):
            # Exact, because one user's documents are few enough to compare them all.
            stage = {"filter": where, "exact": True, "limit": candidates, **vector}
            pipelines["vector"] = [{"$vectorSearch": {"index": INDEXES["vector"], **stage}}]
        while pipelines:
            try:
                return self._run(pipelines, where, limit), _searched(pipelines)
            except OperationFailure:
                logger.exception("Search by %s failed", " and ".join(pipelines))
                # Making the vector may be what failed, so try once more with text alone.
                if not pipelines.pop("vector", None):
                    break
        return [], "unavailable"

    def _run(
        self, pipelines: dict[str, list[Document]], where: Document, limit: int
    ) -> list[Document]:
        found = self._collection.aggregate(
            [
                {"$rankFusion": {"input": {"pipelines": pipelines}}},
                {"$match": where},
                {"$limit": limit},
                {"$project": {"embedding": 0}},
            ]
        )
        return list(found)

    def _ready(self) -> set[str]:
        """The searches whose index is ready. The first time one is not, the log says so.

        MongoDB finds nothing in a missing index, without saying so, and may refuse one it builds.
        """
        if self._missing:
            # A MongoDB without search refuses to list its search indexes. They stay missing.
            with suppress(OperationFailure):
                self._missing = self._not_ready()
        if self._missing and not self._warned:
            self._warned = True
            how = {"text": "by words", "vector": "by meaning"}
            logger.warning(
                "Old memories are not found %s until these search indexes are ready: %s. "
                "Create them with memory.create_indexes().",
                " or ".join(how[kind] for kind in sorted(self._missing)),
                _names(self._missing),
            )
        return self._kinds - self._missing

    def _not_ready(self) -> set[str]:
        ready = {i["name"] for i in self._collection.list_search_indexes() if i["queryable"]}
        return {kind for kind in self._kinds if INDEXES[kind] not in ready}


def _names(kinds: set[str]) -> str:
    return ", ".join(INDEXES[kind] for kind in sorted(kinds))


def _searched(pipelines: dict[str, list[Document]]) -> Searched:
    if len(pipelines) == 2:
        return "hybrid"
    return "text" if "text" in pipelines else "vector"


def _both_ends(text: str) -> str:
    """The question often follows a pasted text, so a long message is searched by both its ends."""
    if len(text) <= QUERY_CHARACTERS:
        return text
    half = QUERY_CHARACTERS // 2
    return f"{text[:half]} {text[-half:]}"


def _text_index() -> SearchIndexModel:
    filters = {path: {"type": type_} for path, type_ in FILTERS.items()}
    fields = {"text": {"type": "string"}, **filters}
    return SearchIndexModel({"mappings": {"dynamic": False, "fields": fields}}, INDEXES["text"])


def _vector_index(vectors: Document) -> SearchIndexModel:
    filters = [{"type": "filter", "path": path} for path in FILTERS]
    return SearchIndexModel({"fields": [vectors, *filters]}, INDEXES["vector"], "vectorSearch")


def _text_stage(query: str, where: Document) -> Document:
    """`$search` has its own filter language, so `where` is translated: values and `$ne` only."""
    matches: Document = {
        "must": [{"text": {"path": "text", "query": query}}],
        "filter": [],
        "mustNot": [],
    }
    for path, value in where.items():
        if isinstance(value, dict):
            matches["mustNot"].append({"equals": {"path": path, "value": value["$ne"]}})
        else:
            matches["filter"].append({"equals": {"path": path, "value": value}})
    return {"$search": {"index": INDEXES["text"], "compound": matches}}
