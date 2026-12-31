"""Hybrid search over facts and past messages. `Memory` creates its indexes and searches them.

Text search finds shared words, vector search finds shared meaning, and MongoDB joins the two by
rank where both are asked. Both indexes read the field "statement". Every fact has one. A message
has its words in "text", which no search index reads. With `recall_messages`, a message of the user
that has its reply gets a `statement` too, and a forget takes it away if the reply goes.
"""

import logging
from time import monotonic, sleep
from typing import NamedTuple

from langchain_core.embeddings import Embeddings
from pymongo.collection import Collection
from pymongo.errors import OperationFailure, PyMongoError
from pymongo.operations import SearchIndexModel

from agent_with_memory.documents import Document, Searched
from agent_with_memory.time_limits import search_patience
from agent_with_memory.vectors import MadeByMongoDB, MadeHere

logger = logging.getLogger(__name__)

INDEXES = {"text": "memory_text", "vector": "memory_vector"}
# What a search may filter by, with the type that the text index needs for an exact match.
FILTERS = {"kind": "token", "user": "token", "current": "boolean"}

# A query of more than 1,024 words is refused, and a word has at least one character.
QUERY_CHARACTERS = 1000
# How many past messages a search fetches, before those that may not be recalled are left out.
CANDIDATES = 100
# How much of a past message is kept in its `statement`.
STATEMENT_CHARACTERS = 500
# How many times more to fetch than asked for, because some results turn out to be out of date.
OVER_FETCH = 5
# MongoDB's code for a feature it has but does not allow, as the 8.0 image does with `$rankFusion`.
NOT_ALLOWED = 224


class Query(NamedTuple):
    """One search: what it looks through, and how much of it."""

    where: Document  # It may hold only values, and only fields of `FILTERS`.
    limit: int  # How many documents it gives at most.
    candidates: int  # How many it fetches, before those that are out of date are left out.


def statement_of(text: str) -> str:
    """What search reads of a past message, and what is sent of it. Empty for a blank one."""
    return _both_ends(text.strip(), STATEMENT_CHARACTERS)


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
        self._missing = self._kinds  # Until the first look.
        self._looked = self._warned = False
        self._joins = True  # Until MongoDB refuses to join two rankings.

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

    def add_vectors(self, facts: list[Document]) -> None:
        """Give each fact the vector of its statement, if they are made here and not by MongoDB."""
        if self._vectors:
            self._vectors.add_to(facts)

    def look(self) -> None:
        """For a turn with nothing to search: log missing indexes, trying once in a process."""
        if not self._looked:
            self._looked = True
            with search_patience():
                self._ready()

    def find(self, text: str, where: Document, limit: int) -> tuple[list[Document], Searched]:
        """The documents that satisfy `where`, those that fit the text best first."""
        [result] = self.find_each(text, Query(where, limit, limit * OVER_FETCH))
        return result

    def find_each(self, text: str, *queries: Query) -> list[tuple[list[Document], Searched]]:
        """Each of these searches for the text, with one vector and one time limit for them all.

        The indexes lag behind the collection, so a fact that was just replaced still looks current
        to them. `where` is therefore matched again, on the documents as they are now.
        """
        query = _both_ends(text.strip(), QUERY_CHARACTERS)
        if not query:
            self.look()
            return [([], "unused") for _ in queries]
        vector = None
        unready = self._warned and "vector" in self._missing
        unjoinable = not self._joins and "text" in self._kinds - self._missing
        # Before the time limit, which is for MongoDB. An embeddings object needs its own.
        if self._vectors and not (unready or unjoinable):
            vector = self._vectors.query(query)
        with search_patience():
            return [self._try(query, vector, each) for each in queries]

    def _try(
        self, query: str, vector: Document | None, wanted: Query
    ) -> tuple[list[Document], Searched]:
        """By words and by meaning, as far as the indexes are ready, and by words if that fails."""
        where, limit, candidates = wanted
        ready = self._ready()
        pipelines: dict[str, list[Document]] = {}
        if "text" in ready:
            pipelines["text"] = [_text_stage(query, where), {"$limit": candidates}]
        if "vector" in ready and vector:
            # Exact, because one user's documents are few enough to compare them all.
            stage = {"filter": where, "exact": True, "limit": candidates, **vector}
            pipelines["vector"] = [{"$vectorSearch": {"index": INDEXES["vector"], **stage}}]
        while pipelines:
            try:
                return self._run(pipelines, where, limit), _searched(pipelines)
            except PyMongoError as error:  # Also a timeout or a lost connection.
                if len(pipelines) == 2 and getattr(error, "code", None) == NOT_ALLOWED:
                    self._joins = False  # Said once: it will be refused every time.
                    logger.warning("MongoDB refuses $rankFusion, so facts are found by words only.")
                else:
                    logger.exception("Search by %s failed", " and ".join(pipelines))
                # Making the vector may be what failed, so try once more with text alone.
                if not pipelines.pop("vector", None):
                    break
        return [], "unavailable"

    def _run(
        self, pipelines: dict[str, list[Document]], where: Document, limit: int
    ) -> list[Document]:
        ranking = [{"$rankFusion": {"input": {"pipelines": pipelines}}}]
        if len(pipelines) == 1:  # By itself, so that it needs no `$rankFusion`.
            [ranking] = pipelines.values()
        found = self._collection.aggregate(
            [
                *ranking,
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
            try:
                self._missing = self._not_ready()
            except PyMongoError as error:
                if may_not_list(error):
                    self._missing = set()  # Else nothing is searched, and the log asks for them.
                    logger.warning(
                        "This user may not list search indexes, so nobody can tell "
                        "whether they are ready"
                    )
                # A time out is an `OperationFailure` too, and no answer.
                elif error.timeout or not isinstance(error, OperationFailure):
                    logger.exception("Could not look for the search indexes")
                    return set()
        if self._missing and not self._warned:
            self._warned = True
            how = {"text": "by words", "vector": "by meaning"}
            logger.warning(
                "Old facts are not found %s until these search indexes are ready: %s. "
                "Create them with memory.create_indexes().",
                " or ".join(how[kind] for kind in sorted(self._missing)),
                _names(self._missing),
            )
        return self._kinds - self._missing

    def _not_ready(self) -> set[str]:
        ready = {i["name"] for i in self._collection.list_search_indexes() if i["queryable"]}
        return {kind for kind in self._kinds if INDEXES[kind] not in ready}


def may_not_list(error: Exception) -> bool:
    """MongoDB says 13. Atlas may say 8000, as it does for other things: nobody has seen it here."""
    return getattr(error, "code", None) in (13, 8000) and "listSearchIndexes" in str(error)


def _names(kinds: set[str]) -> str:
    return ", ".join(INDEXES[kind] for kind in sorted(kinds))


def _searched(pipelines: dict[str, list[Document]]) -> Searched:
    if len(pipelines) == 2:
        return "hybrid"
    return "text" if "text" in pipelines else "vector"


def _both_ends(text: str, characters: int) -> str:
    """At most so many characters: of a long text, half from each end.

    The question often follows a pasted text, so a long message is searched by both its ends.
    """
    if len(text) <= characters:
        return text
    half = characters // 2
    return f"{text[:half]} {text[len(text) - (characters - half - 1) :]}"


def _text_index() -> SearchIndexModel:
    filters = {path: {"type": type_} for path, type_ in FILTERS.items()}
    fields = {"statement": {"type": "string"}, **filters}
    return SearchIndexModel({"mappings": {"dynamic": False, "fields": fields}}, INDEXES["text"])


def _vector_index(vectors: Document) -> SearchIndexModel:
    filters = [{"type": "filter", "path": path} for path in FILTERS]
    return SearchIndexModel({"fields": [vectors, *filters]}, INDEXES["vector"], "vectorSearch")


def _text_stage(query: str, where: Document) -> Document:
    """`$search` has its own filter language, so `where` is translated. It may hold only values."""
    words = {"text": {"path": "statement", "query": query}}
    filters = [{"equals": {"path": path, "value": value}} for path, value in where.items()]
    matches = {"must": [words], "filter": filters}
    return {"$search": {"index": INDEXES["text"], "compound": matches}}
