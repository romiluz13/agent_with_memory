"""Where the vectors for search by meaning come from: MongoDB, or an embeddings object of yours.

Both classes answer the same three questions: how the index describes its vectors, what to add to a
fact before it is stored, and what a query looks for.
"""

import logging

from bson.binary import Binary, BinaryVectorDtype
from langchain_core.embeddings import Embeddings

from agent_with_memory.documents import Document

logger = logging.getLogger(__name__)


class MadeByMongoDB:
    """Automated Embedding: MongoDB makes the vectors, both of the stored facts and of the query."""

    def __init__(self, model: str) -> None:
        self._model = model

    def index_field(self) -> Document:
        return {"type": "autoEmbed", "modality": "text", "path": "statement", "model": self._model}

    def add_to(self, facts: list[Document]) -> None:
        pass

    def query(self, text: str) -> Document:
        return {"path": "statement", "query": {"text": text}}


class MadeHere:
    """A LangChain embeddings object makes the vectors, and they are stored with the facts."""

    def __init__(self, embeddings: Embeddings) -> None:
        self._embeddings = embeddings

    def index_field(self) -> Document:
        dimensions = len(self._embeddings.embed_query("How long are the vectors?"))
        return {
            "type": "vector",
            "path": "embedding",
            "numDimensions": dimensions,
            "similarity": "cosine",
        }

    def add_to(self, facts: list[Document]) -> None:
        if not facts:
            return
        try:
            vectors = self._embeddings.embed_documents([fact["statement"] for fact in facts])
        except Exception as error:
            _log(error, "No embeddings, so only text search will find what is stored now")
            return
        for fact, vector in zip(facts, vectors, strict=True):
            fact["embedding"] = _binary(vector)

    def query(self, text: str) -> Document | None:
        try:
            vector = self._embeddings.embed_query(text)
        except Exception as error:
            _log(error, "No embedding for the message, so this turn has only text search")
            return None
        return {"path": "embedding", "queryVector": _binary(vector)}


def _log(error: Exception, what: str) -> None:
    # Only the type, because a provider may repeat the user's words, and a log outlives a forget.
    logger.error("%s (%s)", what, type(error).__name__)


def _binary(vector: list[float]) -> Binary:
    """As 32-bit floats, a third of the size of a list of numbers."""
    return Binary.from_vector(vector, BinaryVectorDtype.FLOAT32)
