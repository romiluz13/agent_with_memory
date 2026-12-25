"""Where the vectors for search by meaning come from: MongoDB, or an embeddings object of yours.

Both classes answer the same three questions: how the index describes its vectors, what to add to a
document before it is stored, and what a query looks for.
"""

import logging
from typing import Any

from bson.binary import Binary, BinaryVectorDtype
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

type Document = dict[str, Any]


class MadeByMongoDB:
    """Automated Embedding: MongoDB makes the vectors, both of the stored texts and of the query."""

    def __init__(self, model: str) -> None:
        self._model = model

    def index_field(self) -> Document:
        return {"type": "autoEmbed", "modality": "text", "path": "text", "model": self._model}

    def add_to(self, documents: list[Document]) -> None:
        pass

    def query(self, text: str) -> Document:
        return {"path": "text", "query": {"text": text}}


class MadeHere:
    """A LangChain embeddings object makes the vectors, and they are stored with the texts."""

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

    def add_to(self, documents: list[Document]) -> None:
        with_text = [document for document in documents if document["text"].strip()]
        if not with_text:
            return
        try:
            vectors = self._embeddings.embed_documents([document["text"] for document in with_text])
        except Exception:
            logger.exception("No embeddings, so only text search will find what is stored now")
            return
        for document, vector in zip(with_text, vectors, strict=True):
            document["embedding"] = _binary(vector)

    def query(self, text: str) -> Document | None:
        try:
            vector = self._embeddings.embed_query(text)
        except Exception:
            logger.exception("No embedding for the message, so this turn has only text search")
            return None
        return {"path": "embedding", "queryVector": _binary(vector)}


def _binary(vector: list[float]) -> Binary:
    """As 32-bit floats, a third of the size of a list of numbers."""
    return Binary.from_vector(vector, BinaryVectorDtype.FLOAT32)
