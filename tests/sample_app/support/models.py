from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from support.stub import StubModel


def chat_model(name: str, **options: Any) -> BaseChatModel:
    if name == "stub":
        return StubModel()
    return init_chat_model(name, **options)
