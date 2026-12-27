from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from support.context import TodayMiddleware

MIDDLEWARE = [TodayMiddleware()]


def build_agent(
    model: BaseChatModel,
    tools: Sequence[Any] = (),
    *,
    system_prompt: str,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    return create_agent(
        model,
        list(tools),
        middleware=MIDDLEWARE,
        system_prompt=system_prompt,
        checkpointer=checkpointer,
    )
