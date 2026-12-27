import asyncio
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from support import settings
from support.agent import build_agent
from support.memory import memory, remembering
from support.models import chat_model
from support.tools import ask_returns_expert, order_status

PROMPT = "You are the support assistant of a small shop. Be friendly and short."

assistant = build_agent(
    chat_model(settings.CHAT_MODEL),
    [order_status, ask_returns_expert],
    system_prompt=PROMPT,
    checkpointer=memory.saver(),
    before=[remembering],
)


async def handle(request: dict[str, Any]) -> dict[str, Any]:
    """One request of the chat widget: `{"user_id", "conversation_id", "action", ...}`."""
    config: RunnableConfig = memory.config(request["user_id"], request["conversation_id"])
    match request.get("action", "chat"):
        case "chat":
            said = HumanMessage(request["message"])
            result = await assistant.ainvoke({"messages": [said]}, config)
            return {"reply": str(result["messages"][-1].text)}
        case "history":
            # From memory: the thread shows only one of two turns that ran at the same time.
            events = await asyncio.to_thread(
                memory.events, request["user_id"], request["conversation_id"]
            )
            return {"messages": [{"role": e.role, "text": e.text} for e in events if e.text]}
        case action:
            return {"error": f"Unknown action {action!r}."}
