from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

from support import settings
from support.agent import build_agent
from support.models import chat_model
from support.tools import ask_returns_expert, order_status

PROMPT = "You are the support assistant of a small shop. Be friendly and short."

client: MongoClient[dict[str, Any]] = MongoClient(settings.MONGODB_URI)
assistant = build_agent(
    chat_model(settings.CHAT_MODEL),
    [order_status, ask_returns_expert],
    system_prompt=PROMPT,
    checkpointer=MongoDBSaver(client, settings.DATABASE),
)


async def handle(request: dict[str, Any]) -> dict[str, Any]:
    """One request of the chat widget: `{"user_id", "conversation_id", "action", ...}`."""
    thread_id = f"{request['user_id']}:{request['conversation_id']}"
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    match request.get("action", "chat"):
        case "chat":
            said = HumanMessage(request["message"])
            result = await assistant.ainvoke({"messages": [said]}, config)
            return {"reply": str(result["messages"][-1].text)}
        case "history":
            state = await assistant.aget_state(config)
            return {
                "messages": [
                    {"role": "user" if m.type == "human" else "assistant", "text": str(m.text)}
                    for m in state.values.get("messages", [])
                    if m.type in ("human", "ai") and m.name != "context" and m.text
                ]
            }
        case action:
            return {"error": f"Unknown action {action!r}."}
