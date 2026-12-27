from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from support import settings
from support.agent import build_agent
from support.models import chat_model

EXPERT_PROMPT = "You know our returns policy: 30 days, unused, with the receipt. Answer briefly."


@tool
def order_status(order_id: str) -> str:
    """Look up where an order is."""
    return f"Order {order_id} left the warehouse and arrives in two days."


@tool
async def ask_returns_expert(question: str, config: RunnableConfig) -> str:
    """Ask the returns expert about returning or exchanging something."""
    expert = build_agent(chat_model(settings.SMALL_MODEL), system_prompt=EXPERT_PROMPT)
    result = await expert.ainvoke({"messages": [HumanMessage(question)]}, config)
    return str(result["messages"][-1].text)
