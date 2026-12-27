from datetime import date
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage


class TodayMiddleware(AgentMiddleware[Any, Any, Any]):
    """Tells the model which day it is, for delivery and return dates."""

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        today = f"For your information: today is {date.today():%A, %d %B %Y}."
        return {"messages": [HumanMessage(today, name="context")]}
