from pymongo import MongoClient
from support import settings
from support.models import chat_model

from agent_with_memory import Memory, ModelExtractor, UserMemoryMiddleware

client = MongoClient(settings.MONGODB_URI)
memory = Memory(client[settings.DATABASE]["memory"])
small_model = chat_model(settings.SMALL_MODEL, timeout=30, max_retries=2)
remembering = UserMemoryMiddleware(memory, ModelExtractor(small_model))
