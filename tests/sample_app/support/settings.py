import os

MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")
DATABASE = os.environ.get("MONGODB_DB", "support")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "anthropic:claude-sonnet-5-6")
# For the returns expert, which answers narrow questions.
SMALL_MODEL = os.environ.get("SMALL_MODEL", "anthropic:claude-haiku-5-5")
