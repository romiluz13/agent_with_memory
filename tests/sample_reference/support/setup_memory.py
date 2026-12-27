"""Run once at each deployment: `python -m support.setup_memory`."""

from support.memory import memory

if __name__ == "__main__":
    memory.create_indexes()
