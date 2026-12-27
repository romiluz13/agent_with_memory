"""`uv run --no-dev demo`: MongoDB in Docker, scripted replies, real memory, one page."""

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from actions import Demo
from pymongo import MongoClient
from web import Server

from agent_with_memory import Memory

PORT = 8765
COMPOSE = ["docker", "compose", "-p", "agent-with-memory-demo"]
FILE = ("-f", str(Path(__file__).parent / "compose.yaml"))


def ignored(environment: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(sorted(n for n in environment if n.endswith("_API_KEY") or n == "MONGODB_URI"))


def start_mongodb() -> str:
    if not shutil.which("docker"):
        sys.exit("The demo needs Docker, to run MongoDB: https://docs.docker.com/get-docker/")
    print("Starting MongoDB in Docker. The first time it downloads a large image.", flush=True)
    if subprocess.run([*COMPOSE, *FILE, "up", "-d", "--wait"]).returncode:
        sys.exit("Docker could not start MongoDB. Its own message is above: is Docker running?")
    port = subprocess.run(
        [*COMPOSE, *FILE, "port", "mongodb", "27017"], capture_output=True, text=True, check=True
    )
    return f"mongodb://127.0.0.1:{port.stdout.strip().rsplit(':', 1)[1]}/?directConnection=true"


def listen(demo: Demo, port: int) -> Server:
    try:
        return Server(demo, port)
    except OSError:  # Something else has it.
        return Server(demo, 0)


def main() -> None:
    if not_read := ignored(os.environ):
        print(f"Ignored, because the demo sends nothing anywhere: {', '.join(not_read)}")
    remove = f"{' '.join(COMPOSE)} down -v"
    stop = f"If MongoDB's container was made, it is still there. Remove it with its data: {remove}"
    try:
        # For a whole operation, retries included: a paused container is said after this long.
        client = MongoClient[dict[str, object]](start_mongodb(), timeoutMS=5000)
        memory = Memory(client["agent_with_memory_demo"]["memory"])
        memory.create_indexes()
        server = listen(Demo(memory), PORT)
        print(f"\nOpen http://127.0.0.1:{server.server_port}\nStop with Ctrl-C.", flush=True)
        server.serve_forever()
    except (KeyboardInterrupt, Exception) as why:
        print(f"\n{stop}")
        if not isinstance(why, KeyboardInterrupt):
            raise


if __name__ == "__main__":
    main()
