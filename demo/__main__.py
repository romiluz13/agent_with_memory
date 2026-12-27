"""`uv run --no-dev demo`: MongoDB in Docker, scripted replies, real memory, one page.

`--claude` has Claude reply and extract, and `--atlas` stores in your own Atlas.
"""

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from actions import Demo
from pymongo import MongoClient
from pymongo.errors import ConfigurationError, ConnectionFailure, PyMongoError
from scripted import SCRIPTED, Talker
from web import Server

from agent_with_memory import Memory

PORT = 8765
COMPOSE = ["docker", "compose", "-p", "agent-with-memory-demo"]
FILE = ("-f", str(Path(__file__).parent / "compose.yaml"))


def ignored(environment: Mapping[str, str], read: Collection[str] = ()) -> tuple[str, ...]:
    names = (n for n in environment if n.endswith("_API_KEY") or n == "MONGODB_URI")
    return tuple(sorted(n for n in names if n not in read))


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


def options(arguments: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="demo", description="One page on agent_with_memory.")
    claude = "Claude replies and extracts, with your ANTHROPIC_API_KEY. It costs money."
    atlas = "Store in your Atlas, at MONGODB_URI, and search by meaning too."
    parser.add_argument("--claude", action="store_true", help=claude)
    parser.add_argument("--atlas", action="store_true", help=atlas)
    return parser.parse_args(arguments)


def talking(asked: argparse.Namespace, anthropic: Mapping[str, str]) -> Talker:
    talker = SCRIPTED
    if asked.claude:
        try:
            from models import claude
        except ImportError:
            sys.exit("Claude needs more packages: uv run --no-dev --group claude demo --claude")
        talker = claude(os.environ["ANTHROPIC_API_KEY"], **anthropic)
    if asked.atlas:
        where = (
            "Your messages, the replies and the facts are stored in your Atlas. Voyage AI makes "
            "vectors of the facts there, and of each message once you have more than 20 facts. "
            "That can cost you money."
        )
        return replace(
            talker,
            notice=f"{talker.notice} {where}",
            out_of_reach=f"{talker.out_of_reach} Nor what Voyage AI has received.",
        )
    if asked.claude:
        words = "Search by words. Search by meaning needs Atlas."
        return replace(talker, notice=f"{talker.notice} {words}")
    return talker


def main(arguments: Sequence[str] = (), **anthropic: str) -> None:
    """`anthropic` is for the tests: `url`, of a server that stands in for Anthropic's."""
    asked = options(arguments)
    needed = {"ANTHROPIC_API_KEY": "claude", "MONGODB_URI": "atlas"}
    read = [name for name, flag in needed.items() if getattr(asked, flag)]
    for name in read:
        if not os.environ.get(name):
            sys.exit(f"--{needed[name]} needs {name} in the environment. Nothing was started.")
    if not_read := ignored(os.environ, read):
        why = "" if read else ", because the demo sends nothing anywhere"
        print(f"Ignored{why}: {', '.join(not_read)}")
    talker = talking(asked, anthropic)
    remove = f"{' '.join(COMPOSE)} down -v"
    stop = f"If MongoDB's container was made, it is still there. Remove it with its data: {remove}"
    # Each way has its own data, so that nothing typed to the script is ever sent to Claude.
    name = "agent_with_memory_claude" if asked.claude else "agent_with_memory_demo"
    try:
        uri = os.environ["MONGODB_URI"] if asked.atlas else start_mongodb()
        # What is after the password and before the database, so that neither is shown.
        host = uri.partition("://")[2].rpartition("@")[2].split("/")[0].split("?")[0]
        if asked.atlas:
            if "@" not in uri:  # What stands for the host may then be a password that was cut.
                host = "your MONGODB_URI"
            print(f"Storing in your database {name} at {host}.", flush=True)
        try:
            # For a whole operation, retries included: a paused container is said after this long.
            client = MongoClient[dict[str, object]](uri, timeoutMS=5000)
            memory = Memory(client[name]["memory"], "voyage-4" if asked.atlas else None)
            memory.create_indexes()
        except TimeoutError as why:
            sys.exit(f"The search indexes are not ready. {why}. Run the command again.")
        except ConnectionFailure:
            sys.exit(f"Cannot reach the database at {host}. Is it running, and may you connect?")
        except ConfigurationError:  # Also a name that does not exist.
            sys.exit(f"Cannot use the address of the database at {host}. Is MONGODB_URI right?")
        except (PyMongoError, ValueError) as why:  # Their words may hold the address.
            refused = f"The database at {host} refused the demo ({type(why).__name__})."
            check = "Check the user, what the user may do, and how many search indexes your cluster"
            sys.exit(f"{refused} {check} allows.")
        demo = Demo(memory, client[name]["stopped"], talker=talker)
        server = listen(demo, PORT)
        print(f"\nOpen http://127.0.0.1:{server.server_port}\nStop with Ctrl-C.", flush=True)
        server.serve_forever()
    except (KeyboardInterrupt, Exception, SystemExit) as why:
        if not asked.atlas:
            print(f"\n{stop}")
        if not isinstance(why, KeyboardInterrupt):
            raise


if __name__ == "__main__":
    main(sys.argv[1:])
