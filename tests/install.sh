#!/bin/sh
# Installs the package as the README says, from a tag of a clone, into an empty environment, and
# runs the code of the README and docs/ there. Needs uv and MongoDB, no key. Usage: tests/install.sh
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git clone -q "$root" "$work/clone"
git -C "$work/clone" tag install-check # In the clone only.
uv venv -q "$work/env"
uv pip install -q --python "$work/env/bin/python" \
  "agent-with-memory @ git+file://$work/clone@install-check" langchain-anthropic pytest

# Away from the sources, so that only the installed package can be imported.
mkdir "$work/run" "$work/run/tests"
cp -r "$work/clone/README.md" "$work/clone/docs" "$work/run"
cp "$work/clone/tests/conftest.py" "$work/clone/tests/test_readme.py" "$work/run/tests"
cd "$work/run" # The links to other files of the repository are for its own tests.
unset PYTHONPATH
"$work/env/bin/python" -m pytest -q -p no:cacheprovider tests/test_readme.py \
  --deselect tests/test_readme.py::test_every_link_to_a_file_of_the_repository_finds_it_and_its_heading
"$work/env/bin/python" -c 'import agent_with_memory as m; print("installed at", m.__file__)'
