#!/bin/sh
# Makes the folder that one agent gets. Usage: make_run.sh with|without FOLDER
# FOLDER must be outside the repository and not exist. REPO is the checkout with the sample, by default this one.
set -eu
group=$1 run=$2
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
[ "$group" = with ] || [ "$group" = without ] || { echo "with or without" >&2; exit 2; }
[ ! -e "$run" ] || { echo "$run exists" >&2; exit 2; }
mkdir -p "$run"
cp -R "$REPO/tests/sample_app/." "$run/"
find "$run" -name __pycache__ -prune -exec rm -rf {} +
uv build -q --wheel -o "$run/vendor" "$REPO"
rm -f "$run/vendor/.gitignore"
wheel=$(cd "$run" && ls vendor/*.whl)
if [ "$group" = with ]; then
  # As tests/install.sh does: only the address and the tag are replaced.
  sed "s|agent-with-memory @ git+https://github.com/romiluz13/agent_with_memory@v2.0.0|./$wheel|" \
    "$REPO/INSTALL_FOR_AGENTS.md" > "$run/INSTALL_FOR_AGENTS.md"
  grep -q "pip install \"./$wheel\"" "$run/INSTALL_FOR_AGENTS.md"
fi
uv venv -q --seed "$run/.venv"
uv pip install -q --python "$run/.venv/bin/python" -e "$run[dev]"
rm -rf "$run"/*.egg-info
printf '.venv/\n__pycache__/\n*.egg-info/\n.pytest_cache/\nbuild/\n' > "$run/.gitignore"
git -C "$run" init -q && git -C "$run" add -A
git -C "$run" -c user.name=run -c user.email=run@localhost commit -qm "the project as given"
echo "$run is ready"
