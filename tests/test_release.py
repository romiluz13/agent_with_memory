"""One release, one tag: the version, the install line and every link to the repository agree."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
TAG = "v" + re.sub(r"\.dev\d+$", "", PROJECT["version"])
ADDRESS = PROJECT["urls"]["Repository"]
INSTALL = f'pip install "{PROJECT["name"]} @ git+{ADDRESS}@{TAG}" langchain-anthropic'
# The three places that a reader installs from.
PAGES = ("README.md", "INSTALL_FOR_AGENTS.md", "site/index.html")


def test_the_version_the_tag_the_install_lines_and_the_guide_agree() -> None:
    for name in PAGES:
        text = (ROOT / name).read_text()
        assert text.count(INSTALL) == 1, name
        assert text.count("pip install") == 1, f"{name} has a second way to install"
        # The name on PyPI is not ours, and `uv add` writes the bare name.
        assert "not from PyPI" in text, name
    for page in [*(ROOT / name for name in PAGES), *(ROOT / "docs").glob("*.md")]:
        tags = re.findall(
            r"(?:blob/|agent_with_memory/|agent_with_memory@)(v\d[\w.]*)", page.read_text()
        )
        assert set(tags) <= {TAG}, page.name
        bare = r"(add|install) [\"']?" + PROJECT["name"] + "(?! @)"
        assert not re.search(bare, page.read_text()), page.name
    assert f">{TAG.removeprefix('v')}</span>" in (ROOT / "site/index.html").read_text()
