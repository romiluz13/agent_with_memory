"""The landing page in site/, read as files. tests/page/ holds what needs a browser."""

import gzip
import json
import re
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).parent.parent
SITE = ROOT / "site"
PAGE = (SITE / "index.html").read_text()
RUN = json.loads((SITE / "run.json").read_text())
README = (ROOT / "README.md").read_text()
VOID = {"br", "img", "input", "link", "meta", "source", "wbr"}


class Element:
    def __init__(self, tag: str, attributes: dict[str, str], parent: "Element | None") -> None:
        self.tag, self.attributes, self.parent = tag, attributes, parent
        self.children: list[Element | str] = []

    @property
    def classes(self) -> list[str]:
        return self.attributes.get("class", "").split()

    @property
    def text(self) -> str:
        return "".join(c if isinstance(c, str) else c.text for c in self.children)

    def all(self) -> list["Element"]:
        inner = [c for c in self.children if isinstance(c, Element)]
        return [self, *(e for child in inner for e in child.all())]


class Tree(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.root = self.open = Element("", {}, None)
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        element = Element(tag, {name: value or "" for name, value in attrs}, self.open)
        self.open.children.append(element)
        if tag not in VOID:
            self.open = element

    def handle_endtag(self, tag: str) -> None:
        assert self.open.tag == tag, f"</{tag}> closes <{self.open.tag}>"
        assert self.open.parent
        self.open = self.open.parent

    def handle_data(self, data: str) -> None:
        self.open.children.append(data)


ELEMENTS = Tree(PAGE).root.all()


def marked(attribute: str) -> list[Element]:
    return [e for e in ELEMENTS if attribute in e.attributes]


def recorded(path: str) -> int:
    """A count of run.json by its path, such as "ours.before.fact"; of several kinds, the total."""
    value: Any = RUN
    for part in path.split("."):
        value = value.get(part, 0)
    return sum(value.values()) if isinstance(value, dict) else value


def test_each_number_equals_the_recorded_run() -> None:
    numbers = marked("data-run")

    assert {e.attributes["data-run"] for e in numbers} >= {"removed.after", "ours.after"}
    for element in numbers:
        assert element.text == str(recorded(element.attributes["data-run"])), element.attributes


def test_no_number_stands_on_the_page_without_the_recording_behind_it() -> None:
    def loose(element: Element) -> str:
        explained = {"data-run", "data-recorded", "data-version"} & set(element.attributes)
        if explained or element.tag in {"head", "code", "pre"}:
            return ""
        return "".join(c if isinstance(c, str) else loose(c) for c in element.children)

    assert loose(Tree('<p>7 of <b data-run="x">9</b></p>').root) == "7 of "
    assert "Now look behind it." in loose(ELEMENTS[0])
    assert not re.findall(r"\d+", loose(ELEMENTS[0]))


@pytest.mark.parametrize(("stack", "way"), [("removed", "removed.after"), ("ours", "ours.before")])
def test_one_sheet_stands_for_each_document(stack: str, way: str) -> None:
    (behind,) = [e for e in ELEMENTS if e.classes == ["stack", stack]]
    sheets = [e for e in behind.all() if "sheet" in e.classes and "front" not in e.classes]

    for kind in ("message", "fact", "checkpoint", "checkpoint_write"):
        assert sum(kind in e.classes for e in sheets) == recorded(f"{way}.{kind}"), kind
    assert len(sheets) == recorded(way)
    assert all(RUN["sentence"] in e.text for e in sheets)


@pytest.mark.parametrize(("stack", "way"), [("removed", "removed.after"), ("ours", "ours.before")])
def test_the_drawing_has_a_place_for_each_document(stack: str, way: str) -> None:
    styles = (SITE / "page.css").read_text()
    (count,) = re.findall(rf"^\.{stack} {{ --count: (\d+);", styles, re.MULTILINE)
    placed = [int(n) for n in re.findall(r"\.sheet:nth-child\((\d+)\) \{ --i:", styles)]

    assert int(count) == recorded(way)
    # The front sheet is the first child, so the last document is child number count + 1.
    assert set(range(2, int(count) + 2)) <= set(placed)


def test_the_recording_is_dated_and_says_that_the_replies_are_scripted() -> None:
    (line,) = marked("data-recorded")

    assert RUN["recorded"] in line.text
    assert RUN["versions"]["langgraph"] in line.text and RUN["versions"]["mongodb"] in line.text
    said = " ".join(line.text.split())
    assert "replies and what counts as a fact are scripted" in said
    assert "not been run with a real model" in said
    assert "One message, one reply, default settings." in said
    assert "No real phone has been tried." in said


def test_the_version_tag_and_install_line_are_those_of_the_project() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    release = re.sub(r"\.dev\d+$", "", project["version"])
    (line,) = marked("data-install")
    (shown,) = marked("data-version")

    assert shown.text == release
    assert f"{project['name']} @ git+" in line.text and f'@v{release}"' in line.text
    assert line.text in README.splitlines()


def test_the_example_is_the_readmes() -> None:
    (example,) = marked("data-example")
    readme = README.split("```python\n")[1].split("```")[0].splitlines()

    assert "UserMemoryMiddleware(memory" in example.text
    assert all(line in readme for line in example.text.splitlines())


# Read on 2026-12-27. Nothing fetches it: read the page again before changing a word of this.
QUOTATION = (
    "“Messages can still appear in earlier checkpoints. To clear the thread’s saved state and "  # noqa: RUF001
    "history from the checkpointer, delete all checkpoints for the thread.”"
)
SOURCE = "https://docs.langchain.com/oss/python/langgraph/add-memory"


def said(element: Element) -> str:
    return " ".join(element.text.split())


def test_langgraphs_words_are_quoted_as_read_and_linked() -> None:
    links = {e.attributes.get("href"): said(e) for e in ELEMENTS if e.tag == "a"}

    assert links[f"{SOURCE}#manage-short-term-memory"] == QUOTATION
    assert links[f"{SOURCE}#delete-messages"] == "RemoveMessage"


def test_the_page_says_that_langgraph_alone_can_do_it_and_what_forgetting_costs() -> None:
    text = said(ELEMENTS[0])

    assert "LangGraph alone can remove them" in text
    assert "write those messages back with update_state" in text
    assert "without earlier tool calls" in text
    assert "a turn that waits for approval ends" in text
    assert "shows them to you before they go" in text
    assert "ordinary" not in PAGE.lower()


def test_the_condition_of_the_recording_stands_at_its_number() -> None:
    (count,) = [e for e in ELEMENTS if "count" in e.classes]

    assert "After LangGraph’s RemoveMessage, in this recording: one message, one reply, " in said(  # noqa: RUF001
        count
    )
    assert "4 before the delete, 4 after it." in said(count)
    assert RUN["removed"]["after_delete_thread"] == {}
    assert RUN["removed"]["messages_after_delete_thread"] == 0


def test_each_zero_stands_beside_what_forgetting_does_not_reach() -> None:
    zeros = [e for e in marked("data-run") if e.attributes["data-run"] == "ours.after"]

    assert zeros
    for zero in zeros:
        beside = zero
        while "zero-and-reach" not in beside.classes:
            assert beside.parent, "a zero that stands alone"
            beside = beside.parent
        text = " ".join(beside.text.split())
        assert "of the documents this application reads" in text
        for place in ("log", "backups", "search index", "screen", "traces", "model provider"):
            assert place in text


def test_the_page_stands_under_any_path_and_asks_no_other_host() -> None:
    loaded = [
        e.attributes[name]
        for e in ELEMENTS
        for name in ("src", "href")
        if name in e.attributes and e.tag != "a"
    ]
    styles = "".join(path.read_text() for path in SITE.glob("*.css"))
    loaded += re.findall(r"url\(['\"]?([^'\")]+)", styles)

    assert loaded
    for address in loaded:
        assert not re.match(r"(https?:)?/", address), address
        assert address.startswith("data:") or (SITE / address).is_file(), address
    (policy,) = [e for e in ELEMENTS if e.attributes.get("http-equiv") == "Content-Security-Policy"]
    assert "default-src 'self'" in policy.attributes["content"]
    assert "unsafe" not in policy.attributes["content"]
    assert not [e for e in ELEMENTS if "style" in e.attributes or e.tag == "style"]
    assert not [e for e in ELEMENTS if e.tag == "script" and e.text.strip()]


def test_the_first_paint_is_light() -> None:
    first = ["index.html", "page.css", "page.js"]

    assert sum(len(gzip.compress((SITE / name).read_bytes())) for name in first) <= 40_000
    assert (SITE / "archivo.woff2").stat().st_size <= 95_000
    assert "SIL Open Font License" in (SITE / "archivo-OFL.txt").read_text()


def test_the_demo_is_run_as_the_readme_runs_it_and_comes_before_the_install() -> None:
    (use,) = [e for e in ELEMENTS if e.attributes.get("id") == "use"]
    code = [e.text for e in use.all() if e.tag == "code"]

    assert code[0] == "uv run --no-dev demo"
    assert code[0] in README.splitlines()
    assert "memory.config(user, conversation)" in code


def test_the_social_picture_is_the_size_that_the_page_says() -> None:
    header = (SITE / "social.png").read_bytes()[:24]
    meta = {e.attributes.get("property"): e.attributes.get("content") for e in ELEMENTS}

    assert int.from_bytes(header[16:20]) == int(meta["og:image:width"] or 0) == 1200
    assert int.from_bytes(header[20:24]) == int(meta["og:image:height"] or 0) == 630
    # Crawlers need the whole address here, unlike everywhere else on the page.
    assert meta["og:image"] == "https://romiluz13.github.io/agent_with_memory/social.png"


def test_nothing_is_published_without_both_kinds_of_test() -> None:
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "pages.yml").read_text())["jobs"]
    ran = " ".join(step.get("run", "") for step in jobs["build"]["steps"])
    used = [step["uses"] for job in jobs.values() for step in job["steps"] if "uses" in step]

    assert jobs["deploy"]["needs"] == "build"
    assert "pytest tests/test_page.py" in ran and "npm test" in ran and "||" not in ran
    assert used and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", action) for action in used)


def test_what_forgetting_cannot_reach_is_said_once() -> None:
    assert " ".join(ELEMENTS[0].text.split()).count("Forgetting does not reach") == 1
