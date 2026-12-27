# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright==1.63.*"]
# ///
"""Records demo.gif and still.png from the running demo, with this computer's Chrome and ffmpeg.

    uv run --no-dev demo                     # in one terminal
    uv run docs/demo/record.py               # in another. It starts the demo over.

It fails if a step does not show what it expects. It writes the number of documents that hold the
words into the README, where the alternative text of the recording says it.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import Locator, Page, expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
HERE = Path(__file__).parent
# Little wider than GitHub shows a README, so that the words stay readable there.
SIZE = {"width": 900, "height": 980}
SECONDS = 24.0
CAPTION = """
    #caption { flex: none; background: #20344a; color: #fff; padding: 11px 24px;
               font: 640 21px/1.3 var(--font); }
"""


class Film:
    def __init__(self, page: Page, folder: Path) -> None:
        self.page, self.folder = page, folder
        self.frames: list[tuple[Path, float]] = []
        self.still: Path | None = None

    def frame(self, seconds: float) -> None:
        path = self.folder / f"{len(self.frames):03}.png"
        self.page.screenshot(path=path)
        self.frames.append((path, seconds))

    def caption(self, text: str) -> None:
        self.page.evaluate(
            """(text) => {
                const bar = document.querySelector('#caption') ?? document.body.appendChild(
                    Object.assign(document.createElement('p'), { id: 'caption' }));
                bar.textContent = text;
            }""",
            text,
        )

    def click(self, target: Locator, seconds: float = 0.45) -> None:
        """Show what is about to be pressed, then press it."""
        target.evaluate("e => e.style.outline = '5px solid #ffb3c4'")
        self.frame(seconds)
        target.evaluate("e => e.style.outline = ''")
        target.click()

    def type(self, field: Locator, text: str, seconds: float) -> None:
        for end in [*range(8, len(text), 8), len(text)]:
            field.fill(text[:end])
            self.frame(seconds / (len(text) // 8 + 1))

    def save(self) -> None:
        total = sum(seconds for _, seconds in self.frames)
        # The last picture takes what is left, so that the film is as long as it says.
        last, seconds = self.frames[-1]
        self.frames[-1] = (last, seconds + SECONDS - total)
        assert self.frames[-1][1] > 2, f"the steps take {total:.1f} s, too long for {SECONDS} s"
        listed = "".join(f"file '{path}'\nduration {length:.3f}\n" for path, length in self.frames)
        frames = self.folder / "frames.txt"
        frames.write_text(f"{listed}file '{last}'\n")
        shrink = "fps=10,split[a][b];[a]palettegen=max_colors=64:"
        shrink += "stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
        ffmpeg = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(frames)]
        subprocess.run([*ffmpeg, "-vf", shrink, "-t", str(SECONDS), HERE / "demo.gif"], check=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(self.still), HERE / "still.png"],
            check=True,
        )
        size = (HERE / "demo.gif").stat().st_size
        assert size <= 2_000_000, f"demo.gif is {size} bytes, more than 2 MB"
        print(f"demo.gif: {SECONDS:.0f} s, {len(self.frames)} pictures, {size / 1e6:.2f} MB")


def button(page: Page, name: str) -> Locator:
    return page.get_by_role("button", name=name, exact=True)


def tell_readme(before: str) -> None:
    """The one place in words where the number of the recording stands."""
    readme = HERE.parents[1] / "README.md"
    text, found = re.subn(r"falls from \d+ to 0", f"falls from {before} to 0", readme.read_text())
    assert found == 1, f"the README says the number {found} times"
    readme.write_text(text)


def record(page: Page, film: Film) -> str:
    page.goto(URL)
    expect(page.locator("#notice")).to_contain_text("scripted here")
    button(page, "Start over").click()
    with page.expect_event("load"):  # The page loads itself again.
        button(page, "Delete all").click()
    expect(page.locator("#facts")).to_contain_text("Nothing yet")
    expect(page.locator("#turns")).to_contain_text("is empty")
    page.add_style_tag(content=CAPTION)

    film.caption("Tell the agent something about yourself.")
    film.frame(1.2)
    film.click(button(page, "At home we eat vegetarian, but I eat fish."), 0.7)
    expect(page.locator("#facts .fact")).to_have_text("I am vegetarian.")
    page.wait_for_timeout(700)
    film.caption("It is saved as a fact. Here it is wrong, on purpose.")
    film.frame(2.0)

    film.click(button(page, "New conversation"))
    film.caption("A new conversation. The agent knows only what memory sends it.")
    film.click(button(page, "What can I eat?"))
    expect(page.locator(".used")).to_contain_text("“I am vegetarian.” Saved in Conversation 1")
    expect(page.locator(".reply")).to_contain_text("I am vegetarian.")
    page.wait_for_timeout(700)
    film.caption("The agent gets it.")
    film.frame(2.8)

    film.caption("Wrong? Correct it in your own words.")
    film.click(button(page, "Correct"))
    film.type(page.locator("#facts input"), "I eat fish. At home we eat vegetarian.", 1.2)
    film.click(button(page, "Save correction"))
    expect(page.locator("#facts .fact")).to_have_text("I eat fish. At home we eat vegetarian.")
    page.wait_for_timeout(700)
    film.frame(1.6)

    film.click(button(page, "Forget…"))
    expect(page.locator("#facts h3")).to_contain_text("Forget")
    before = page.locator(".count strong").inner_text()
    assert int(before) > 5, f"only {before} documents hold the words"
    expect(page.locator(".slips i:not(.hole)")).to_have_count(int(before))
    film.caption(f"Before you forget: the {before} documents that hold it, and what goes.")
    film.frame(3.4)
    film.still = film.frames[-1][0]
    film.click(button(page, "Forget, replies too"), 0.7)
    expect(page.locator("#facts h3")).to_have_text("Forgotten")
    film.caption("Counted again in the raw database. Logs and backups are not reached.")
    expect(page.locator(".count strong")).to_have_text("0")
    expect(page.locator(".count s")).to_have_text(before)
    expect(page.locator(".slips i.hole")).to_have_count(int(before))
    film.frame(3.2)

    film.click(button(page, "Ask again: What can I eat?"))
    expect(page.locator(".reply")).to_contain_text("Memory sent me no facts about you.")
    page.wait_for_timeout(700)
    film.caption("Asked again: the agent no longer gets the fact.")
    film.frame(0)
    return before


with sync_playwright() as playwright, tempfile.TemporaryDirectory() as folder:
    chrome = playwright.chromium.launch(channel="chrome")
    # The page allows no style from elsewhere, and the caption is the film's own.
    page = chrome.new_page(viewport=SIZE, bypass_csp=True)
    page.set_default_timeout(8000)
    film = Film(page, Path(folder))
    before = record(page, film)
    film.save()
    tell_readme(before)
    chrome.close()
