"""The README's Python code, run as written: only the model and the database are the tests' own."""

import re
from pathlib import Path
from typing import Any

from conftest import MONGODB_URI, Document, ScriptedModel
from pymongo.database import Database

README = Path(__file__).parents[1] / "README.md"
URI = "mongodb://127.0.0.1:27017/?directConnection=true"


def test_the_readme_code_runs_as_written(db: Database[Document]) -> None:
    code = "".join(re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL))
    assert URI in code and '"my_app"' in code, "the code would use a real database"
    model = ScriptedModel(messages=iter(["ok"] * 9))
    names: dict[str, Any] = {"model": model}

    exec(code.replace(URI, MONGODB_URI).replace('"my_app"', repr(db.name)), names)

    names["client"].close()
    assert "I live in Paris." in model.requests[1][-1].text
    assert names["asked"].receipt.search == "text"
    assert [memory.newest for memory in names["asked"].receipt.memories] == [1]
    rome, paris = names["rome"], names["paris"]
    assert (rome.text, paris.text) == ("I live in Rome.", "I live in Paris.")
    assert [change.replaced_by for change in paris.changes] == [rome.id, None]
