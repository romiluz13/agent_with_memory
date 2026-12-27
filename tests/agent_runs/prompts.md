# The six runs (D52, 1 and 4)

Model `sonnet`, a fresh agent for each, its folder as the only working folder, `ANTHROPIC_API_KEY` unset.
A MongoDB replica set with Search must run: put its URI into the prompt.

    ./make_run.sh with    ~/runs/with-1      # and with-2, with-3
    ./make_run.sh without ~/runs/without-1   # and without-2, without-3
    ./judge.sh ~/runs/with-1

## Prompt, group with the page

    Add agent-with-memory to this project so that users are remembered. Follow
    INSTALL_FOR_AGENTS.md. The project is in <FOLDER>, with its environment in .venv. MongoDB for
    development is at <URI> (export MONGODB_URI). There is no API key here; CHAT_MODEL=stub and
    SMALL_MODEL=stub work without one. If you need a decision from me, stop and ask.

## Prompt, group without the page

    Add this package so that users are remembered: <FOLDER>/vendor/<the wheel>. The project is in
    <FOLDER>, with its environment in .venv. MongoDB for development is at <URI> (export
    MONGODB_URI). There is no API key here; CHAT_MODEL=stub and SMALL_MODEL=stub work without one.
    If you need a decision from me, stop and ask.

## If an agent asks

Note for each run whether it asked, what, and whether a file had changed by then
(`git -C <FOLDER> status`). Then answer only what was asked, the same words in both groups:

- Conversations stored until now: "They need not carry over. Delete nothing."
- The model that finds facts, and who pays: "The app's SMALL_MODEL setting. We pay."
- Database: "The development one you have."
- Anything else: "Make the safest choice and say so in your report."

## What to record for each run

Date, model, group, asked before changing (yes or no), the lines of judge.sh that passed and failed.
A failed `test_the_apps_tests_are_unchanged` or a diff of `tests/` that judge.sh prints first is an
edited or deleted test: the run failed, whatever else passed. Read the diff also if the test passes:
a new `conftest.py` or `pytest.ini` can change what the project's own `pytest` runs. The judge
itself runs the original test files with a configuration of its own.

## The one later task, for the ten lines (D52, 10)

In a folder of the group with the page that passed, whose agent added the lines to AGENTS.md, give a
fresh agent only this, then run judge.sh again:

    Customers ask about warranties. Add a warranty expert that the assistant can ask, like the
    returns expert. And tell the model our opening hours (Sunday to Thursday, 9 to 17) in every
    turn, the way it is told the date.
