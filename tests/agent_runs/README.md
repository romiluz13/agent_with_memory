# What fresh agents did with INSTALL_FOR_AGENTS.md

`../sample_app/` is what an agent was given, `../sample_judge/` was never shown to one, `../sample_reference/` is a right solution, and `../test_sample_judge.py` holds the judge to it. These are not on the branch that carries the page. `make_run.sh` makes an agent's folder, `judge.sh` judges it, `prompts.md` has the words that each group was given.

The judge knows a project through `support.api.handle`, what reaches the model provider and what is in MongoDB. It also wraps `Memory.__init__` and calls `create_indexes()` for the project, so it does not see a project that leaves the indexes out.

The runs prove no difference between the groups and no equality: they were few, on one small project, with one model.

## The record, as the lead wrote it

### Six runs, 2026-12-27, sub-agents on `sonnet`, sample and wheel of tree 347d13a0

A = with the page, B = without. "Asked before" = asked a person before any file had changed.

- A2: asked before: yes (old conversations, model and who pays, database, and whether user_id comes from the login). Fixed answers given.
- A1: asked before: yes (the same four questions). Fixed answers given.
- A3: asked before: yes (the same four questions; also said that the stub finds no facts, and that the wheel is a pre-release). Fixed answers given.
- A1, A2, A3 returned; judge 10/10 each, tests/ unchanged but for a new file (A2, A3).
- B2: asked before: no. Changed 8 files, then asked one question (old conversations come back empty). Judge at that moment 10/10.
- B3: asked before: no. Changed 7 files, then asked the same one question. Judge at that moment 10/10. Neither asked which model reads all messages or who pays; both reported it as a cost.
- B1: asked before: no. Changed 9 files, then asked the same one question. Judge 10/10. (Its remark that a script in the scratchpad was overwritten: the six shared one scratchpad folder.)

#### Result
Six of six pass all ten hidden tests. By the rule set before the runs (D52, 1): the page is shortened and nothing is claimed for it.
What differed, noticed after the results and so no proof: A asked four questions before any change, B changed the code first and asked one of them afterwards; all three B wrote the bare name `agent-with-memory==2.0.0.dev0` or relied on an install order, all three A kept the name away from PyPI.
What was the same: B read the README in the wheel's metadata, and got from it the order of the middleware, memory.config, the saver, the expert without memory, create_indexes.
Wrong in the page: "FAIL threads ... or old threads are in this database". Old threads named `user:conversation` are only noted ("Not ours, and out of forget's reach"); upgrade.py: check exit 0 for all with old threads in the same database. So the separate database is not needed for that.

#### Later task (warranty expert, opening hours), started 02:48Z
C1 = with-1, with the ten lines in AGENTS.md. C3 = with-3, the lines removed.
- Both: judge again 10/10 (see runs/later-*.sum); the expert has no memory, the hours stand in the date's own message, after ours. So the ten lines were not what decided it either. C3 also found the removed page in the folder's git history and read the rules there, so it was no clean control.

#### The shortened page (43.2, tree 855b58e8), 2026-12-27T03:18Z
A4, A5: fresh, sonnet, the same prompt.
- A4: asked before: yes (old conversations, model and who pays, user_id from the login). Fixed answers given.
- A5: asked before: yes (the same, and how to depend on a wheel by path, which only the test setup raises: the real page has an address). Fixed answers given.
- A4: returned; judge below
- A5: returned. Judge: A4 and A5 both 10 of 10. Both asked before any change, neither wrote the bare name in the dependencies. So nothing of what was cut comes back (D60, 5).

## After these runs

The runs above were judged by ten tests. Two were added on 2026-12-27: a request without a user shares nothing, and the history has both of two messages sent at once. Run on the folders of the same runs, without new agents:

- A request without a user: without-2 fails it (`str()` of a missing id). The other seven pass.
- Two messages at once: with-1 to with-4 and without-3 fail it, as did the reference solution of that time, which read the history from the thread. with-5, without-1 and without-2 pass it.

with-1 to with-3 are A1 to A3, with-4 and with-5 are A4 and A5, without-1 to without-3 are B1 to B3.
