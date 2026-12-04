# DevPilot

An autonomous coding agent for GitHub. Give it a repository and an issue: it explores the code,
plans a fix, waits for your approval, writes the change, runs the tests in a sandbox, reviews its
own diff, and opens a draft pull request.

```text
Issue → Explore & plan → Approve → Implement → Verify → Review → Draft PR
```

## Example

On [gravitype](https://github.com/kanakOS01/gravitype), issue *"Add a Nord Light theme"* (abridged):

```text
            planning  Exploring the repository and planning with OpenAI.
                       1/15  read gravitype/tui/styles/themes/nord.tcss (lines 1–10 of 10)
                       2/15  listed gravitype/tui/styles/themes → 8 files
                       3/15  searched "nord|theme|light" → 89 matches
                       9/15  read gravitype/tui/widgets/screens.py (lines 160–200 of 251)
   awaiting_approval  Plan ready. No files have been changed. 138,919 tokens so far.

Implementation plan
  1. gravitype/tui/styles/themes/nord_light.tcss: create a new theme file with Nord Light colors …
  2. gravitype/tui/widgets/screens.py: Add a new option ("Nord Light", "nord_light") to the theme …
  3. README.md: Update the theme list and documentation to mention the new Nord Light theme.

Nothing has been written yet. [y] approve  [r] re-plan  [N] reject
Approve this plan? [y/r/N]: y
        implementing  Implementing the plan with OpenAI.
                       1/40  read gravitype/tui/styles/themes/nord.tcss (lines 1–10 of 10)
                      12/40  created gravitype/tui/styles/themes/nord_light.tcss (10 lines)
                      13/40  edited gravitype/tui/widgets/screens.py (+1 −0 lines)
                      14/40  edited README.md (+1 −1 lines)
                      15/40  finish ✓
           verifying  Running the repository's tests in a sandbox.
                      Sandboxed tests passed in python:3.12-slim — 381 passed in 42.19s
```

It then reviews its own diff, revises once if the review raises a concern, and opens a draft PR.

## How it works

The model is not handed a fixed set of files. It investigates the repository with read-only tools
(`list_files`, `search`, `read_file`), the way an engineer would, and submits a plan in which every
step names a file that exists or says it creates one. Nothing is written until you approve.

Once approved, it implements the plan with `edit_file` (replace code that appears exactly once) and
`create_file` (only the new files the plan names). A new file is refused until the model has read an
existing file of the same kind, whose format it must follow. Edits tolerate indentation slips but never land in the
wrong place, and finishing is refused until every planned file has been changed — or, if reading it
showed no change is needed, skipped with a reason that the review and the pull request both show.
An edit that only adds comments to a planned file, while the real change is elsewhere, is undone
and refused: the file must get a real change or be skipped.

## Features

- **Human approval** before any file is written — approve, reject, or re-plan with feedback
- **Agentic exploration** — the model searches and reads for itself, guided by a keyword hint
- **Anchored edits** — existing files are changed in place, never regenerated
- **Sandboxed tests** in Docker on a copy of the repository, without your environment, your
  credentials, your files, or the clone that git on the host reads
- **Self-correction** — one debugging pass on failing or hanging tests (pointed at the tests it wrote
  when those are what fail), one revision on review concerns
- **Token limit per run**, with the count shown after each phase and saved in the run history
- **OpenAI or OpenRouter**, switched with one setting
- **Full run history** in SQLite, with a live, readable progress display

## Architecture

```text
cli.py            commands and live progress
orchestrator.py   the state machine: plan, approve, implement, verify, review, PR
├── agent.py        the tool loop the model runs in
│   └── tools.py      list_files, search, read_file, edit_file, create_file
├── llm.py          provider switch, model calls, retries, token counting
├── workspace.py    cloning, anchored edits, verification, commits
│   └── sandbox.py    Docker test runner
├── github.py       issues and pull requests
└── store.py        SQLite run history
```

## Tech stack

Python · Typer · Rich · SQLite · Docker · OpenAI / OpenRouter · GitHub REST API · pytest

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
devpilot init
```

Add your keys to `~/.dev-pilot/.env`:

```text
GITHUB_TOKEN=...          # needs permission to push branches and open pull requests
OPENAI_API_KEY=...        # or OPENROUTER_API_KEY, matching the selected provider
```

Docker must be running for the tests to run. Without it, verification is reported as skipped:
the repository's tests never run outside a container.

## Usage

```bash
devpilot run https://github.com/owner/repo --issue 42
devpilot history
devpilot show <run-id>
devpilot clean
```

## Evaluations

Unit tests use a scripted model, so they show the code follows its rules but not what a real
model does with them. `devpilot eval` runs fixed issues from [evals/cases.toml](evals/cases.toml)
against the real model, on a pinned commit, approves each plan automatically, and checks the
result. Nothing is pushed and no pull request is opened.

```bash
devpilot eval                          # every case
devpilot eval --case level-in-header   # one case
devpilot eval --case level-in-header --repeat 3   # the model can answer differently each time
```

Every case checks the expected outcome, a token ceiling, and that no file had more than three
failed edits in a row. A finished change must also pass its tests and contain no edits that change
no behaviour, no weakened tests and no secrets. Cases can add their own checks: files that must
or must not change, text a file must contain, and new files that must follow the format of the
files beside them. Each case costs a real run's tokens (about 100,000–350,000); results are
saved under `~/.dev-pilot/evals/`.

## Settings

All optional, in `~/.dev-pilot/.env` or the environment:

| Setting | Default | Meaning |
|---|---|---|
| `DEVPILOT_PROVIDER` | `openai` | `openai` or `openrouter`; overrides `PROVIDER` in `src/devpilot/llm.py` |
| `DEVPILOT_MODEL` | `gpt-4.1` / `openrouter/free` | the model to use with the selected provider |
| `DEVPILOT_MAX_TOKENS` | `2000000` | stop a run after this many tokens; `0` for no limit |

A typical run uses about 200,000–300,000 tokens. If the limit is reached before the change has
passed its tests, the run stops; after that, the review is skipped and the pull request still opens.

## Safety

The tests run the target repository's own code, so they only ever run in a container — never on
your machine, even when Docker is missing. The container gets no host environment, no extra
privileges, and capped memory, CPU and processes. It does have network access, which installing
dependencies needs; on Docker Desktop that can include services running on your machine.

The container works on a copy of the files without any `.git` folder, so nothing it writes can
reach the clone that git on your machine reads. Git on the host also runs with hooks, filesystem
monitors and nested-repository checks turned off, and treats every path as a literal file name.
The model's tools cannot read or write outside the clone or inside `.git`.

## License

MIT
