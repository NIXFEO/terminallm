# Working on TerminaLLM

Notes for AI coding agents (and people) changing this repository. User-facing documentation is in `README.md`.

## What this is

TerminaLLM is an agent CLI for Amazon Bedrock: `terminallm` (or `tllm`) started in a folder lets a model read, search and edit files, run commands, fetch pages and call MCP tools there, with the user's approval. Python 3.11+, built on the Bedrock Converse API. The default model is `us.amazon.ergo-1.0`, but nothing may depend on one model.

## Commands

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check .          # must be clean
pytest                # must pass; no AWS account or network needed
terminallm --version
```

The virtual environment holds absolute paths: recreate it if the folder is moved or renamed. The `terminallm` and `tllm` commands of the environment are written when the package is installed: after a change of `[project.scripts]` (0.19.4 moved them to `terminallm/__main__.py`), run `pip install -e ".[dev]"` again.

## Layout

| File | Role |
|---|---|
| `terminallm/__main__.py` | What the commands start: it loads the rest from inside `main`, so that Ctrl+C pressed while it loads ends the command with one line. It loads nothing itself, and holds the handler of Ctrl+C while the rest loads: a key that a loading module loses still ends the command |
| `terminallm/cli.py` | Arguments, `AppState`, REPL, slash commands, print mode, MCP start-up |
| `terminallm/config.py` | The settings file and the settings folder: where it is, who may read what is in it, how its files are read and written |
| `terminallm/agent.py` | Agent loop, history invariants, compaction |
| `terminallm/bedrock.py` | Converse client: streaming assembly, errors, model listing |
| `terminallm/tools.py` | `ToolBox` (all built-in tools), `Permissions`, `PermissionStore` |
| `terminallm/web.py` | Page fetching for `web_fetch`, with the public-address check |
| `terminallm/mcp_client.py` | MCP configuration and the background event loop |
| `terminallm/mcp_oauth.py` | OAuth sign-in for remote MCP servers: token file, local callback |
| `terminallm/doctor.py` | `terminallm doctor`: set-up checks, each with what to do when it fails |
| `terminallm/update.py` | `terminallm update`: asks PyPI for the latest version and says how to get it; installs nothing. Also the command that adds a package next to this copy |
| `terminallm/pricing.py` | Cost estimates from the user's own prices (`prices` in the settings); no built-in price list |
| `terminallm/hooks.py` | The user's hooks: `hooks.json`, commands run around tool calls |
| `terminallm/skills.py` | SKILL.md discovery, custom commands, instruction files, system prompt |
| `terminallm/memory.py` | Per-project sessions, summaries, and the conversations kept for `--continue` and `/resume` |
| `terminallm/turnlog.py` | `logs/turns.log`: one line for each message of a session, how it ended and after what |
| `terminallm/export.py` | `/export`: the conversation as a Markdown file in the working directory |
| `terminallm/ui.py` | All terminal rendering and input (Rich, prompt_toolkit) |
| `terminallm/builtin_skills/` | Built-in skills, one `SKILL.md` each |
| `tests/` | pytest; `conftest.py` has the fake Bedrock client |

## Rules that must keep holding

1. **Conversation history is always valid.** Whenever `Agent.send` returns or raises (including Ctrl+C), every `toolUse` has its `toolResult`, roles alternate, and no text block is empty. `tests/test_agent.py::assert_valid_history` checks this; use it in new agent tests. A streamed answer counts once its end has come: until then it is a `BrokenAnswer`, nothing of it goes in the history or is run, and `Agent._ask` sends the same request again. The other errors that are worth another try are in `bedrock.passing`.
2. **File tools stay inside the working directory.** Resolve every path with `ToolBox.safe_path`.
3. **Anything with side effects asks first.** File changes, shell commands, web requests, MCP tool calls and starting a project's MCP server go through `Permissions.approve`. Plan mode refuses file changes even in `auto` mode. At the question, an approval is a letter the user types: no approval question has an answer by default (`ui.ask_permission`; an `ApprovalRequest` cannot name one), so Enter alone approves nothing and refuses nothing. The question at the limit of model calls (`ui.ask_to_go_on`) is answered the same way. It is asked only in an interactive session whose input is a terminal. A command the user types themselves (`/undo`, `/export`, `terminallm update`) is its own approval; none of them ever runs unasked (there is no update check at start-up).
4. **A repository cannot grant itself anything.** Saved permissions, approvals and hooks live under the user's `~/.terminallm`, never in the project. A project's `.mcp.json` cannot ask for an OAuth sign-in. Project-provided content (`.mcp.json`, `.terminallm/skills`, `TERMINALLM.md`, `AGENTS.md`) is untrusted input.
5. **No credentials, ever.** The tool does not read, write or store AWS credential files; it uses the standard credential chain. What it shows from those files: the names of the profiles, as the AWS library lists them (`bedrock.profile_names`) or as one profile names the one it takes a role from (`bedrock._profile_that_signs_in`), and what the AWS library itself quotes in an error message (the session name of an `aws login` profile, the name of another profile). No secret in code, tests, logs or config. The one thing stored is what the user signed in to themselves: OAuth tokens of their own remote MCP servers, in `~/.terminallm/mcp-tokens.json`, owner-only, never printed or logged.
6. **Model-agnostic.** Use Converse features generically. Do not send fields only some model families accept (for example `toolResult.status`); optional features such as `prompt_caching` are opt-in.
7. **Tool results are bounded** (`MAX_RESULT_CHARS`) and failures are returned to the model as text starting with `Error:`, never raised into the loop.
8. **English** for code, UI text and documentation.

## Conventions

- New behaviour comes with a test. Tests never call AWS: use `make_client` from `tests/conftest.py`. The autouse fixture points `TERMINALLM_HOME` at a temporary folder; never touch the real one. To limit a patch to part of a test, use `with monkeypatch.context()`, never `monkeypatch.undo()`, which also undoes what fixtures set. Loading `tests/conftest.py`, from a script of your own too, points `TERMINALLM_HOME`, the home folder and the two AWS files (`AWS_CONFIG_FILE`, `AWS_SHARED_CREDENTIALS_FILE`) at a temporary folder for the run, and removes `AWS_BEARER_TOKEN_BEDROCK`, `AWS_PROFILE` and `AWS_DEFAULT_PROFILE` from its environment, and `FORCE_COLOR` and `TTY_COMPATIBLE`, which would put colours in what the tests look at. The suite hides the real terminal from the code under test, with `pytest -s` too: a test that needs a keyboard makes a pseudo-terminal of its own, as `tests/test_approval_prompt.py` does, and is skipped on Windows. A test that needs the shells of Windows (cmd.exe, PowerShell) runs only there. Every test also runs with `TERM` set to an ordinary terminal and with a prompt_toolkit input that reads nothing: a test about a `dumb` terminal sets `TERM` itself.
- Adding a tool: spec + `ToolBox` method + registration in `ToolBox.__init__`, raise `ToolError` for failures, document it in the README tools table. A file of the project is written with `ToolBox._write`: whole, or left as it was, and remembered for `/undo`. Ask whether a file is there with `tools._is_there`: `Path.exists` answers no for what is in a folder that is closed, from Python 3.14 on.
- UI text lives in `ui.py`; `tools.py` and `agent.py` do not print. The one exception is the line `__main__.py` writes when Ctrl+C is pressed while the rest loads: `ui.py` is not loaded yet.
- New dependencies and changes to file formats under `~/.terminallm` are discussed first.
- What the tool writes under `~/.terminallm` is for its owner only (macOS, Linux): make a folder there with `config.private_dir`, write a JSON file with `config.write_json_atomic`, make any other file with `config.file_mode()`, and name a new file in `config.kept_files`. The rule and its exceptions (Windows, the folder of someone else) are in `config.ours`. A file that a save reads and puts back whole goes in `config._saved_whole` as well, with the kind of thing it holds, and is read with `config.read_json`, by the save too: it raises where the file is damaged or cannot be read, and the save stops there, so that what the file holds is never written over. A save puts its own change in what the file holds at that moment, never back what was loaded when the session started. A command that is not allowed to read one of these files is refused (`config.closed_to_us`); what else is wrong with them is said at the start of a session (`config.damage_report`). `mcp-tokens.json` is not one of them: when it is damaged, the user signs in again.
- `logs/turns.log` says how each message ended, and nothing of what was said: no text, no path, no command, no message of an error (AWS puts the account and the identity in some). A word added to its lines is explained in `docs/TROUBLESHOOTING.md`.
- What cannot be read, written or shown never ends a session: catch the error where the file is used, and say with `ui.print_warning` or `ui.print_error` what was not done, and why. An error nobody expected does not end one either: `cli.send`, `cli.compact` and the loop of `cli.run_interactive` say it, and the session goes on. A file of the user's that is not found may be behind a link that leads nowhere, which is not the same as no file: ask `config.leads_nowhere`.
- The MCP SDK is version 2 (`from mcp import Client`, snake_case fields). Check the installed package rather than assuming the v1 API.
- Bump `terminallm/__init__.py` `__version__` for user-visible changes; the release workflow requires the git tag to match it.

## Trying it for real

Live runs call Bedrock and cost tokens; keep prompts small. Use a scratch folder and a scratch settings folder so real settings and memory are untouched:

```bash
mkdir -p /tmp/tllm-try /tmp/tllm-home && cd /tmp/tllm-try
TERMINALLM_HOME=/tmp/tllm-home terminallm -p "List the files here"
```

`TESTING.md` has the manual checklist.
