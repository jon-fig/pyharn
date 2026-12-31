# pyharn tools and MCP

**Execution is workspace-oriented.** Trusted/local execution (the default)
uses the host user's filesystem and network permissions. Workspace path checks
constrain file tools, not arbitrary Python. Optional `EXEC_SANDBOX_MODE=restricted`
wraps `run_command` in bubblewrap and fails closed when unavailable.

The selected workspace comes from `--workspace PATH` / `-C PATH`, otherwise
cwd (or the lazy `workspace/` fallback inside the source checkout). Harness
memory and sessions live outside it in the per-workspace state directory; see
[configuration](configuration.md#workspace-and-state).

Python execution, new-file writes/listings and environment operations are
served by an [MCP](https://modelcontextprotocol.io) server over stdio. Repository
discovery, search, ranged reads, patching, Git inspection and memory are native
in-process tools (`src/native_tools.py` / `src/repo_tools.py`), so they remain
available even if the MCP server cannot start. Using MCP for the remaining tools
keeps that implementation in a separate, replaceable process: the harness only
needs `tools/list` and `tools/call`.

## Server launch

`src/mcp_client.py` resolves the server command at startup:

- The console script `mcp-python-interpreter` is looked up **only inside the
  environment running the harness** (`sys.prefix`), never from `PATH` and never
  from another checkout's `.venv`. A globally installed server cannot shadow the
  project's one; if the active environment lacks the server, the bridge says how
  to install it instead of starting a mismatched one.
- `MCP_SERVER_COMMAND` overrides the resolution; `MCP_SERVER_ARGS` (a JSON list)
  overrides the default arguments `["--dir", <workspace>, "--python-path",
  <harness interpreter>]`.
- The child process is started with its working directory set to the selected workspace,
  so relative paths resolve the same way for every tool. `/cd` closes and restarts
  the bridge with refreshed default arguments; custom `MCP_SERVER_ARGS` remain
  authoritative and trigger a warning that they may still point elsewhere.
- An optional `MCP_SANDBOX_COMMAND` (+ `MCP_SANDBOX_ARGS`) is prepended to the
  command line, so the whole server can run inside `bwrap`, firejail, `nsjail`
  or a container exec.

The harness runs `require_supported_interpreter()` before starting the server:
a global interpreter is refused because it would put the MCP client and the
code-execution environment in different site-packages.

## Bridge lifecycle

`get_bridge()` starts the server lazily, once per process:

- The MCP session lives on its own asyncio event loop in a background thread;
  the synchronous agent loop marshals each call with
  `asyncio.run_coroutine_threadsafe()`.
- Startup is bounded by `MCP_STARTUP_TIMEOUT` (default 60 s). A failed startup
  is reported with the actual cause: the server's stderr is captured, and a
  probe run (`--help` outside the stdio client) separates "the executable cannot
  run" from "the stdio handshake failed".
- A tool call is bounded by `MCP_CALL_TIMEOUT` (default 300 s). A timed-out call
  is cancelled best-effort — a running tool may ignore cancellation, but the
  harness stops waiting and the abandoned coroutine cannot queue up later calls.
- If the child dies or its session drops, `get_bridge()` never returns a dead
  bridge: the interrupted call reports that it *may or may not have run*, and
  the next tool call starts a fresh server.
- Shutdown is registered with `atexit`.

You can inspect what the server exposes without starting the agent:

```bash
.venv/bin/python -m src.mcp_client --list
.venv/bin/python -m src.mcp_client --call read_file '{"file_path": "notes.txt"}'
```

## Tool discovery and exposure

Tools come from the server at runtime (`tools/list`) and are flattened into
OpenAI `tools=` function schemas. The harness filters and compresses this
presentation:

| Tool | What it does |
|---|---|
| `write_file` | Write a new text file in the workspace via MCP |
| `list_directory` | List a workspace directory via MCP |
| `run_python_code` | Inline Python in the agent venv, starting in the workspace |
| `run_python_file` | Run a workspace `.py` file with the agent venv |
| `clear_session` | Reset the persistent Python session |
| `list_installed_packages` | Packages installed in the venv that runs agent code |
| `list_python_environments` | Interpreters the tool server can use |
| `install_package` | uv install into the agent venv, **only after user approval** |
| `glob` | Native ignore-aware file discovery; sorted relative paths, `path` (empty means `.`), `max_results` (default 200, capped 1,000), `include_ignored` (default false), output-char cap and truncation notice |
| `grep` | Native regex search with `path` (empty means `.`), `file_glob`, `case_sensitive`, `max_results` (default 100, capped 1,000), `include_ignored` (default false), 200-char line excerpts and truncation count |
| `read_file` | Native numbered UTF-8 read with inclusive 1-based `start_line`/`end_line`; rejects binary/null/invalid-UTF-8 files |
| `apply_patch` | Native strict preimage editor for one file (`create`/`update`/`delete`) with atomic replacement and structured JSON result/error; approval-gated (`file_write`) and checkpointed |
| `run_command` | Native workspace-scoped command runner: `command` via `/bin/sh -c` or `argv` directly, optional workspace-relative `cwd` and bounded `timeout`; structured JSON result and process-group cleanup; approval-gated (`shell`) |
| `git_status` / `git_diff` | Native read-only Git inspection; `git_diff(path, staged)` supports path filtering and index mode |
| `memory_read` / `memory_save` | Native on-demand access to external workspace notes (`save_memory` remains a callable compatibility alias) |
| `python_environment_info` | Harness tool: interpreter, version, virtualenv, cwd, workspace, key package versions |

Native tools work without the Python server. `glob(pattern, path=".",
max_results=200, include_ignored=False)` uses `git ls-files --cached --others
--exclude-standard` when the workspace is a Git checkout and `git` is available,
otherwise a Python walk that skips `.git`, `.venv`, `__pycache__`,
`node_modules`, `build`, `dist` and `target`. Results are sorted and capped by
result count and `TOOL_OUTPUT_MAX_CHARS`, with an explicit omitted-results
notice. Empty or whitespace-only `path` values mean the workspace root (`.`).

Setting `include_ignored=True` on `glob` or `grep` bypasses Git ignore rules
(`.gitignore` and `.git/info/exclude`), so ignored local notes such as
`task.md` become discoverable. In that mode the default heavy directories
(`.venv`, `__pycache__`, `node_modules`, `build`, `dist`, `target`) are searched
too; only `.git/` itself remains excluded, along with symlink escapes,
non-regular files and the usual inventory/result caps.

`grep(pattern, path=".", file_glob=None, case_sensitive=True, max_results=100,
include_ignored=False)` uses `rg -l -0` only to prefilter matching files in
bounded batches when `rg` is on `PATH`, then applies Python regex matching so
excerpts/ordering are identical to the fallback. Unsupported/failed `rg` runs,
binary/invalid-UTF-8 files, and over-limit `rg` output fall back safely to
Python scanning; files over 4 MiB are skipped. Lines over 200 characters are
clipped with an omitted-character marker.

`read_file(file_path, start_line=1, end_line=None)` returns a header with total
lines, truncation state and the next `start_line` to request; empty or invalid
page bounds are errors. `apply_patch` takes one JSON `patch` object, for example:

```json
{"op":"update","path":"src/example.py","hunks":[{"line":4,"old":"count = 0\n","new":"count = 1\n"}]}
```

Hunks use original 1-based line numbers and exact text including line endings;
they must be strictly ordered and non-overlapping. Use `create` with an empty
preimage, or `delete` with the complete old contents and empty replacement. Each
call edits one file via temp file + atomic replace (create is exclusive); a
failed preimage or validation returns a JSON `{"error": ...}` without writing,
and success returns `{"path","op","added","removed"}`.

`run_command(command=..., argv=..., cwd=".", timeout=...)` executes in its own
process group with `start_new_session=True`, returns JSON with `stdout`,
`stderr`, `exit_code`, `cwd`, `duration_ms`, `timed_out` and `truncated`, and
terminates the whole process group (`SIGTERM`, then `SIGKILL`) on timeout or
`KeyboardInterrupt`. `cwd` must resolve inside the workspace; escapes and
symlink escapes are rejected. Output fields are capped by
`TOOL_OUTPUT_MAX_CHARS`. Shell details (exact command/argv, resolved cwd and
`sandbox: off (trusted)` or `sandbox: bwrap (restricted)`) are shown in the
approval prompt.

`git_status()` and `git_diff(path=None, staged=False)` run `git` with
`cwd=config.WORKSPACE_DIR`, `--no-optional-locks`, `--literal-pathspecs`, explicit
`--` before path arguments and a 10-second timeout. They never use a shell.
Missing Git, a non-Git workspace or a Git failure is returned as a structured
JSON error rather than an exception. Output is capped by `TOOL_OUTPUT_MAX_CHARS`;
`git_diff` adds `[truncated; narrow by path]`.

All native path inputs resolve against the resolved workspace root. Absolute
paths, `..`, leading `-`, and symlink escapes are rejected. Also, a leading
`workspace/` is **literal** (not stripped): a repository that contains a real
`workspace/` directory is addressed accurately.

Intentionally hidden: `list_sessions` and the server's code-templating helpers.
Hiding is enforced twice — the schema filter **and** the dispatch path — so a
hallucinated call cannot reach a hidden tool either.

Descriptions are replaced with short, presentation-only one-liners that name the
interpreter or directory each tool uses (the server's own long prose is resent
on every request otherwise). The server remains the source of truth for names,
types and required arguments.

## One environment, three roles

```
harness interpreter (REPL, agent loop, MCP client)
        │  same .venv
        ├── mcp-python-interpreter console script (the server executable)
        └── interpreter used by run_python_code / run_python_file,
            the uv package target and the package query
```

All three roles resolve to the same virtual environment. That is what keeps
`import pandas` from succeeding in one tool and failing in another: a package
installed once is importable from everywhere, and
`python_environment_info` verifies it by running code through the server rather
than by the harness guessing.

## Approvals and /undo

A single permission gate in `src/approval.py` runs in tool dispatch for
`file_write`, `shell`, `package_install`, `network` and `external_mcp`. Each
mode is `ask` (default), `allow` or `deny`. Headless runs deny `ask` categories.
Interactive prompts show exact details and accept `[y]es once`,
`[s]ession allow` or `[n]o (deny)` (empty/EOF denies). Session allows clear on
`/new`, `/clear`, `/cd` and exit. `MCP_INSTALL_APPROVAL=ask|deny` remains a
legacy alias for `package_install`. `src/approval.py` no longer imports
`readline`; it uses `src/prompt_input.py` on a terminal.

Before the first `write_file`/`apply_patch` mutation in a turn,
`src/checkpoints.py` creates a checkpoint under `<state>/checkpoints/` with the
prompt label, repo root, initial `git status --porcelain=v1 -z` metadata, and
per-mutated-file pre-edit bytes/mode/existence plus post-edit SHA-256. `/undo`
restores the latest checkpoint's modified files and removes files it created,
refusing to overwrite a file whose current hash differs from the checkpoint
(`/undo --force` overrides). `/undo list` (`/checkpoints`) lists saved
checkpoints. Undo never runs blind Git restore/reset commands, works in non-Git
directories the same way, and notes when `run_command` ran during the turn
because arbitrary shell side effects are not automatically rolled back.

Restricted `run_command` mode builds `bwrap --ro-bind / / --bind <workspace>
<workspace> --dev /dev --proc /proc --tmpfs /tmp --clearenv ... --unshare-pid
--unshare-ipc --die-with-parent --chdir <cwd> [--unshare-net] -- <command>` and
probes `bwrap --ro-bind / / --unshare-pid -- true` once per process. `bwrap`
absence or disabled unprivileged user namespaces fail closed with an actionable
error; there is no silent fallback to host execution. `MCP_SANDBOX_COMMAND` /
`MCP_SANDBOX_ARGS` keep working unchanged.

## Tool-call parsing and validation

Before any call reaches the server:

1. **Extraction** — native `tool_calls` are used first; otherwise two text
   protocols are parsed as a fallback (bare JSON object; MiniMax XML-ish
   serialization with its token-noise string). Prose is never rewritten, and a
   malformed or truncated text call fails the turn instead of executing half a
   call.
2. **Filter** — the enabled-tool check is enforced on the call path too.
3. **Argument validation** — the harness checks the call against the tool's
   advertised schema: unknown keys, missing required keys and plain JSON type
   mismatches are named explicitly so the model can self-correct. Only the
   simple JSON-Schema subset is checked; `$ref`/combinators are left to the
   server, which owns the real validation.
4. **Path checks** — a leading `workspace/` means a literal subdirectory.
   Resolved paths for native/file tools and Python `save_as` output are checked
   against the workspace, including existing symlinks; missing relative paths
   are answered with the workspace location and a listing of the nearest
   existing directory, instead of a generic server error. These harness checks
   do not constrain arbitrary Python execution.
5. **Result formatting** — the MCP result is flattened to text, and long output
   is middle-truncated (see
   [token budget](token-budget-and-compaction.md)).

## Package installation

The agent cannot install anything on its own say-so. `install_package` is
intercepted in the dispatch path and routed through `src/environment.py`, which:

1. validates the argument (`name` or a package name followed by a version
   operator such as `==`, `>=` or `~=`; URLs, local paths, extras and command
   flags are rejected);
2. refuses to target a global interpreter;
3. asks through the unified `package_install` gate (`src/approval.py`), showing
   the package, target interpreter and that the install is outside `uv.lock`.
   Interactive answers are `[y]es once`, `[s]ession allow` or `[n]o (deny)`;
   anything else, empty input or EOF denies. A session without an interactive
   terminal denies `ask` by default;
4. invokes `uv pip install --python <active-interpreter> <requirement>` directly
   (without a shell) into the environment that runs agent code. This one-off
   install is outside `uv.lock`; a later `uv sync` may remove it. Put durable
   project dependencies in `pyproject.toml` and update the lock instead;
5. verifies the import with that same interpreter.

`APPROVAL_PACKAGE_INSTALL` controls step 3 (`ask` default, `allow` or `deny`);
legacy `MCP_INSTALL_APPROVAL=ask|deny` remains accepted. Upgrades are refused on purpose
(the tool's separate `upgrade` option is rejected). To make the approved
request reproducible, prefer `name==version`; version ranges are accepted but
can resolve to a newer release. `UV_COMMAND` selects the uv executable (default
`uv`) used for this operation.

Import verification is careful about names: distribution names and import names
are different namespaces (`scikit-learn` → `sklearn`, `python-dotenv` →
`dotenv`). Installed metadata is asked for its real top-level modules first,
with a small explicit table and a legacy `-`→`_` transform as fallbacks. A wrong
guess is reported as *unverified*, never as an installation failure.

## Workspace behaviour and limitations

The MCP server is launched with `--dir` pointing at the selected workspace, so:

- tool paths are workspace-relative;
- `run_python_code` starts in the workspace directory;
- root `AGENTS.md` is read from the workspace and nested files stay on demand;
- `memory.md` lives in external state and is read only on demand.

**The workspace is a working directory, not a security boundary.**
`run_python_code` executes real Python with the host user's filesystem and
network access. The harness checks that paths passed to its file tools and
`save_as` remain inside the resolved workspace, but this is not OS policy for
the Python interpreter. For an OS-level sandbox, wrap the MCP server with a
launcher you trust:

```dotenv
MCP_SANDBOX_COMMAND=bwrap
MCP_SANDBOX_ARGS=["--ro-bind","/","/","--bind","/abs/path/workspace","/abs/path/workspace","--unshare-net","--"]
```

The launcher and its arguments are prepended to the server command, so any
program of the form `launcher [args] command [args]` works. Without one, the
tools run unconfined.
