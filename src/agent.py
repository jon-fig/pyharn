"""Slim agent turn orchestrator.

The protocol parsing lives in ``src/tool_parsing.py`` and provider request
preparation/retries in ``src/provider_calls.py``. This module keeps the static
system prompt, tool discovery/dispatch, permission and checkpoint gates, and the
iteration loop. Thin re-exports preserve existing imports from tests and tools.
"""

from __future__ import annotations

import contextlib
import json
import re
import types
import uuid
from pathlib import Path

from src import (
    approval,
    attachments as attachments_module,
    checkpoints,
    command_runner,
    config,
    context_view,
    environment,
    models,
    native_tools,
    providers,
    repo_context,
    sandbox,
    tokenization,
    usage,
)
from src.budget import compact_history, maybe_auto_compact
from src.config import LLM_MAX_RETRIES
from src.events import (
    Status,
    ToolCompleted,
    ToolRequested,
    ToolStarted,
    TurnCompleted,
    TurnError,
    TurnStarted,
)
from src.llm_client import get_llm_client
from src.memory import save_memory
from src.provider_calls import (  # re-exported for existing callers/tests
    BudgetExceeded,
    ToolFallbackError,
    TurnCancelled,
    _clip_text,
    _create_completion,
    _flatten_messages,
    _flatten_payload,
    _log_usage,
    _prepare_payload,
    _request_completion,
    _retry_after_seconds,
    _seconds_from_header,
    _is_tool_use_failure,
)
from src.tool_parsing import (  # re-exported for existing callers/tests
    _message_dict,
    _missing_path_error,
    _parse_minimax_tool_calls,
    _parse_text_tool_call,
    _path_argument,
    _validate_arguments,
    _workspace_listing,
    _workspace_path_error,
    normalize_arguments,
)

# Imported for patching compatibility with existing tests (module objects).
import time  # noqa: F401

# Harness state is not a file/exec operation, so it stays in-process. The old
# save_memory alias remains callable without being advertised beside memory_save.
HARNESS_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "python_environment_info",
            "description": (
                "Report the interpreter, virtualenv, workspace directory and installed "
                "packages used by the Python tools. Call this before guessing why an import fails."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
HARNESS_TOOL_MAP = {
    "save_memory": save_memory,
    "python_environment_info": environment.python_environment_info,
}

LEGACY_MCP_DUPLICATES = {"read_file", "write_file", "list_directory"}
KEEP_TOOLS = {
    "run_python_code",
    "run_python_file",
    "clear_session",
    "list_installed_packages",
    "list_python_environments",
    "install_package",
} - LEGACY_MCP_DUPLICATES

SHORT_DESCRIPTIONS = {
    "run_python_code": "Run inline Python logic in the agent venv. Use read_file or glob to read or list files.",
    "run_python_file": "Run a .py file from the workspace with the agent venv interpreter.",
    "clear_session": "Reset the Python session and its variables.",
    "list_installed_packages": "List packages installed in the venv that runs agent code.",
    "list_python_environments": "List the Python interpreters the tool server can use.",
    "install_package": "Install a package into the agent venv; the user must approve it.",
}
MAX_DESCRIPTION_CHARS = 90

SYSTEM_PROMPT = """You are a coding agent working inside the active workspace. Paths are relative to the workspace root; Python and shell commands run locally unless restricted sandbox mode is enabled.
Follow the supplied AGENTS.md rules, and read nested AGENTS.md files on demand when working in subdirectories.

Tool selection (use the dedicated tool instead of shelling out):
- glob: find files and directories by pattern. Do NOT use run_command with ls/find or run_python_code with os.listdir(). If a named file is missing from default glob results, retry glob with include_ignored=True or read it directly with read_file.
- grep: search text inside files. Do NOT use run_command with grep/rg.
- read_file: read files directly, reading whole small/medium files in one call; use line ranges only for large files. Do NOT use run_command with cat/head/tail/sed or run_python_code to inspect files.
- apply_patch: make minimal edits to existing files using exact preimage hunks. Reserve write_file for new files or intentional full rewrites.
- git_status / git_diff: inspect repo status and changes. Do NOT shell out to git status/git diff.
- run_command: reserve for builds, tests, linters, formatters, and commands no dedicated tool covers. Chain closely related shell checks into one command instead of issuing many tiny shell calls.
- run_python_code / run_python_file: run Python logic, calculations, or scripts (not file browsing or shell inspection). On import failures, call python_environment_info or list_installed_packages before retrying. install_package requires user approval, so briefly state why the package is needed.
- memory_read / memory_save: use only when requested or clearly relevant, never every turn.

Workflow:
1. Gather context first, batching independent calls (e.g., glob, grep, and multiple read_file calls) together in a single response.
2. Do not repeat an identical read, search, or command when nothing changed—reuse the earlier output in this conversation.
3. Once you have enough context, execute the requested edits instead of stopping at a plan.
4. After editing with apply_patch or write_file, inspect git_diff and run relevant checks via run_command when appropriate before finishing.
5. Finish with a concise summary: what actually changed, which checks ran (and their results), and anything undone or unverified.

Honesty and approvals:
- Never claim a file was created, edited, or deleted—or that a check passed—unless the matching tool call succeeded in this conversation.
- If a tool call is denied or fails, do not silently repeat it or pretend it succeeded; report what happened and adjust or ask how to proceed."""

DUPLICATE_HEAD_CHARS = 400


class AgentError(RuntimeError):
    """The turn did not finish; the CLI reports this instead of printing an answer."""


def _final_iteration_note(limit_name: str, limit_value: int) -> str:
    return (
        f"\n\n--- Final no-tools response ({limit_name}={limit_value}) ---\n"
        f"This turn reached {limit_name} ({limit_value}); no further tool calls will be executed.\n"
        "Do not call or describe a tool call. Report what you actually completed and what remains undone.\n"
        "State plainly that you hit the iteration/tool-call limit without executing further edits.\n"
        "Never claim a file was modified or created unless a write_file or apply_patch tool succeeded in this turn."
    )


def _present_schema(schema: dict) -> dict:
    """Compresses one server schema for the wire (presentation only)."""
    function = schema.get("function") or {}
    name = function.get("name", "")

    description = SHORT_DESCRIPTIONS.get(name) or (function.get("description") or "")
    description = " ".join(description.split())[:MAX_DESCRIPTION_CHARS]

    # Deep copy so the server's own definitions are never mutated.
    parameters = json.loads(json.dumps(function.get("parameters") or {}, default=str))
    parameters.pop("description", None)
    parameters.pop("title", None)
    for prop in (parameters.get("properties") or {}).values():
        if isinstance(prop, dict):
            prop.pop("description", None)
            prop.pop("title", None)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _file_write_details(name: str, arguments: dict) -> tuple[str, str | None]:
    """Returns (approval detail text, validation error) for a file mutation."""
    workspace = config.WORKSPACE_DIR.resolve()
    if name == "write_file":
        raw = arguments.get("path")
        if not isinstance(raw, str) or not raw.strip():
            return "", "Error: write_file requires a non-empty path"
        target = (workspace / Path(raw)).resolve()
        action = "overwrite existing file" if target.exists() else "create new file"
        preview = str(arguments.get("content") or "").splitlines()
        preview = preview[0][:120] if preview else ""
        return (
            f"target={raw} ({target}); action={action}; preview={preview!r}",
            None,
        )
    if name == "apply_patch":
        patch = arguments.get("patch")
        if not isinstance(patch, dict):
            return "", "Error: apply_patch requires a patch object"
        raw = patch.get("path")
        if not isinstance(raw, str) or not raw.strip():
            return "", "Error: apply_patch path must be a non-empty string"
        target = (workspace / Path(raw)).resolve()
        if target != workspace and workspace not in target.parents:
            return "", f"Error: path '{raw}' resolves outside the workspace ({workspace})."
        op = patch.get("op", "?")
        hunks = patch.get("hunks") or []
        preview = ""
        if isinstance(hunks, list) and hunks and isinstance(hunks[0], dict):
            preview = str(hunks[0].get("new") or hunks[0].get("old") or "").splitlines()
            preview = preview[0][:120] if preview else ""
        return (
            f"target={raw} ({target}); action=patch {op}; preview={preview!r}",
            None,
        )
    return "", None


def _mutation_succeeded(name: str, result: str) -> bool:
    if name == "write_file":
        return isinstance(result, str) and result.startswith("Successfully wrote")
    if name == "apply_patch":
        try:
            payload = json.loads(result) if isinstance(result, str) else result
        except (TypeError, ValueError):
            return False
        return isinstance(payload, dict) and not payload.get("error")
    return False


def get_tooling(cancel_event=None):
    """Returns (openai_schemas, dispatch) for the MCP tool server and native tools.

    dispatch(name, arguments) -> str, and is responsible for its own errors.
    ``cancel_event`` optionally lets run_command stop its child process group.
    """
    # Imported lazily so importing this module never pays the server startup cost.
    from src.mcp_client import get_bridge

    try:
        server_schemas = get_bridge().openai_schemas()
    except (RuntimeError, OSError) as exc:
        print(f"[Tools] MCP unavailable; using native tools: {exc}")
        server_schemas = []
    schemas = [
        _present_schema(schema)
        for schema in server_schemas
        if schema["function"]["name"] in KEEP_TOOLS - native_tools.HANDLERS.keys()
    ] + HARNESS_TOOL_SCHEMAS + native_tools.SCHEMAS
    parameters_by_name = {
        schema["function"]["name"]: schema["function"].get("parameters") or {}
        for schema in schemas
    }

    def dispatch(name, arguments):
        # Enforce the filter on the call path too: hiding a tool from the schema
        # does not stop a hallucinated call from reaching the server.
        if name not in parameters_by_name and name not in HARNESS_TOOL_MAP:
            return f"Error: tool '{name}' is not enabled in this harness."

        arguments = normalize_arguments(name, arguments)
        problem = _validate_arguments(name, parameters_by_name.get(name), arguments)
        if problem:
            return problem

        path_problem = _workspace_path_error(name, arguments)
        if path_problem:
            return path_problem

        if name in ("write_file", "apply_patch"):
            details, details_error = _file_write_details(name, arguments)
            if details_error:
                return details_error
            if not approval.check("file_write", details):
                return (
                    f"Error: file_write was not approved; '{name}' was not executed. "
                    "Explain why the change is needed or ask the user to allow it."
                )

        if name == "run_command":
            try:
                details = command_runner.describe_action(arguments)
            except ValueError as exc:
                return f"Error: run_command: {exc}"
            if not approval.check("shell", details):
                return (
                    "Error: shell action was not approved; run_command was not executed. "
                    "Ask the user to approve the command or configure APPROVAL_SHELL."
                )
            if sandbox.is_restricted() and sandbox.network_allowed():
                network_details = f"restricted run_command network opt-in; {details}"
                if not approval.check("network", network_details):
                    return (
                        "Error: network action was not approved; run_command was not executed."
                    )

        if name == "install_package":
            # Never a pass-through: validation, the global-interpreter refusal, the
            # user's approval and the post-install import check all happen inside.
            # The model asking in prose does not install anything.
            return environment.install_package(arguments)
        if name in HARNESS_TOOL_MAP:
            try:
                return HARNESS_TOOL_MAP[name](**arguments)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                return f"Error: {name}: {exc}"

        missing = _missing_path_error(name, arguments)
        if missing:
            return missing
        if name in native_tools.HANDLERS:
            token = None
            if name in ("write_file", "apply_patch"):
                token = checkpoints.prepare_file_mutation(name, arguments)
            result = None
            succeeded = False
            try:
                if name == "run_command" and cancel_event is not None:
                    result = command_runner.run_command(
                        arguments, cancel_event=cancel_event
                    )
                else:
                    result = native_tools.HANDLERS[name](**arguments)
                succeeded = _mutation_succeeded(name, result)
            except TurnCancelled:
                raise
            except (ValueError, OSError, TypeError, RuntimeError, re.error, TimeoutError) as exc:
                result = f"Error: {name}: {exc}"
                succeeded = False
            finally:
                if token is not None:
                    checkpoints.finish_file_mutation(token, succeeded)
            if name == "run_command" and isinstance(result, str):
                try:
                    payload = json.loads(result)
                except ValueError:
                    payload = None
                if isinstance(payload, dict) and "exit_code" in payload:
                    checkpoints.note_command()
            return result
        # External MCP operations share the unified permission gate. The internal
        # session reset is harness bookkeeping, not a model-requested action.
        if name != "clear_session":
            mcp_details = f"tool={name}; arguments={json.dumps(arguments, sort_keys=True, default=str)}"
            if not approval.check("external_mcp", mcp_details):
                return (
                    f"Error: external_mcp was not approved; '{name}' was not executed."
                )
        # Resolved per call so a bridge that died mid-turn is replaced instead of
        # failing every later tool call in the turn.
        return get_bridge().call(name, arguments)

    return schemas, dispatch


def build_system_prompt() -> str:
    return SYSTEM_PROMPT + ("\n\n--- AGENTS.md ---\n" + repo_context.rules if repo_context.rules else "")


def _truncation_notice() -> str:
    """Marks an answer the provider cut off, instead of passing it off as complete."""
    return (
        "\n\n[Answer truncated at the model's output limit. "
        "Ask for the rest, or raise that limit for one turn.]"
    )


def _notify(on_event, message: str, turn_id: str = "") -> None:
    if on_event is not None:
        on_event(Status(message=message, turn_id=turn_id))
    else:
        print(message)


def _trace(on_event, message: str) -> None:
    if on_event is None:
        print(message)


def _summarize_tool_call(name: str, arguments: object) -> str:
    if not isinstance(arguments, dict):
        return _clip_text(arguments, 120)
    if name in ("read_file", "write_file"):
        value = arguments.get("path") or arguments.get("file_path") or ""
        return _clip_text(value, 120)
    if name == "apply_patch":
        patch = arguments.get("patch")
        if isinstance(patch, dict):
            return _clip_text(patch.get("path") or "", 120)
        return ""
    if name in ("glob", "grep"):
        pattern = arguments.get("pattern") or ""
        target = arguments.get("path") or ""
        text = str(pattern)
        if target:
            text += f" in {target}"
        return _clip_text(text, 120)
    if name == "run_command":
        command = arguments.get("command")
        if command:
            return _clip_text(command, 120)
        argv = arguments.get("argv")
        if isinstance(argv, list):
            return _clip_text(" ".join(str(item) for item in argv), 120)
        return ""
    if name == "git_diff":
        return _clip_text(arguments.get("path") or "", 120)
    if name == "install_package":
        return _clip_text(arguments.get("package_name") or arguments.get("package") or "", 120)
    if name == "memory_save":
        return _clip_text(arguments.get("memory") or "", 120)
    return ""


def _run_turn(
    user_prompt: str,
    messages: list,
    provider: str,
    *,
    turn_id: str = "",
    on_event=None,
    cancel_event=None,
    attachments=None,
) -> str:
    """Runs the agentic iteration loop for one already-started turn."""
    client, model_name = get_llm_client(provider)
    tool_schemas, dispatch_tool = get_tooling(cancel_event=cancel_event)
    checkpoints.begin_turn(user_prompt)

    # Context metadata comes from the models.dev catalog; explicit env
    # overrides win. Rate limits stay reactive with the provider.
    budget = models.request_budget(model_name, provider)

    # Append the new user message to the history. Text-only prompts stay a plain
    # string; image attachments become OpenAI-compatible multimodal parts.
    user_content = attachments_module.build_user_content(
        user_prompt,
        attachments,
        provider=provider,
        model_id=model_name,
        on_event=on_event,
        turn_id=turn_id,
    )
    messages.append({"role": "user", "content": user_content})

    # Keep the root rules fixed across the turn.
    system_prompt = build_system_prompt()

    # The server's default REPL session persists across turns; reset it so code
    # state from an earlier turn cannot leak into this one.
    try:
        dispatch_tool("clear_session", {})
    except Exception:
        pass  # older servers may not expose it

    max_iterations = config.MAX_ITERATIONS
    # MAX_ITERATIONS bounds model calls, not tool executions: a single response can
    # ask for many calls, so executions have their own ceiling per turn.
    max_tool_calls = max(1, config.MAX_TOOL_CALLS_PER_TURN)
    executed_tool_calls = 0
    tool_call_limit_reached = False
    # Only used when DEDUPE_TOOL_CALLS is enabled: identical arguments do not
    # guarantee identical results, so repeats execute by default.
    seen: dict[tuple[str, str], str] = {}

    # Agentic loop. The last iteration (or the one after the tool-call cap) gets
    # no tools, so the model has to write its honest summary from what it has.
    for current_iteration in range(1, max_iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelled("turn cancelled before the next iteration")
        forced_by_iteration = current_iteration == max_iterations
        final_no_tools = forced_by_iteration or tool_call_limit_reached
        if final_no_tools:
            if tool_call_limit_reached:
                limit_name, limit_value = "MAX_TOOL_CALLS_PER_TURN", max_tool_calls
            else:
                limit_name, limit_value = "MAX_ITERATIONS", max_iterations
            _notify(
                on_event,
                f"[Agent] Reached {limit_name} ({limit_value}); "
                "summarizing without further tool calls.",
                turn_id,
            )
            iteration_prompt = system_prompt + _final_iteration_note(limit_name, limit_value)
        else:
            iteration_prompt = system_prompt

        request_hooks = {}
        if on_event is not None or cancel_event is not None:
            request_hooks = {
                "on_event": on_event,
                "cancel_event": cancel_event,
                "turn_id": turn_id,
                "iteration": current_iteration,
            }
        try:
            response = _request_completion(
                client,
                provider,
                model_name,
                iteration_prompt,
                messages,
                tool_schemas,
                budget,
                allow_tools=not final_no_tools,
                **request_hooks,
            )
        except TurnCancelled:
            raise
        except BudgetExceeded as exc:
            message = (
                f"I stopped before sending the request: {exc}. "
                "Everything done so far is saved in the workspace; ask for a smaller step."
            )
            _notify(on_event, f"[Agent Warning] {message}", turn_id)
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message) from exc
        except ToolFallbackError as exc:
            # Flatten the stored transcript once so a strict backend does not
            # lock every later user turn into the same failing no-tools branch.
            messages[:] = _flatten_messages(messages)
            message = (
                f"I stopped because the provider rejected the plain-text fallback: {exc}. "
                "I flattened the old tool transcript so the next message can continue; "
                "ask me to continue or use /clear."
            )
            _notify(on_event, f"[Agent Warning] {message}", turn_id)
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message) from exc
        except Exception as exc:
            raise AgentError(
                f"Error communicating with LLM provider: {providers.redact_error(exc)}"
            ) from exc

        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelled("turn cancelled after the response")

        choice = response.choices[0]
        response_message = choice.message
        content = response_message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)

        # Check native tool_calls first; on the final iteration tools were not
        # offered, so anything tool-shaped in the text is not executed.
        detected_tool_calls = [] if final_no_tools else (response_message.tool_calls or [])

        # A call the provider cut off mid-arguments cannot be run: half a
        # write_file body would replace a good file with a broken one.
        if finish_reason == "length" and detected_tool_calls:
            message = (
                "I reached the model's output limit while "
                "composing a tool call, so I did not run it. Ask me to retry that "
                "step in smaller pieces."
            )
            _notify(on_event, f"[Agent Warning] {message}", turn_id)
            messages.append({"role": "assistant", "content": message})
            raise AgentError(message)

        # Fallback for models that write the tool call as text instead of using
        # the native field. The result is replayed as real assistant.tool_calls
        # entries: a role:"tool" message without one is rejected with a 400,
        # which is why the old fabricated id stopped the loop on the next
        # iteration.
        fallback_assistant = None
        if not detected_tool_calls and not final_no_tools:
            bare_json = _parse_text_tool_call(content)
            minimax_calls = (
                None if bare_json is not None else _parse_minimax_tool_calls(content)
            )

            if bare_json is not None:
                func_name, arguments_json = bare_json
                call_id = f"call_{uuid.uuid4().hex[:12]}"
                _trace(on_event, f"[Agent Info] Captured text-based tool call -> '{func_name}'")

                detected_tool_calls = [
                    types.SimpleNamespace(
                        id=call_id,
                        function=types.SimpleNamespace(
                            name=func_name, arguments=arguments_json
                        ),
                    )
                ]
                # No content: the JSON is already in tool_calls and would otherwise
                # be resent (and paid for) on every later iteration.
                fallback_assistant = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": func_name, "arguments": arguments_json},
                        }
                    ],
                }
            elif minimax_calls is not None:
                if not minimax_calls:
                    # Serialization was present but no complete call could be
                    # read: half an invoke must not run, and the raw protocol
                    # text must not be shown to the user as an answer. The raw
                    # message stays in the history so a retry has the context.
                    message = (
                        "I wrote a tool call as text, but it was malformed or cut "
                        "off, so nothing was executed. Ask me to retry that step."
                    )
                    _notify(on_event, f"[Agent Warning] {message}", turn_id)
                    messages.append(_message_dict(response_message))
                    raise AgentError(message)

                call_ids = [f"call_{uuid.uuid4().hex[:12]}" for _ in minimax_calls]
                names = ", ".join(f"'{name}'" for name, _ in minimax_calls)
                _trace(on_event, f"[Agent Info] Captured text-based tool call(s) -> {names}")
                detected_tool_calls = [
                    types.SimpleNamespace(
                        id=call_id,
                        function=types.SimpleNamespace(name=name, arguments=arguments),
                    )
                    for call_id, (name, arguments) in zip(call_ids, minimax_calls)
                ]
                fallback_assistant = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                        for call_id, (name, arguments) in zip(call_ids, minimax_calls)
                    ],
                }

        # Execute tools if detected (native or fallback)
        if detected_tool_calls:
            # Append the assistant's response to history so the model remembers its
            # action (as a dict: pydantic objects do not serialise for accounting).
            messages.append(fallback_assistant or _message_dict(response_message))

            for tool_call in detected_tool_calls:
                if cancel_event is not None and cancel_event.is_set():
                    raise TurnCancelled("turn cancelled before a tool call")
                function_name = tool_call.function.name
                raw_arguments = tool_call.function.arguments
                call_id = getattr(tool_call, "id", "") or ""

                _trace(on_event, f"\n[Agent Action] Executing tool -> '{function_name}'")

                try:
                    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else (raw_arguments or {})
                except json.JSONDecodeError as jde:
                    error_feedback = f"Error: Failed to parse tool arguments as valid JSON: {str(jde)}."
                    _notify(on_event, f"[Agent Warning] {error_feedback}", turn_id)
                    _emit_tool_requested(on_event, call_id, function_name, "", turn_id)
                    _emit_tool_started(on_event, call_id, function_name, turn_id)
                    _emit_tool_completed(
                        on_event, call_id, function_name, error_feedback, turn_id,
                        error=True,
                    )
                    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": error_feedback})
                    continue

                summary = _summarize_tool_call(function_name, arguments)
                _emit_tool_requested(on_event, call_id, function_name, summary, turn_id)

                key = None
                if config.DEDUPE_TOOL_CALLS:
                    key = (function_name, json.dumps(arguments, sort_keys=True, default=str))
                if executed_tool_calls >= max_tool_calls:
                    tool_call_limit_reached = True
                    tool_result = (
                        f"Error: this turn reached its limit of {max_tool_calls} tool "
                        f"executions, so '{function_name}' was not run. Do not claim it "
                        "ran; summarize what actually completed and what remains undone."
                    )
                    _notify(
                        on_event,
                        f"[Agent Warning] Per-turn tool-call limit reached "
                        f"({max_tool_calls}); '{function_name}' was not executed.",
                        turn_id,
                    )
                elif key is not None and key in seen:
                    earlier = seen[key]
                    head = (
                        earlier
                        if len(earlier) <= DUPLICATE_HEAD_CHARS
                        else earlier[:DUPLICATE_HEAD_CHARS] + "…"
                    )
                    tool_result = (
                        f"[Not executed again: '{function_name}' already ran with these exact "
                        f"arguments this turn. Earlier result:]\n{head}"
                    )
                    _trace(on_event, f"[Agent Info] Skipped duplicate '{function_name}' call.")
                else:
                    _emit_tool_started(on_event, call_id, function_name, turn_id)
                    # Execute through the MCP bridge / native dispatch
                    try:
                        tool_result = dispatch_tool(function_name, arguments)
                    except TurnCancelled:
                        raise
                    except KeyError:
                        tool_result = f"Error: Tool '{function_name}' does not exist in the environment."
                    except Exception as tool_exc:
                        tool_result = f"Error executing tool '{function_name}': {str(tool_exc)}"
                    executed_tool_calls += 1
                    if key is not None:
                        seen[key] = str(tool_result)

                preview = str(tool_result)[:150].replace('\n', ' ')
                _trace(on_event, f"[Agent Result] Output -> {preview}...")
                _emit_tool_completed(
                    on_event, call_id, function_name, str(tool_result), turn_id
                )

                # Feed the tool execution result back into the loop
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(tool_result)
                })
        else:
            # No tool calls required; model returned a final text answer to the user
            if not content.strip():
                if final_no_tools:
                    limit_name, limit_value = (
                        ("MAX_TOOL_CALLS_PER_TURN", max_tool_calls)
                        if tool_call_limit_reached
                        else ("MAX_ITERATIONS", max_iterations)
                    )
                    content = (
                        f"I reached {limit_name} ({limit_value}) for this turn without a "
                        "final answer. No further tools were executed; only the actions "
                        "shown above completed, and the remaining work is not done. "
                        "Ask me to continue."
                    )
                else:
                    content = "The model returned an empty reply."
                messages.append({"role": "assistant", "content": content})
                return content

            messages.append({"role": "assistant", "content": content})
            if finish_reason == "length":
                _notify(
                    on_event,
                    "[Agent Warning] Answer hit the provider's "
                    "output limit; it is truncated.",
                    turn_id,
                )
                return content + _truncation_notice()
            return content

    # The loop always returns from inside the final iteration.
    raise AgentError("turn ended without a final response")


def _emit_tool_requested(on_event, call_id, name, summary, turn_id):
    if on_event is not None:
        on_event(
            ToolRequested(
                call_id=call_id, name=name, summary=summary, turn_id=turn_id
            )
        )


def _emit_tool_started(on_event, call_id, name, turn_id):
    if on_event is not None:
        on_event(ToolStarted(call_id=call_id, name=name, turn_id=turn_id))


def _emit_tool_completed(on_event, call_id, name, result, turn_id, *, error=None):
    if on_event is None:
        return
    text = str(result)
    preview = text[:200].replace("\n", " ")
    truncated = len(text) > 200
    if error is None:
        error = text.lstrip().startswith("Error")
    on_event(
        ToolCompleted(
            call_id=call_id,
            name=name,
            preview=preview,
            truncated=truncated,
            error=bool(error),
            turn_id=turn_id,
        )
    )


def run_agent(
    user_prompt: str,
    messages: list,
    provider: str | None = None,
    *,
    on_event=None,
    cancel_event=None,
    approval_handler=None,
    attachments=None,
) -> str:
    """
    Takes a user prompt and the conversation message history, then executes
    the agentic loop (calling tools iteratively) until the model provides a final text response.

    Raises AgentError when the turn could not finish (provider failure, context
    overflow, truncated tool call). Returning that text as if it were an answer
    made a failed turn look successful, and saved it as history. Cancellation
    restores the pre-turn history and emits turn_completed(cancelled=True).
    """
    provider = providers.normalize(provider or config.LLM_PROVIDER)
    turn_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    previous_messages = list(messages)

    def emit(event):
        if on_event is not None:
            on_event(event)

    emit(TurnStarted(prompt=user_prompt, turn_id=turn_id))
    binding = (
        approval.turn_handler(approval_handler)
        if approval_handler is not None
        else contextlib.nullcontext()
    )
    try:
        with binding:
            content = _run_turn(
                user_prompt,
                messages,
                provider,
                turn_id=turn_id,
                on_event=on_event,
                cancel_event=cancel_event,
                attachments=attachments,
            )
    except TurnCancelled:
        messages[:] = previous_messages
        context_view.reset()
        emit(
            TurnCompleted(
                final_text="",
                elapsed_ms=round((time.monotonic() - started) * 1000, 1),
                cancelled=True,
                turn_id=turn_id,
            )
        )
        raise
    except KeyboardInterrupt:
        messages[:] = previous_messages
        context_view.reset()
        emit(
            TurnCompleted(
                final_text="",
                elapsed_ms=round((time.monotonic() - started) * 1000, 1),
                cancelled=True,
                turn_id=turn_id,
            )
        )
        raise
    except Exception as exc:
        emit(
            TurnError(
                error=str(exc),
                elapsed_ms=round((time.monotonic() - started) * 1000, 1),
                turn_id=turn_id,
            )
        )
        raise
    emit(
        TurnCompleted(
            final_text=content,
            elapsed_ms=round((time.monotonic() - started) * 1000, 1),
            cancelled=False,
            turn_id=turn_id,
        )
    )
    return content
