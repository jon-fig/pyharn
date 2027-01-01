"""
CLI entrypoint for the custom agentic harness.

Starts fresh unless a workspace chat is explicitly resumed.

Provider selection is deliberately not a fixed list: /provider switches between
any endpoints configured in .env, and /model list asks the active provider for its
real catalogue over GET /models.
"""

import argparse
import asyncio
import contextlib
import sys

from src import (
    agent,
    approval,
    checkpoints,
    config,
    context_view,
    memory,
    model_catalog,
    models,
    prompt_input,
    providers,
    repo_context,
    sandbox,
    session,
    usage,
)
from src.runtime import BUSY_MESSAGE, EventRenderer, Runtime
from src.workspace import WorkspaceSwitcher
from src.agent import AgentError, run_agent
from src.budget import compact_history, estimate_tokens
from src.llm_client import list_models
from src.session import (
    clear_session_file,
    load_session,
    save_session,
    set_session_enabled,
)

HELP = """Commands:
  /cd PATH          switch workspace and start fresh
  /mem              show notes; /mem add TEXT or /mem clear
  /context          token breakdown; /context save [PATH] exports last request
  /models           show catalog limits, capabilities, cost and cache status
  /models refresh   refresh the models.dev catalog cache
  /model            show the active model, provider and today's usage
  /model list       ask the provider for its catalogue (GET /models)
  /model <id|#>     switch model (id or a number from /model list)
  /provider         show the active provider and the other configured ones
  /provider <name>  switch provider for this session
  /new              save this chat and start fresh
  /rename TITLE     rename this chat (bare /rename shows current title)
  /clear            clear the display without changing chat context
  /delete           discard this chat and its saved copy, then start fresh
  /history          list saved chats; /history [open|resume|delete] ID-or-number
  /undo             revert the latest checkpoint's agent file edits
  /undo list        list checkpoints (alias /checkpoints); /undo --force overrides hash checks
  /compact [target_tokens]  shorten older tool exchanges toward a token target
  /queue            list pending queued prompts (busy-safe)
  /queue clear      clear queued prompts (busy-safe)
  /cancel           cancel the active turn immediately (alias /stop, busy-safe)
  /steer <prompt>   cancel the active turn and run <prompt> next (busy-safe)
  /help             show this help
  exit              quit (history is saved unless --no-session was given)"""

# Model ids fetched during this session, used to resolve "/model 7".
_MODEL_CACHE: dict[str, list[str]] = {}


def _compact_command(messages, provider, arguments):
    if arguments:
        try:
            target = int(arguments[0])
        except ValueError:
            target = 0
        if len(arguments) != 1 or target <= 0:
            return "Usage: /compact [positive integer target_tokens]"
    else:
        target = None
    model = models.active(provider)
    result = compact_history(agent.build_system_prompt(), messages, agent.get_tooling()[0],
                             models.request_budget(model, provider), model_id=model,
                             provider=provider, target_tokens=target)
    if result.changed:
        messages[:] = result.messages
        save_session(messages)
    return (f"[Session] ~{result.before_tokens} -> ~{result.after_tokens} tokens, "
            f"saved ~{result.reduction}. {result.reason}.")


def _describe(messages: list, provider: str) -> str:
    if not messages:
        return "empty"
    model_id = models.active(provider)
    estimate = estimate_tokens(messages, model_id=model_id, provider=provider)
    return f"{len(messages)} messages, ~{estimate:,} tokens"


def _budget_line(provider: str) -> str:
    """One-line request budget for the active model."""
    model_id = models.active(provider)
    budget = models.request_budget(model_id, provider)
    return budget.describe()


def _format_age(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def _metadata_lines(metadata: model_catalog.ModelMetadata | None) -> list[str]:
    if metadata is None:
        return ["        capabilities: unknown (model not found in models.dev catalog)"]
    flags = []
    for label, value in (
        ("reasoning", metadata.reasoning),
        ("tools", metadata.tool_call),
        ("vision", metadata.attachment),
        ("structured", metadata.structured_output),
    ):
        if value is not None:
            flags.append(f"{label}={'yes' if value else 'no'}")
    lines = []
    if flags:
        lines.append("        capabilities: " + ", ".join(flags))
    if metadata.modalities_input or metadata.modalities_output:
        lines.append(
            "        modalities: in="
            + (",".join(metadata.modalities_input) or "unknown")
            + "; out="
            + (",".join(metadata.modalities_output) or "unknown")
        )
    costs = []
    if metadata.cost_input is not None:
        costs.append(f"${metadata.cost_input:g}/M input")
    if metadata.cost_output is not None:
        costs.append(f"${metadata.cost_output:g}/M output")
    if metadata.cost_cache_read is not None:
        costs.append(f"cache read ${metadata.cost_cache_read:g}/M")
    if costs:
        lines.append("        cost: " + ", ".join(costs))
    return lines


def _handle_models(argument: str, provider: str) -> None:
    """`/models` reports catalog metadata; `/models refresh` updates the cache."""
    provider = providers.normalize(provider)
    action = argument.strip().lower()
    if action and action != "refresh":
        print("Usage: /models [refresh]")
        return
    if action == "refresh":
        catalog = model_catalog.refresh_catalog()
        if catalog.warning:
            if catalog.status == "stale":
                print(
                    f"[Models] Refresh failed; using stale cache "
                    f"({_format_age(catalog.age_seconds)} old) at {catalog.path}."
                )
            else:
                print("[Models] Refresh failed; no cache available. Model limits are unknown.")
            return
        print(
            f"[Models] Refreshed models.dev cache: {catalog.provider_count} providers "
            f"at {catalog.path}."
        )
        return

    catalog = model_catalog.load_catalog()
    if catalog.warning:
        model_catalog.emit_warning(catalog)
    model_id = models.active(provider)
    metadata = model_catalog.model_metadata(model_id, provider, catalog=catalog)
    budget = models.request_budget(model_id, provider)
    output = models.resolved_output_limit(model_id, provider, metadata=metadata)
    print(f"[Models] Active -> {provider} | {model_id}")
    context_text = f"{budget.context_window:,}" if budget.context_window else "unknown"
    output_text = f"{output:,}" if output else "unknown"
    print(f"         context: {context_text} | output: {output_text}")
    for line in _metadata_lines(metadata):
        print(line)
    if catalog.age_seconds is None:
        cache = f"{catalog.status} (no cache at {catalog.path})"
    else:
        cache = f"{catalog.status} ({_format_age(catalog.age_seconds)} old) at {catalog.path}"
    print(f"         cache: {cache}")
    if budget.context_window is None and metadata is None:
        print("         note: proactive auto-compaction is disabled for unknown models; context errors compact once and retry once.")


def _fetch_models(provider: str) -> list[str]:
    """Fetches the provider's catalogue and prints a numbered chooser."""
    try:
        endpoint = providers.resolve(provider)
    except ValueError as exc:
        print(f"[Model] {exc}")
        return []

    print(f"[Model] Querying {providers.redact_url(endpoint.base_url)}/models ...")
    try:
        ids = list_models(provider)
    except RuntimeError as exc:
        print(f"[Model] {exc}")
        return []

    _MODEL_CACHE[provider] = ids
    if not ids:
        print("[Model] The provider returned an empty catalogue.")
        return []

    current = models.active(provider)
    print(f"[Model] {len(ids)} models available from {endpoint.label}:")
    for index, model_id in enumerate(ids, start=1):
        marker = "*" if model_id == current else " "
        print(f" {marker} {index:>3}. {model_id}")
    print("Switch with: /model <id> or /model <number>.")
    return ids


def _handle_model(argument: str, provider: str) -> None:
    """`/model` reports, `/model list` discovers, anything else switches."""
    provider = providers.normalize(provider)

    if argument.lower() in ("list", "ls", "refresh"):
        _fetch_models(provider)
        return

    if not argument:
        print(models.describe_active(provider))
        print(f"        {usage.describe(models.active(provider), provider)}")
        print("        Use /models for catalog metadata; /model list asks the provider's GET /models endpoint.")
        cached = _MODEL_CACHE.get(provider)
        if cached:
            print(f"        last fetched list: {len(cached)} models (use /model <number>)")
        return

    # A number refers to the last /model list for this provider.
    cached = _MODEL_CACHE.get(provider, [])
    if argument.isdigit() and cached:
        index = int(argument)
        if not 1 <= index <= len(cached):
            print(f"[Model] No entry #{index}; the last list has {len(cached)} models.")
            return
        argument = cached[index - 1]

    try:
        model_id = models.set_active(argument, provider)
    except ValueError as exc:
        print(f"[Model] {exc}. Type /model to list options.")
        return

    endpoint = providers.resolve(provider)
    budget = models.request_budget(model_id, provider)
    print(
        f"[Model] Active -> {model_id} on {endpoint.label} | {budget.describe()}"
    )
    print(f"        {usage.describe(model_id, provider)}")


def _handle_provider(argument: str, provider: str) -> str:
    """`/provider` reports, `/provider <name>` switches for this session."""
    if not argument:
        try:
            endpoint = providers.resolve(provider)
            print(f"[Provider] Active -> {endpoint.describe()}")
        except ValueError as exc:
            print(f"[Provider] {exc}")
        print(providers.describe_all(provider))
        print(f"        Known presets: {', '.join(sorted(providers.PRESETS))}")
        return provider

    try:
        endpoint = providers.resolve(argument)
    except ValueError as exc:
        print(f"[Provider] {exc}")
        return provider

    active = models.active(endpoint.name)
    budget = models.request_budget(active, endpoint.name)
    print(f"[Provider] Active -> {endpoint.describe()}")
    print(f"        model: {active} | {budget.describe()}")
    print("        The conversation is kept; the next turn uses this endpoint.")
    return endpoint.name


def _clear_display(*, notice: bool = True) -> None:
    """Clears an interactive terminal without touching the conversation."""
    if sys.stdin.isatty():
        from prompt_toolkit.shortcuts import clear

        clear()
    if notice:
        print("Display cleared (context kept).")


def _handle_slash_command(user_input, provider, messages, switcher):
    """Executes one slash command; returns (provider, exit_requested)."""
    command = user_input.lower()
    parts = user_input.split(maxsplit=1)
    verb = parts[0]
    argument = parts[1] if len(parts) == 2 else ""
    if verb.lower() == "/cd":
        switched = switcher.switch(argument.strip(), messages)
        print(switched)
        if not switched.startswith(("Workspace switch failed", "Usage:", "Already in")):
            approval.clear_session_allows()
        return provider, False
    if verb.lower() in ("/mem", "/context"):
        try:
            if verb.lower() == "/mem":
                print(memory.memory_command(argument))
            elif not argument:
                schemas = agent.get_tooling()[0] if context_view.request is None else []
                print(context_view.describe(agent.SYSTEM_PROMPT, repo_context.rules, schemas,
                                            messages, provider, models.active(provider)))
            elif argument.split(maxsplit=1)[0] == "save":
                print(context_view.save(argument.partition(" ")[2].strip() or None))
            else:
                print("Usage: /context [save [PATH]]")
        except (OSError, ValueError) as exc:
            print(f"{verb}: {exc}")
        return provider, False

    if command == "/help":
        print(HELP)
        return provider, False
    if command == "/clear":
        _clear_display()
        return provider, False
    if verb.lower() == "/rename":
        try:
            if argument:
                print(session.rename(argument))
            else:
                print(f"Current title: {session.current_title()}. Usage: /rename <new title>")
        except (ValueError, OSError) as exc:
            print(f"Rename failed: {exc}")
        return provider, False

    if verb.lower() == "/queue":
        print("No queued prompts.")
        return provider, False
    if verb.lower() in ("/cancel", "/stop"):
        print("No turn in progress.")
        return provider, False

    if verb.lower() in ("/history", "/delete", "/new"):
        try:
            if verb.lower() == "/history":
                result = session.history_command(argument.split(), messages)
                if result.startswith("Chat deleted; started fresh."):
                    approval.clear_session_allows()
                    _clear_display(notice=False)
                print(result)
            elif command == "/new":
                save_session(messages)
                session.fresh()
                approval.clear_session_allows()
                messages.clear()
                print("Saved previous chat; started fresh.")
            elif verb.lower() == "/delete" and not argument:
                clear_session_file()
                approval.clear_session_allows()
                messages.clear()
                session.fresh()
                _clear_display(notice=False)
                print("Chat deleted; started fresh.")
            else:
                print(f"Usage: {verb}")
        except (ValueError, OSError) as exc:
            print(f"[Session] {exc}")
        return provider, False

    if verb.lower() in ("/undo", "/checkpoints"):
        try:
            if verb.lower() == "/checkpoints" or argument.strip().lower() == "list":
                print(checkpoints.format_list())
            elif argument.strip().lower() in ("", "--force"):
                print(checkpoints.undo(force=argument.strip().lower() == "--force"))
            else:
                print("Usage: /undo [list|--force]")
        except (OSError, ValueError) as exc:
            print(f"[Undo] {exc}")
        return provider, False

    if user_input.split(maxsplit=1)[0].lower() == "/compact":
        print(_compact_command(messages, provider, user_input.split()[1:]))
        return provider, False

    if verb.lower() == "/models":
        _handle_models(argument, provider)
        return provider, False

    if command == "/model" or command.startswith("/model "):
        parts = user_input.split(maxsplit=1)
        _handle_model(parts[1].strip() if len(parts) > 1 else "", provider)
        return provider, False

    if command == "/provider" or command.startswith("/provider ") or command == "/providers":
        parts = user_input.split(maxsplit=1)
        provider = _handle_provider(
            parts[1].strip() if len(parts) > 1 else "", provider
        )
        return provider, False

    if command.startswith("/"):
        print(f"Unknown command '{user_input}'. Type /help.")
        return provider, False
    return provider, False


def _run_sync_repl(messages, provider, switcher):
    """Synchronous REPL used for non-TTY stdin (pipes, scripts, tests)."""
    while True:
        try:
            user_input = prompt_input.read_input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            approval.clear_session_allows()
            print("\nExiting agent harness. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.split(maxsplit=1)[0].lower() == "/steer":
            steer_parts = user_input.split(maxsplit=1)
            if len(steer_parts) < 2 or not steer_parts[1].strip():
                print("Usage: /steer <prompt>")
                continue
            user_input = steer_parts[1].strip()

        command = user_input.lower()
        if command in ("exit", "quit"):
            approval.clear_session_allows()
            print("\nShutting down agent harness. See you later!")
            break

        if user_input.startswith("/"):
            provider, should_exit = _handle_slash_command(
                user_input, provider, messages, switcher
            )
            if should_exit:
                approval.clear_session_allows()
                print("\nShutting down agent harness. See you later!")
                break
            continue

        print("\nAgent is thinking...")

        previous = messages.copy()
        try:
            response = run_agent(user_input, messages, provider=provider)
        except KeyboardInterrupt:
            messages[:] = previous
            context_view.reset()
            print("\n[Interrupted]")
            continue
        except AgentError as exc:
            if messages and (messages[-1].get("role") != "assistant" or messages[-1].get("tool_calls")):
                messages[:] = previous
            # The turn did not finish; do not print an error as if it were the answer.
            print(f"\n[Agent Error] {exc}")
            continue
        except Exception as exc:
            messages[:] = previous
            print(f"\n[Harness Error] {exc}")
            continue
        finally:
            try:
                save_session(messages)
            except OSError as exc:
                print(f"\n[Session Warning] Could not save conversation: {exc}")

        print(f"\nAgent:\n{response}")
    return provider


async def _interactive_loop(runtime):
    await runtime.start()
    try:
        while True:
            approval_prompt = runtime.approval_prompt()
            if approval_prompt is None:
                prompt_text = "\nYou: "
            else:
                prompt_text = "\n" + approval_prompt.rstrip() + " "
            try:
                line = await prompt_input.read_input_async(prompt_text)
            except EOFError:
                if runtime.is_busy:
                    runtime.cancel_active()
                print("\nExiting agent harness. Goodbye!")
                break
            except KeyboardInterrupt:
                if runtime.is_busy:
                    runtime.cancel_active()
                    await asyncio.sleep(0)
                    continue
                print("\nExiting agent harness. Goodbye!")
                break
            if runtime.pending_approval is not None:
                runtime.process_line(line.strip())
                continue
            text = line.strip()
            if not text:
                continue
            if text.lower() in ("exit", "quit"):
                if runtime.is_busy:
                    print(BUSY_MESSAGE)
                    continue
                print("\nShutting down agent harness. See you later!")
                break
            runtime.process_line(text)
    finally:
        if runtime.is_busy:
            runtime.cancel_active()
        try:
            await asyncio.wait_for(runtime.wait_idle(), timeout=5)
        except Exception:
            pass
        await runtime.stop()


def _run_interactive_repl(messages, provider, switcher):
    """Asyncio + prompt_toolkit REPL used for interactive TTY sessions."""
    from prompt_toolkit.patch_stdout import patch_stdout

    renderer = EventRenderer(output=print)
    holder = {}

    def route(line):
        active_runtime = holder["runtime"]
        new_provider, should_exit = _handle_slash_command(
            line, active_runtime.provider, messages, switcher
        )
        active_runtime.provider = new_provider
        if should_exit:
            raise SystemExit(0)

    runtime = Runtime(
        messages,
        provider,
        command_router=route,
        help_text=HELP,
        on_event=renderer,
    )
    holder["runtime"] = runtime
    with patch_stdout():
        asyncio.run(_interactive_loop(runtime))


def main():
    parser = argparse.ArgumentParser(description="pyharn — workspace-oriented Python agent")
    parser.add_argument(
        "--workspace", "-C", metavar="PATH",
        help="target directory (default: cwd; source checkout: workspace/)",
    )
    parser.add_argument(
        "--protocol",
        choices=("jsonl",),
        help="use a versioned JSON-lines stdio protocol instead of the REPL",
    )
    parser.add_argument(
        "--debug-tokens",
        action="store_true",
        help="log approximate vs. reported token usage and rate-limit headroom",
    )
    parser.add_argument(
        "--provider",
        help=(
            "OpenAI-compatible provider to use for this run (groq, nvidia, gemini, "
            "openai, openrouter, together, deepseek, mistral, cerebras, fireworks, "
            "perplexity, ollama, or any custom name)"
        ),
    )
    sessions = parser.add_mutually_exclusive_group()
    sessions.add_argument("-c", "--continue", action="store_true", dest="resume_latest")
    sessions.add_argument("-s", "--session", metavar="ID", help="resume by ID or unique prefix")
    sessions.add_argument(
        "--no-session",
        action="store_true",
        help="start from an empty history and do not load or save the session file",
    )
    parser.add_argument(
        "--model",
        help="model id or alias for this provider for this and later runs (overrides .env)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="print the provider's GET /models catalogue and exit",
    )
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="print the providers configured in this environment and exit",
    )
    args = parser.parse_args()
    if args.protocol == "jsonl":
        protocol_stdout = sys.__stdout__
        with contextlib.redirect_stdout(sys.stderr):
            _run_jsonl(args, protocol_stdout)
        return

    # Disable both directions of persistence before anything can touch the file:
    # history loading below, and the save/clear paths in the REPL and at exit.
    set_session_enabled(not args.no_session)

    try:
        config.validate_config()
        config.initialize_runtime(args.workspace)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"[Configuration Error] {exc}")

    try:
        config.require_supported_interpreter()
    except RuntimeError as exc:
        raise SystemExit(f"[Environment Error] {exc}")

    if args.debug_tokens:
        config.DEBUG_TOKENS = True

    provider = providers.normalize(args.provider or config.LLM_PROVIDER)
    try:
        endpoint = providers.resolve(provider)
    except ValueError as exc:
        raise SystemExit(f"[Provider Error] {exc}")

    if args.list_providers:
        print(f"[Provider] Active -> {endpoint.describe()}")
        print(providers.describe_all(provider))
        return

    if args.list_models:
        try:
            for model_id in list_models(provider):
                print(model_id)
        except RuntimeError as exc:
            raise SystemExit(f"[Model Error] {exc}")
        return

    if args.model:
        try:
            models.set_active(args.model, provider)
        except ValueError as exc:
            raise SystemExit(f"--model: {exc}")

    try:
        session.migrate()
        messages = load_session(args.session) if args.resume_latest or args.session is not None else []
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[Session] {exc}") from exc
    switcher = WorkspaceSwitcher()
    repo_context.load_rules()
    context_view.reset()
    history = _describe(messages, provider)
    active_model = models.active(provider)
    key_source = endpoint.api_key_source or ("not required" if endpoint.local else "missing")

    print("==================================================")
    print("🤖 pyharn Initialized")
    print(f"Workspace: {config.WORKSPACE_DIR}")
    print(f"Provider: {endpoint.label} ({endpoint.name}) | {providers.redact_url(endpoint.base_url)}")
    print(f"Auth: {key_source} | model: {active_model}")
    print(f"Budget: {_budget_line(provider)} | history: {history}")
    print(f"Execution: {sandbox.sandbox_label()}")
    print("Type /help for commands, or 'exit' / 'quit' to close.")
    print("==================================================\n")

    if sys.stdin.isatty():
        _run_interactive_repl(messages, provider, switcher)
    else:
        provider = _run_sync_repl(messages, provider, switcher)

    approval.clear_session_allows()
    try:
        save_session(messages)
    except OSError as exc:
        print(f"[Session Warning] Could not save conversation: {exc}")


def _run_jsonl(args, protocol_stdout):
    """Initializes the same harness state, then hands control to the JSONL bridge."""
    from src import stdio_server

    set_session_enabled(not args.no_session)
    try:
        config.validate_config()
        config.initialize_runtime(args.workspace)
        config.require_supported_interpreter()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"[Configuration Error] {exc}") from exc

    if args.debug_tokens:
        config.DEBUG_TOKENS = True
    provider = providers.normalize(args.provider or config.LLM_PROVIDER)
    try:
        providers.resolve(provider)
    except ValueError as exc:
        raise SystemExit(f"[Provider Error] {exc}") from exc
    if args.model:
        try:
            models.set_active(args.model, provider)
        except ValueError as exc:
            raise SystemExit(f"--model: {exc}") from exc
    try:
        session.migrate()
        messages = (
            load_session(args.session)
            if args.resume_latest or args.session is not None
            else []
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[Session] {exc}") from exc

    switcher = WorkspaceSwitcher()
    repo_context.load_rules()
    context_view.reset()

    def route(text):
        nonlocal provider
        provider, should_exit = _handle_slash_command(text, provider, messages, switcher)
        return provider, should_exit

    stdio_server.run(
        messages=messages,
        provider=provider,
        output_stream=protocol_stdout,
        command_router=route,
        help_text=HELP,
    )


if __name__ == "__main__":
    main()
