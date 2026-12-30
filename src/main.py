"""
CLI entrypoint for the custom agentic harness.

Starts fresh unless a workspace chat is explicitly resumed.

Provider selection is deliberately not a fixed list: /provider switches between
any endpoints configured in .env, and /model list asks the active provider for its
real catalogue over GET /models.
"""

import argparse

from src import (
    agent,
    config,
    context_view,
    memory,
    models,
    prompt_input,
    providers,
    repo_context,
    session,
    usage,
)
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
  /model            show the active model, provider and bundled options
  /model list       ask the provider for its catalogue (GET /models)
  /model <id|#>     switch model (id, alias, or a number from /model list)
  /provider         show the active provider and the other configured ones
  /provider <name>  switch provider for this session
  /new              save this chat and start fresh
  /clear            discard this chat and its saved copy
  /history          list saved chats; /history [open|resume|delete] ID-or-number
  /compact          collapse older tool exchanges now, keeping the latest ones verbatim
  /help             show this help
  exit              quit (history is saved unless --no-session was given)"""

# Model ids fetched during this session, used to resolve "/model 7".
_MODEL_CACHE: dict[str, list[str]] = {}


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
        print(models.table(provider))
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
    if models.spec_for(model_id, provider) is None:
        print(
            f"[Model] Active -> {model_id} on {endpoint.label} "
            f"({budget.describe()})."
        )
        print(f"        {usage.describe(model_id, provider)}")
        return

    print(
        f"[Model] Active -> {model_id} | {budget.describe()}"
    )
    print(f"        {usage.describe(model_id, provider)}")
    print("        Pacing state is per provider/model, so switching does not inherit a used window.")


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


def main():
    parser = argparse.ArgumentParser(description="pyharn — workspace-oriented Python agent")
    parser.add_argument(
        "--workspace", "-C", metavar="PATH",
        help="target directory (default: cwd; source checkout: workspace/)",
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
    print("Type /help for commands, or 'exit' / 'quit' to close.")
    print("==================================================\n")

    while True:
        try:
            user_input = prompt_input.read_input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting agent harness. Goodbye!")
            break

        if not user_input:
            continue

        command = user_input.lower()
        parts = user_input.split(maxsplit=1)
        verb = parts[0]
        argument = parts[1] if len(parts) == 2 else ""
        if verb.lower() == "/cd":
            print(switcher.switch(argument.strip(), messages))
            continue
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
            continue

        if command in ("exit", "quit"):
            print("\nShutting down agent harness. See you later!")
            break

        if command == "/help":
            print(HELP)
            continue

        if verb.lower() in ("/history", "/clear", "/new"):
            try:
                if verb.lower() == "/history":
                    print(session.history_command(argument.split(), messages))
                elif command in ("/clear", "/new"):
                    if command == "/new":
                        save_session(messages)
                        session.fresh()
                    else:
                        clear_session_file()
                    messages.clear()
                    print("[Session] Starting fresh.")
                else:
                    print(f"Usage: {verb}")
            except (ValueError, OSError) as exc:
                print(f"[Session] {exc}")
            continue

        if command == "/compact":
            before = _describe(messages, provider)
            messages[:] = compact_history(messages)
            save_session(messages)
            print(f"[Session] Compacted ({before} -> {_describe(messages, provider)}).")
            continue

        if (
            command in ("/model", "/models")
            or command.startswith("/model ")
            or command.startswith("/models ")
        ):
            parts = user_input.split(maxsplit=1)
            _handle_model(parts[1].strip() if len(parts) > 1 else "", provider)
            continue

        if command == "/provider" or command.startswith("/provider ") or command == "/providers":
            parts = user_input.split(maxsplit=1)
            provider = _handle_provider(
                parts[1].strip() if len(parts) > 1 else "", provider
            )
            continue

        if command.startswith("/"):
            print(f"Unknown command '{user_input}'. Type /help.")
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

    try:
        save_session(messages)
    except OSError as exc:
        print(f"[Session Warning] Could not save conversation: {exc}")


if __name__ == "__main__":
    main()
