"""REPL workspace transition, with validation before changing active resources."""

from pathlib import Path

from src import approval, config, context_view, mcp_client, models, repo_context, session, tokenization
from src.paths import resolve_paths


class WorkspaceSwitcher:
    def __init__(self):
        self.initial = config.WORKSPACE_DIR
        self.initial_state = config.STATE_DIR

    def switch(self, argument, messages):
        if not argument.strip():
            return "Usage: /cd PATH"
        try:
            target = (config.WORKSPACE_DIR / Path(argument).expanduser()).resolve()
            if target == config.WORKSPACE_DIR:
                return f"Already in {target}"
            for state_dir in (self.initial_state, config.STATE_DIR):
                if target.is_relative_to(state_dir) or state_dir.is_relative_to(target):
                    raise ValueError("workspace must not overlap a state directory")
            paths = resolve_paths(target)
            state = paths.state
            if target == self.initial:
                state = self.initial_state
            elif state == self.initial_state:
                # An explicit state override belongs to the starting workspace.
                # Keep switched sessions distinct underneath that directory.
                default = resolve_paths(target, state_dir="", validate=False)
                state = state / "workspaces" / default.state.name
            paths = resolve_paths(target, state_dir=state)
            session.save_session(messages)
            config.initialize_runtime(paths.workspace, state_dir=paths.state)
        except (ValueError, OSError, RuntimeError) as exc:
            return f"Workspace switch failed: {exc}"
        models._override.clear()
        tokenization.clear_cache()
        context_view.reset()
        repo_context.load_rules()
        messages.clear()
        session.fresh()
        approval.clear_session_allows()
        try:
            result = f"Workspace: {target} — starting fresh; {len(session.records())} saved chats in /history"
        except OSError as exc:
            result = f"Workspace: {target} — starting fresh; history unavailable: {exc}"
        if config._CUSTOM_MCP_SERVER_ARGS:
            result += "\nWarning: custom MCP_SERVER_ARGS may point elsewhere."
        try:
            mcp_client.restart_bridge()
        except (RuntimeError, OSError) as exc:
            result += f"\nMCP unavailable: {exc}; native tools remain available."
        return result
