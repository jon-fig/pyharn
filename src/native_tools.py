"""Provider-facing contracts for native repository and state tools."""

from src import memory, repo_tools


def schema(fn, description, properties, required=()):
    parameters = {"type": "object", "properties": properties,
                  "required": list(required), "additionalProperties": False}
    return {"type": "function", "function": {"name": fn, "description": description,
                                              "parameters": parameters}}


S = {"type": "string"}
I = {"type": "integer", "minimum": 1}
B = {"type": "boolean"}
HUNK = {"type": "object", "required": ["line", "old", "new"],
        "properties": {"line": I, "old": S, "new": S}}
PATCH = {"type": "object", "required": ["op", "path", "hunks"],
         "properties": {"op": {"enum": ["create", "update", "delete"]}, "path": S,
                        "hunks": {"type": "array", "items": HUNK}}}

SCHEMAS = [
    schema("glob", "Find files by workspace-relative wildcard; include_ignored also searches ignored paths except .git.", {"pattern": S, "path": S, "max_results": I, "include_ignored": B}, ["pattern"]),
    schema("grep", "Search text by regex; include_ignored also searches ignored paths except .git.", {"pattern": S, "path": S, "file_glob": S, "case_sensitive": B, "max_results": I, "include_ignored": B}, ["pattern"]),
    schema("read_file", "Read numbered UTF-8 lines (inclusive, 1-based).", {"path": S, "start_line": I, "end_line": I}, ["path"]),
    schema("write_file", "Write a workspace file; overwrite=true replaces an existing file.", {"path": S, "content": S, "overwrite": B}, ["path", "content"]),
    schema("apply_patch", "Edit one file. Sorted original line starts; old/new are exact text including line endings. Delete matches entire file.", {"patch": PATCH}, ["patch"]),
    schema("git_status", "Workspace Git status.", {}),
    schema("git_diff", "Workspace Git diff; staged selects index.", {"path": S, "staged": B}),
    schema("memory_read", "Read workspace notes on demand.", {}),
    schema("memory_save", "Append a short workspace note.", {"memory": S}, ["memory"]),
]
HANDLERS = {fn.__name__: fn for fn in (repo_tools.glob, repo_tools.grep, repo_tools.read_file,
                                        repo_tools.write_file, repo_tools.apply_patch,
                                        repo_tools.git_status, repo_tools.git_diff)}
HANDLERS.update(memory_read=memory.load_memory, memory_save=memory.save_memory)
