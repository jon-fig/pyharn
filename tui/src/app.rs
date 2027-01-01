use crate::clipboard;
use crate::protocol::{
    Envelope, PROTOCOL_VERSION, RecentSession, ReplayTurn, bool_field, event_type, string_field,
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind};
use ratatui::layout::Rect;
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

pub const MAX_ATTACHMENTS: usize = 4;
pub const MAX_IMAGE_BYTES: u64 = 10 * 1024 * 1024;

/// One shared cell/byte map for rendering and vertical cursor navigation.
pub struct ComposerLayout {
    pub rows: Vec<String>,
    pub positions: Vec<(usize, usize, usize)>,
    pub cursor_row: usize,
    pub cursor_col: usize,
}

impl ComposerLayout {
    pub fn new(text: &str, cursor: usize, width: usize) -> Self {
        let width = width.max(1);
        let mut rows = vec![String::new()];
        let mut positions = Vec::new();
        let (mut row, mut col) = (0, 0);
        for (byte, ch) in text.char_indices() {
            let cells = ratatui::text::Span::raw(ch.to_string()).width();
            if ch != '\n' && col > 0 && col + cells > width {
                rows.push(String::new());
                row += 1;
                col = 0;
            }
            positions.push((byte, row, col));
            if ch == '\n' {
                rows.push(String::new());
                row += 1;
                col = 0;
            } else {
                rows[row].push(ch);
                col += cells;
                if col >= width {
                    rows.push(String::new());
                    row += 1;
                    col = 0;
                }
            }
        }
        positions.push((text.len(), row, col));
        let (_, cursor_row, cursor_col) = positions
            .iter()
            .rev()
            .find(|(byte, _, _)| *byte <= cursor)
            .copied()
            .unwrap();
        Self {
            rows,
            positions,
            cursor_row,
            cursor_col,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attachment {
    pub path: PathBuf,
    pub mime_type: String,
    pub name: String,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Submit(String),
    SubmitAttachments {
        text: String,
        attachments: Vec<Attachment>,
    },
    Command {
        id: u64,
        text: String,
    },
    Approval {
        request_id: String,
        decision: String,
    },
    Cancel,
    Quit,
    ShowStderr,
    ReadClipboard,
    Copy(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItemKind {
    User,
    Assistant,
    Thought,
    Tool,
    Command,
    Error,
    Notice,
}

#[derive(Clone, Copy, Debug)]
pub struct CommandSpec {
    pub completion: &'static str,
    pub description: &'static str,
    pub takes_arguments: bool,
}

pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        completion: "/rename",
        description: "rename the active chat",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/help",
        description: "show command help",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/cd",
        description: "switch workspace",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/mem",
        description: "show, add, or clear notes",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/mem add",
        description: "add a note",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/mem clear",
        description: "clear notes",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/context",
        description: "show context token breakdown",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/context save",
        description: "export the last request",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/models",
        description: "show model catalog",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/models refresh",
        description: "refresh model catalog",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/model",
        description: "show or switch model",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/model list",
        description: "list provider models",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/provider",
        description: "show or switch provider",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/providers",
        description: "show configured providers",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/new",
        description: "save and start a fresh chat",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/clear",
        description: "clear display; keep chat context",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/delete",
        description: "delete current chat and start fresh",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/history",
        description: "list saved chats",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/history open",
        description: "open a saved chat",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/history resume",
        description: "resume a saved chat",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/history delete",
        description: "delete a saved chat",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/undo",
        description: "undo the latest checkpoint",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/undo list",
        description: "list checkpoints",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/undo --force",
        description: "undo despite file changes",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/checkpoints",
        description: "list checkpoints",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/compact",
        description: "compact older tool exchanges",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/queue",
        description: "list queued prompts",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/queue clear",
        description: "clear queued prompts",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/cancel",
        description: "cancel the active turn",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/stop",
        description: "alias for /cancel",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/steer",
        description: "cancel and run a new prompt",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/stderr",
        description: "show captured backend stderr",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/detach",
        description: "remove pending image attachment",
        takes_arguments: true,
    },
    CommandSpec {
        completion: "/detach all",
        description: "remove all pending images",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/quit",
        description: "exit the TUI",
        takes_arguments: false,
    },
    CommandSpec {
        completion: "/exit",
        description: "exit the TUI",
        takes_arguments: false,
    },
];

#[derive(Clone, Debug)]
pub struct TranscriptItem {
    pub kind: ItemKind,
    pub text: String,
    pub call_id: String,
    pub tool_name: String,
    pub tool_state: String,
    pub truncated: bool,
    pub error: bool,
    pub thought_done: bool,
    pub expanded: bool,
    pub char_count: usize,
    pub line_count: usize,
}

impl TranscriptItem {
    fn new(kind: ItemKind, text: impl Into<String>) -> Self {
        Self {
            kind,
            text: text.into(),
            call_id: String::new(),
            tool_name: String::new(),
            tool_state: String::new(),
            truncated: false,
            error: false,
            thought_done: false,
            expanded: false,
            char_count: 0,
            line_count: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HeaderState {
    pub workspace: String,
    pub provider: String,
    pub model: String,
    pub sandbox: String,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub session_id: Option<String>,
    pub history_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct UsageState {
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cached: Option<u64>,
    pub total: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Approval {
    pub request_id: String,
    pub category: String,
    pub details: String,
}

#[derive(Clone, Debug)]
pub struct ThoughtHitbox {
    pub rect: Rect,
    pub item_index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabTarget {
    New,
    Pill(usize),
    Close(usize),
}

#[derive(Clone, Debug)]
pub struct TabHitbox {
    pub rect: Rect,
    pub target: TabTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranscriptPoint {
    pub line: usize,
    pub col: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub anchor: TranscriptPoint,
    pub focus: TranscriptPoint,
}

#[derive(Clone, Copy, Debug)]
struct DragState {
    button: MouseButton,
    anchor: TranscriptPoint,
    moved: bool,
}

pub struct App {
    pub header: HeaderState,
    pub usage: UsageState,
    pub transcript: Vec<TranscriptItem>,
    pub composer: String,
    pub cursor: usize,
    pub composer_width: usize,
    pub status: String,
    pub busy: bool,
    pub started: Option<Instant>,
    pub queue_count: usize,
    pub approval: Option<Approval>,
    pub auto_follow: bool,
    pub scroll: usize,
    pub history: Vec<String>,
    pub history_index: Option<usize>,
    pub history_draft: String,
    pub next_command_id: u64,
    pub quit: bool,
    pub backend_closed: bool,
    pub stderr_count: usize,
    pub thought_hitboxes: Vec<ThoughtHitbox>,
    pub recent_sessions: Vec<RecentSession>,
    pub tab_hover: Option<TabTarget>,
    tab_hitboxes: Vec<TabHitbox>,
    stream_iteration: Option<u64>,
    pub autocomplete_selected: usize,
    pub autocomplete_dismissed: bool,
    pub stdout_closed: bool,
    pub disconnect_reported: bool,
    pub pending_attachments: Vec<Attachment>,
    transcript_area: Rect,
    transcript_offset: usize,
    transcript_rows: Vec<String>,
    pub selection: Option<Selection>,
    drag_state: Option<DragState>,
    pub clipboard_pending: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            header: HeaderState::default(),
            usage: UsageState::default(),
            transcript: Vec::new(),
            composer: String::new(),
            cursor: 0,
            composer_width: 0,
            status: "Starting Python backend...".into(),
            busy: false,
            started: None,
            queue_count: 0,
            approval: None,
            auto_follow: true,
            scroll: 0,
            history: Vec::new(),
            history_index: None,
            history_draft: String::new(),
            next_command_id: 1,
            quit: false,
            backend_closed: false,
            stderr_count: 0,
            thought_hitboxes: Vec::new(),
            recent_sessions: Vec::new(),
            tab_hover: None,
            tab_hitboxes: Vec::new(),
            stream_iteration: None,
            autocomplete_selected: 0,
            autocomplete_dismissed: false,
            stdout_closed: false,
            disconnect_reported: false,
            pending_attachments: Vec::new(),
            transcript_area: Rect::new(0, 0, 0, 0),
            transcript_offset: 0,
            transcript_rows: Vec::new(),
            selection: None,
            drag_state: None,
            clipboard_pending: false,
        }
    }
}

impl App {
    pub fn apply_message(&mut self, message: &Value) {
        match event_type(message) {
            "hello" => {
                let envelope: Envelope =
                    serde_json::from_value(message.clone()).unwrap_or_default();
                if envelope.protocol_version != Some(PROTOCOL_VERSION) {
                    self.notice(&format!(
                        "Protocol version mismatch: expected {PROTOCOL_VERSION}, got {:?}",
                        envelope.protocol_version
                    ));
                }
                self.apply_state(message);
                self.status = "Ready".into();
            }
            "turn_started" => {
                self.busy = true;
                self.started = Some(Instant::now());
                self.approval = None;
                self.clear_selection();
                let prompt = string_field(message, "prompt");
                if !self.transcript.last().is_some_and(|item| {
                    item.kind == ItemKind::User
                        && (item.text == prompt || item.text.starts_with(&format!("{prompt}\n")))
                }) {
                    self.transcript
                        .push(TranscriptItem::new(ItemKind::User, prompt));
                }
                self.stream_iteration = None;
                self.auto_follow = true;
                self.status = "Working".into();
            }
            "thinking_delta" => {
                if let Some(item) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| item.kind == ItemKind::Thought && !item.thought_done)
                {
                    item.text.push_str(string_field(message, "text"));
                } else {
                    self.transcript.push(TranscriptItem::new(
                        ItemKind::Thought,
                        string_field(message, "text"),
                    ));
                }
            }
            "thinking_done" => {
                let text = string_field(message, "text");
                let item = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| item.kind == ItemKind::Thought && !item.thought_done);
                if let Some(item) = item {
                    if !text.is_empty() {
                        item.text = text.to_owned();
                    }
                    item.thought_done = true;
                    item.char_count = item.text.chars().count();
                    item.line_count = item.text.lines().count().max(1);
                    item.expanded = false;
                } else {
                    let mut item = TranscriptItem::new(ItemKind::Thought, text);
                    item.thought_done = true;
                    item.char_count = item.text.chars().count();
                    item.line_count = item.text.lines().count().max(1);
                    self.transcript.push(item);
                }
            }
            "text_delta" => {
                let iteration = message.get("iteration").and_then(Value::as_u64);
                if self.stream_iteration != iteration {
                    self.transcript.push(TranscriptItem::new(
                        ItemKind::Assistant,
                        string_field(message, "text"),
                    ));
                    self.stream_iteration = iteration;
                } else if let Some(item) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| item.kind == ItemKind::Assistant)
                {
                    item.text.push_str(string_field(message, "text"));
                }
            }
            "tool_requested" => {
                let name = string_field(message, "name");
                let summary = string_field(message, "summary");
                let mut item = TranscriptItem::new(
                    ItemKind::Tool,
                    if summary.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{name} {summary}")
                    },
                );
                item.call_id = string_field(message, "call_id").to_owned();
                item.tool_name = name.to_owned();
                item.tool_state = "requested".into();
                self.transcript.push(item);
            }
            "tool_started" => {
                self.update_tool(string_field(message, "call_id"), |item| {
                    item.tool_state = "running".into()
                });
            }
            "tool_completed" => {
                self.update_tool(string_field(message, "call_id"), |item| {
                    item.error = bool_field(message, "error");
                    item.truncated = bool_field(message, "truncated");
                    item.tool_state = if item.error {
                        "error".into()
                    } else if item.truncated {
                        "truncated".into()
                    } else {
                        "ok".into()
                    };
                    let preview = string_field(message, "preview");
                    if item.error || item.truncated {
                        if !preview.is_empty() {
                            item.text.push_str(" — ");
                            item.text.push_str(preview);
                        }
                    }
                });
            }
            "approval_requested" => {
                self.approval = Some(Approval {
                    request_id: string_field(message, "request_id").to_owned(),
                    category: string_field(message, "category").to_owned(),
                    details: string_field(message, "details").to_owned(),
                });
                self.status = "Approval needed".into();
            }
            "approval_resolved" => {
                if self.approval.as_ref().is_some_and(|approval| {
                    approval.request_id == string_field(message, "request_id")
                }) {
                    self.approval = None;
                }
            }
            "usage_updated" => {
                self.usage.input = message.get("input_tokens").and_then(Value::as_u64);
                self.usage.output = message.get("output_tokens").and_then(Value::as_u64);
                self.usage.cached = message.get("cached_tokens").and_then(Value::as_u64);
                self.usage.total = message.get("total_tokens").and_then(Value::as_u64);
            }
            "status" => {
                let text = string_field(message, "message");
                self.transcript
                    .push(TranscriptItem::new(ItemKind::Notice, text));
                self.status = text.lines().next().unwrap_or_default().to_owned();
                self.auto_follow = true;
            }
            "prompt_queued" => {
                self.status = format!("Queued: {}", string_field(message, "preview"))
            }
            "queue_updated" => {
                self.queue_count = message
                    .get("pending")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
            }
            "turn_completed" => {
                let final_text = string_field(message, "final_text");
                if let Some(item) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| item.kind == ItemKind::Assistant)
                {
                    if item.text.is_empty() {
                        item.text = final_text.to_owned();
                    } else if final_text.starts_with(&item.text) {
                        item.text.push_str(&final_text[item.text.len()..]);
                    }
                } else if !final_text.is_empty() {
                    self.transcript
                        .push(TranscriptItem::new(ItemKind::Assistant, final_text));
                }
                self.busy = false;
                self.started = None;
                self.approval = None;
                if bool_field(message, "cancelled") {
                    self.status = format!(
                        "[Interrupted in {:.1}s]",
                        message
                            .get("elapsed_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                            / 1000.0
                    );
                } else {
                    self.status = format!(
                        "[Done in {:.1}s]",
                        message
                            .get("elapsed_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                            / 1000.0
                    );
                }
            }
            "turn_error" => {
                self.busy = false;
                self.started = None;
                self.approval = None;
                self.status = format!("[Error: {}]", string_field(message, "error"));
            }
            "command_result" => {
                self.apply_state(message.get("state").unwrap_or(&Value::Null));
                let output = string_field(message, "output");
                let command = string_field(message, "command");
                let ok = bool_field(message, "ok");
                let parts: Vec<&str> = command.split_whitespace().collect();
                let command_verb = parts.first().copied().unwrap_or("");
                let command_sub = parts.get(1).copied().unwrap_or("").to_ascii_lowercase();
                let replay = if ok && command_verb == "/history" {
                    crate::protocol::transcript_turns(message)
                } else {
                    None
                };
                let mut suppress_output = false;
                if ok && command_verb == "/rename" && output.starts_with("Renamed chat to: ") {
                    self.status = output.to_owned();
                }
                if ok && matches!(command_verb, "/delete" | "/new") {
                    self.clear_transcript();
                    self.usage = UsageState::default();
                    if command_verb == "/delete" {
                        self.pending_attachments.clear();
                    }
                    self.status = if command_verb == "/delete" {
                        "Chat deleted; started fresh".into()
                    } else {
                        "Saved previous chat; started fresh.".into()
                    };
                } else if ok && command_verb == "/cd" && output.starts_with("Workspace:") {
                    self.clear_transcript();
                    self.pending_attachments.clear();
                } else if ok && command_verb == "/history" {
                    if command_sub == "delete" {
                        if replay.as_ref().is_some_and(Vec::is_empty) {
                            self.clear_transcript();
                            self.pending_attachments.clear();
                            self.status = "Chat deleted; started fresh".into();
                        }
                    } else if let Some(turns) = replay.as_ref() {
                        self.load_replay(turns);
                        self.status = output.lines().next().unwrap_or("Resumed").to_owned();
                        suppress_output = true;
                    }
                }
                if !output.is_empty() && !suppress_output {
                    self.transcript.push(TranscriptItem::new(
                        if ok {
                            ItemKind::Command
                        } else {
                            ItemKind::Error
                        },
                        format!("⌘ {command}\n{output}"),
                    ));
                }
                if !ok {
                    self.status = if output.to_ascii_lowercase().contains("unknown command") {
                        "Unknown command".into()
                    } else {
                        "Command failed".into()
                    };
                }
            }
            "state" => {
                self.apply_state(message.get("state").unwrap_or(&Value::Null));
            }
            "protocol_error" => self.notice(&format!(
                "Protocol error: {}",
                string_field(message, "error")
            )),
            "bye" => {
                self.backend_closed = true;
                self.stdout_closed = true;
                if self.status == "Starting Python backend..." || self.status == "Ready" {
                    self.status = "disconnected".into();
                }
            }
            _ => self.notice(&format!(
                "Ignored unknown backend message: {}",
                event_type(message)
            )),
        }
    }

    fn apply_state(&mut self, state: &Value) {
        if let Some(value) = state.get("workspace").and_then(Value::as_str) {
            self.header.workspace = value.to_owned();
        }
        if let Some(value) = state.get("provider").and_then(Value::as_str) {
            self.header.provider = value.to_owned();
        }
        if let Some(value) = state.get("model").and_then(Value::as_str) {
            self.header.model = value.to_owned();
        }
        if let Some(value) = state.get("sandbox").and_then(Value::as_str) {
            self.header.sandbox = value.to_owned();
        }
        self.header.context_window = state.get("context_window").and_then(Value::as_u64);
        self.header.max_output_tokens = state.get("max_output_tokens").and_then(Value::as_u64);
        self.header.session_id = state
            .get("session_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(count) = state.get("history_count").and_then(Value::as_u64) {
            self.header.history_count = count as usize;
        }
        if state.get("recent_sessions").is_some() {
            self.recent_sessions = crate::protocol::recent_sessions(state);
        }
    }

    fn load_replay(&mut self, turns: &[ReplayTurn]) {
        self.clear_transcript();
        for turn in turns {
            let kind = if turn.role == "user" {
                ItemKind::User
            } else {
                ItemKind::Assistant
            };
            self.transcript
                .push(TranscriptItem::new(kind, turn.content.clone()));
        }
        self.auto_follow = true;
        self.scroll = usize::MAX;
    }

    fn update_tool(&mut self, call_id: &str, update: impl FnOnce(&mut TranscriptItem)) {
        if let Some(item) = self
            .transcript
            .iter_mut()
            .rev()
            .find(|item| item.kind == ItemKind::Tool && item.call_id == call_id)
        {
            update(item);
        }
    }

    pub fn notice(&mut self, text: &str) {
        self.transcript
            .push(TranscriptItem::new(ItemKind::Notice, text));
        self.status = text.lines().next().unwrap_or_default().to_owned();
        self.auto_follow = true;
    }

    fn clear_transcript(&mut self) {
        self.transcript.clear();
        self.thought_hitboxes.clear();
        self.tab_hitboxes.clear();
        self.tab_hover = None;
        self.scroll = 0;
        self.auto_follow = true;
        self.stream_iteration = None;
        self.usage = UsageState::default();
        self.clear_selection();
    }

    pub fn set_tab_hitboxes(&mut self, hitboxes: Vec<TabHitbox>) {
        self.tab_hitboxes = hitboxes;
    }

    pub fn clear_tab_hitboxes(&mut self) {
        self.tab_hitboxes.clear();
    }

    pub fn clear_selection(&mut self) {
        self.selection = None;
        self.drag_state = None;
    }

    pub fn set_transcript_layout(&mut self, area: Rect, offset: usize, rows: Vec<String>) {
        self.transcript_area = area;
        self.transcript_offset = offset;
        self.transcript_rows = rows;
    }

    pub fn autocomplete_matches(&self) -> Vec<usize> {
        if self.approval.is_some() || self.autocomplete_dismissed {
            return Vec::new();
        }
        let query = self.composer.trim_start().to_ascii_lowercase();
        if !query.starts_with('/') {
            return Vec::new();
        }
        COMMANDS
            .iter()
            .enumerate()
            .filter_map(|(index, command)| command.completion.starts_with(&query).then_some(index))
            .collect()
    }

    pub fn autocomplete_selected_command(&self) -> Option<CommandSpec> {
        let matches = self.autocomplete_matches();
        matches
            .get(
                self.autocomplete_selected
                    .min(matches.len().saturating_sub(1)),
            )
            .map(|index| COMMANDS[*index])
    }

    pub fn dismiss_autocomplete(&mut self) {
        self.autocomplete_dismissed = true;
    }

    pub fn mark_disconnected(&mut self, stderr_lines: &[String]) {
        if self.disconnect_reported {
            return;
        }
        self.disconnect_reported = true;
        self.backend_closed = true;
        self.busy = false;
        self.started = None;
        self.approval = None;
        self.status = "disconnected".into();
        let mut text = String::from("[Backend exited]");
        if !stderr_lines.is_empty() {
            text.push('\n');
            text.push_str(&stderr_lines.join("\n"));
        }
        self.transcript
            .push(TranscriptItem::new(ItemKind::Notice, text));
        self.auto_follow = true;
    }

    pub fn mark_backend_write_error(&mut self, error: &std::io::Error) {
        if error.kind() == std::io::ErrorKind::BrokenPipe
            || error.kind() == std::io::ErrorKind::UnexpectedEof
        {
            self.backend_closed = true;
            self.busy = false;
            self.started = None;
            self.approval = None;
            self.status = "disconnected".into();
        } else {
            self.notice(&format!("Backend write failed: {error}"));
        }
    }

    pub fn show_stderr(&mut self, lines: &[String]) {
        let text = if lines.is_empty() {
            "No backend stderr captured.".to_owned()
        } else {
            lines
                .iter()
                .rev()
                .take(30)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        };
        self.notice(&format!("Backend stderr:\n{text}"));
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Vec<Action> {
        // Copy is deliberate and takes precedence over cancel/quit and modals.
        if self.selection.is_some()
            && ((matches!(key.code, KeyCode::Char('c' | 'C'))
                && key.modifiers.contains(KeyModifiers::CONTROL))
                || (key.code == KeyCode::Char('y')
                    && self.composer.is_empty()
                    && self.approval.is_none()
                    && key.modifiers.is_empty()))
        {
            let text = self.selection_text();
            self.clear_selection();
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![Action::Copy(text)]
            };
        }
        if key.code == KeyCode::Esc && self.selection.is_some() {
            self.clear_selection();
            return Vec::new();
        }
        if self.approval.is_some() {
            return self.handle_approval_key(key);
        }
        if matches!(key.code, KeyCode::Char('v' | 'V'))
            && key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            if self.clipboard_pending {
                return Vec::new();
            }
            self.clipboard_pending = true;
            self.status = "Reading clipboard…".into();
            return vec![Action::ReadClipboard];
        }
        let matches = self.autocomplete_matches();
        if !matches.is_empty() {
            match key.code {
                KeyCode::Up => {
                    self.autocomplete_selected = self.autocomplete_selected.saturating_sub(1);
                    return Vec::new();
                }
                KeyCode::Down => {
                    self.autocomplete_selected =
                        (self.autocomplete_selected + 1).min(matches.len() - 1);
                    return Vec::new();
                }
                KeyCode::Tab => {
                    if let Some(command) = self.autocomplete_selected_command() {
                        self.complete_command(command);
                    }
                    return Vec::new();
                }
                KeyCode::Esc => {
                    self.dismiss_autocomplete();
                    return Vec::new();
                }
                KeyCode::Enter => {
                    let typed = self.composer.trim();
                    if let Some(command) = self.autocomplete_selected_command() {
                        if typed.eq_ignore_ascii_case(command.completion) {
                            if command.takes_arguments {
                                self.complete_command(command);
                                return Vec::new();
                            }
                            return self.submit_composer();
                        }
                        if command.completion.starts_with(&typed.to_ascii_lowercase()) {
                            self.complete_command(command);
                            return Vec::new();
                        }
                    }
                }
                _ => {}
            }
        }
        if key.code == KeyCode::Esc {
            self.clear_selection();
            return Vec::new();
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => {
                    if self.busy {
                        return vec![Action::Cancel];
                    }
                    if !self.composer.is_empty() {
                        self.composer.clear();
                        self.cursor = 0;
                    } else {
                        self.quit = true;
                        return vec![Action::Quit];
                    }
                    return Vec::new();
                }
                KeyCode::Char('d') if self.composer.is_empty() => {
                    self.quit = true;
                    return vec![Action::Quit];
                }
                KeyCode::Char('t') => {
                    if !self.toggle_latest_thought() {
                        self.notice(
                            "No thought blocks yet (set THINKING_REQUEST=auto to request reasoning).",
                        );
                    }
                    return Vec::new();
                }
                KeyCode::Char('u') => {
                    let before = self.composer[..self.cursor]
                        .rfind('\n')
                        .map_or(0, |i| i + 1);
                    self.composer.replace_range(before..self.cursor, "");
                    self.cursor = before;
                    self.autocomplete_dismissed = false;
                    self.autocomplete_selected = 0;
                    return Vec::new();
                }
                KeyCode::Char('w') => {
                    let prefix = &self.composer[..self.cursor];
                    let start = prefix
                        .trim_end_matches(char::is_whitespace)
                        .rfind(char::is_whitespace)
                        .map_or(0, |index| {
                            index + prefix[index..].chars().next().unwrap().len_utf8()
                        });
                    self.composer.replace_range(start..self.cursor, "");
                    self.cursor = start;
                    self.autocomplete_dismissed = false;
                    self.autocomplete_selected = 0;
                    return Vec::new();
                }
                _ => {}
            }
        }
        match key.code {
            KeyCode::Enter
                if key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                self.insert("\n");
            }
            KeyCode::Enter => return self.submit_composer(),
            KeyCode::Char(ch) => self.insert(&ch.to_string()),
            KeyCode::Left => self.cursor = previous_boundary(&self.composer, self.cursor),
            KeyCode::Right => self.cursor = next_boundary(&self.composer, self.cursor),
            KeyCode::Home => {
                self.cursor = self.composer[..self.cursor]
                    .rfind('\n')
                    .map_or(0, |i| i + 1)
            }
            KeyCode::End if self.composer.is_empty() => {
                self.auto_follow = true;
                self.scroll = usize::MAX;
            }
            KeyCode::End => {
                self.cursor = self.composer[self.cursor..]
                    .find('\n')
                    .map_or(self.composer.len(), |i| self.cursor + i)
            }
            KeyCode::Backspace
                if key.modifiers.contains(KeyModifiers::ALT)
                    && !self.pending_attachments.is_empty() =>
            {
                self.pop_attachment();
            }
            KeyCode::Backspace if self.cursor == 0 && !self.pending_attachments.is_empty() => {
                self.pop_attachment();
            }
            KeyCode::Backspace if self.cursor > 0 => {
                let start = previous_boundary(&self.composer, self.cursor);
                self.composer.replace_range(start..self.cursor, "");
                self.cursor = start;
                self.autocomplete_dismissed = false;
                self.autocomplete_selected = 0;
            }
            KeyCode::Delete if self.cursor < self.composer.len() => {
                let end = next_boundary(&self.composer, self.cursor);
                self.composer.replace_range(self.cursor..end, "");
                self.autocomplete_dismissed = false;
                self.autocomplete_selected = 0;
            }
            KeyCode::Up => self.move_or_recall_up(),
            KeyCode::Down => self.move_or_recall_down(),
            KeyCode::PageUp => {
                self.auto_follow = false;
                self.scroll = self.scroll.saturating_sub(8);
            }
            KeyCode::PageDown => self.scroll = self.scroll.saturating_add(8),
            _ => {}
        }
        Vec::new()
    }

    fn handle_approval_key(&mut self, key: KeyEvent) -> Vec<Action> {
        let decision = match key.code {
            KeyCode::Esc => Some("no"),
            KeyCode::Char('y') | KeyCode::Char('Y') => Some("yes"),
            KeyCode::Char('s') | KeyCode::Char('S') => Some("session"),
            KeyCode::Char('n') | KeyCode::Char('N') => Some("no"),
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let request_id = self.approval.as_ref().unwrap().request_id.clone();
                self.approval = None;
                self.status = "Cancelling after denying approval".into();
                return vec![
                    Action::Approval {
                        request_id,
                        decision: "no".into(),
                    },
                    Action::Cancel,
                ];
            }
            _ => None,
        };
        if let Some(decision) = decision {
            let request_id = self.approval.as_ref().unwrap().request_id.clone();
            self.approval = None;
            vec![Action::Approval {
                request_id,
                decision: decision.into(),
            }]
        } else {
            Vec::new()
        }
    }

    fn submit_composer(&mut self) -> Vec<Action> {
        let text = self.composer.trim().to_owned();
        if text.is_empty() {
            return Vec::new();
        }
        self.history.push(text.clone());
        self.history_index = None;
        self.history_draft.clear();
        self.composer.clear();
        self.cursor = 0;
        self.autocomplete_dismissed = false;
        self.autocomplete_selected = 0;
        self.auto_follow = true;
        self.scroll = usize::MAX;
        if text.eq_ignore_ascii_case("/clear") {
            self.clear_transcript();
            self.status = "Display cleared (context kept)".into();
            return Vec::new();
        }
        if text == "/quit" || text == "/exit" {
            self.quit = true;
            return vec![Action::Quit];
        }
        if text == "/stderr" {
            return vec![Action::ShowStderr];
        }
        if let Some(rest) = text.strip_prefix("/detach") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                self.handle_detach(rest.trim());
                return Vec::new();
            }
        }
        if text.starts_with('/') {
            let id = self.next_command_id;
            self.next_command_id += 1;
            vec![Action::Command { id, text }]
        } else {
            let attachments = std::mem::take(&mut self.pending_attachments);
            let display_text = if attachments.is_empty() {
                text.clone()
            } else {
                let tags = attachments
                    .iter()
                    .map(|attachment| format!("[image: {}]", attachment.name))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("{text}\n{tags}")
            };
            self.transcript
                .push(TranscriptItem::new(ItemKind::User, display_text));
            if attachments.is_empty() {
                vec![Action::Submit(text)]
            } else {
                vec![Action::SubmitAttachments { text, attachments }]
            }
        }
    }

    fn insert(&mut self, text: &str) {
        self.composer.insert_str(self.cursor, text);
        self.cursor += text.len();
        self.autocomplete_dismissed = false;
        self.autocomplete_selected = 0;
    }

    fn complete_command(&mut self, command: CommandSpec) {
        self.composer = command.completion.to_owned();
        if command.takes_arguments {
            self.composer.push(' ');
        }
        self.cursor = self.composer.len();
        self.autocomplete_dismissed = false;
        self.autocomplete_selected = 0;
    }

    fn move_or_recall_up(&mut self) {
        if self.move_wrapped_cursor(false) {
            return;
        }
        if self.history_index.is_some() {
            self.recall_up();
            return;
        }
        let before = &self.composer[..self.cursor];
        if let Some(line_start) = before.rfind('\n').map(|index| index + 1) {
            let column = before[line_start..].chars().count();
            let previous_end = line_start.saturating_sub(1);
            let previous_start = self.composer[..previous_end]
                .rfind('\n')
                .map_or(0, |index| index + 1);
            let previous_len = self.composer[previous_start..previous_end].chars().count();
            self.cursor = char_offset(&self.composer, previous_start, column.min(previous_len));
        } else if self.composer.contains('\n') && self.cursor > 0 {
            self.cursor = 0;
        } else {
            self.recall_up();
        }
    }

    fn move_or_recall_down(&mut self) {
        if self.move_wrapped_cursor(true) {
            return;
        }
        if self.history_index.is_some() {
            self.recall_down();
            return;
        }
        let after = &self.composer[self.cursor..];
        if let Some(newline) = after.find('\n') {
            let current_start = self.composer[..self.cursor]
                .rfind('\n')
                .map_or(0, |index| index + 1);
            let column = self.composer[current_start..self.cursor].chars().count();
            let next_start = self.cursor + newline + 1;
            let next_len = self.composer[next_start..]
                .split('\n')
                .next()
                .unwrap_or("")
                .chars()
                .count();
            self.cursor = char_offset(&self.composer, next_start, column.min(next_len));
        } else if self.composer.contains('\n') && self.cursor < self.composer.len() {
            self.cursor = self.composer.len();
        } else {
            self.recall_down();
        }
    }

    fn recall_up(&mut self) {
        if self.history.is_empty() {
            return;
        }
        match self.history_index {
            None => {
                self.history_draft = self.composer.clone();
                self.history_index = Some(self.history.len() - 1);
            }
            Some(0) => {}
            Some(index) => self.history_index = Some(index - 1),
        }
        if let Some(index) = self.history_index {
            self.composer = self.history[index].clone();
            self.cursor = self.composer.len();
        }
    }

    fn move_wrapped_cursor(&mut self, down: bool) -> bool {
        if self.composer_width == 0 || self.history_index.is_some() {
            return false;
        }
        let layout = ComposerLayout::new(&self.composer, self.cursor, self.composer_width);
        let target = if down {
            layout.cursor_row + 1
        } else if layout.cursor_row > 0 {
            layout.cursor_row - 1
        } else {
            return false;
        };
        if let Some((byte, _, _)) = layout
            .positions
            .iter()
            .filter(|(_, row, _)| *row == target)
            .min_by_key(|(_, _, col)| col.abs_diff(layout.cursor_col))
        {
            self.cursor = *byte;
            return true;
        }
        false
    }

    fn recall_down(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };
        if index + 1 < self.history.len() {
            self.history_index = Some(index + 1);
            self.composer = self.history[index + 1].clone();
        } else {
            self.history_index = None;
            self.composer = std::mem::take(&mut self.history_draft);
        }
        self.cursor = self.composer.len();
    }

    pub fn toggle_latest_thought(&mut self) -> bool {
        if let Some(item) = self
            .transcript
            .iter_mut()
            .rev()
            .find(|item| item.kind == ItemKind::Thought && item.thought_done)
        {
            item.expanded = !item.expanded;
            true
        } else {
            false
        }
    }

    fn point_at(&self, column: u16, row: u16, clamp: bool) -> Option<TranscriptPoint> {
        let area = self.transcript_area;
        if area.width == 0 || area.height == 0 {
            return None;
        }
        let max_x = area.x + area.width - 1;
        let max_y = area.y + area.height - 1;
        let inside = column >= area.x && column <= max_x && row >= area.y && row <= max_y;
        if !inside && !clamp {
            return None;
        }
        let row = row.clamp(area.y, max_y);
        let column = column.clamp(area.x, max_x);
        let line = self.transcript_offset + (row - area.y) as usize;
        let line_len = self
            .transcript_rows
            .get(line)
            .map(|text| text.chars().count())
            .unwrap_or(0);
        let col = (column - area.x) as usize;
        Some(TranscriptPoint {
            line,
            col: col.min(line_len),
        })
    }

    pub fn normalized_selection(&self) -> Option<(TranscriptPoint, TranscriptPoint)> {
        let selection = self.selection?;
        let (start, end) = (selection.anchor, selection.focus);
        let reversed = start.line > end.line || (start.line == end.line && start.col > end.col);
        Some(if reversed { (end, start) } else { (start, end) })
    }

    pub fn normalized_selection_points(&self) -> Option<((usize, usize), (usize, usize))> {
        self.normalized_selection()
            .map(|(start, end)| ((start.line, start.col), (end.line, end.col)))
    }

    pub fn selection_text(&self) -> String {
        let Some((start, end)) = self.normalized_selection() else {
            return String::new();
        };
        if self.transcript_rows.is_empty() {
            return String::new();
        }
        let mut lines = Vec::new();
        for line_index in start.line..=end.line {
            let row = self
                .transcript_rows
                .get(line_index)
                .cloned()
                .unwrap_or_default();
            let chars: Vec<char> = row.chars().collect();
            let from = if line_index == start.line {
                start.col.min(chars.len())
            } else {
                0
            };
            let to = if line_index == end.line {
                (end.col + 1).min(chars.len())
            } else {
                chars.len()
            };
            let chunk: String = if from < to {
                chars[from..to].iter().collect()
            } else {
                String::new()
            };
            lines.push(chunk.trim_end().to_owned());
        }
        while lines.last().is_some_and(|line| line.is_empty()) {
            lines.pop();
        }
        lines.join("\n")
    }

    fn tab_hit(&self, column: u16, row: u16) -> Option<TabTarget> {
        let contains = |rect: Rect| {
            column >= rect.x
                && column < rect.x + rect.width
                && row >= rect.y
                && row < rect.y + rect.height
        };
        if let Some(hitbox) = self
            .tab_hitboxes
            .iter()
            .filter(|hitbox| matches!(hitbox.target, TabTarget::Close(_)))
            .find(|hitbox| contains(hitbox.rect))
        {
            return Some(hitbox.target);
        }
        self.tab_hitboxes
            .iter()
            .find(|hitbox| contains(hitbox.rect))
            .map(|hitbox| hitbox.target)
    }

    fn command_action(&mut self, text: &str) -> Action {
        let id = self.next_command_id;
        self.next_command_id += 1;
        Action::Command {
            id,
            text: text.to_owned(),
        }
    }

    fn activate_tab(&mut self, target: TabTarget) -> Vec<Action> {
        if self.approval.is_some() {
            return Vec::new();
        }
        if self.busy {
            self.notice("Turn in progress — wait or run /cancel first.");
            return Vec::new();
        }
        match target {
            TabTarget::New => {
                if self.header.history_count == 0 {
                    self.clear_selection();
                    self.notice("Already on a new chat");
                    return Vec::new();
                }
                self.clear_selection();
                self.thought_hitboxes.clear();
                vec![self.command_action("/new")]
            }
            TabTarget::Pill(index) => {
                let Some(session) = self.recent_sessions.get(index) else {
                    return Vec::new();
                };
                if self.header.session_id.as_deref() == Some(session.id.as_str()) {
                    self.clear_selection();
                    return Vec::new();
                }
                let text = format!("/history open {}", session.id);
                self.clear_selection();
                self.thought_hitboxes.clear();
                vec![self.command_action(&text)]
            }
            TabTarget::Close(index) => {
                let Some(session) = self.recent_sessions.get(index) else {
                    return Vec::new();
                };
                let text = format!("/history delete {}", session.id);
                self.clear_selection();
                self.thought_hitboxes.clear();
                vec![self.command_action(&text)]
            }
        }
    }

    #[cfg(test)]
    pub fn handle_mouse(&mut self, kind: MouseEventKind, column: u16, row: u16) -> Option<String> {
        self.handle_mouse_actions(kind, column, row).1
    }

    pub fn handle_mouse_actions(
        &mut self,
        kind: MouseEventKind,
        column: u16,
        row: u16,
    ) -> (Vec<Action>, Option<String>) {
        match kind {
            MouseEventKind::Moved => {
                self.tab_hover = self.tab_hit(column, row);
                return (Vec::new(), None);
            }
            MouseEventKind::ScrollUp => {
                self.auto_follow = false;
                self.scroll = self.scroll.saturating_sub(3);
            }
            MouseEventKind::ScrollDown => {
                self.scroll = self.scroll.saturating_add(3);
            }
            MouseEventKind::Down(button @ (MouseButton::Left | MouseButton::Right)) => {
                if let Some(target) = self.tab_hit(column, row) {
                    if self.approval.is_some() {
                        return (Vec::new(), None);
                    }
                    if button == MouseButton::Left {
                        return (self.activate_tab(target), None);
                    }
                    return (Vec::new(), None);
                }
                self.clear_selection();
                if button == MouseButton::Left {
                    if let Some(hitbox) = self.thought_hitboxes.iter().find(|hitbox| {
                        column >= hitbox.rect.x
                            && column < hitbox.rect.x + hitbox.rect.width
                            && row >= hitbox.rect.y
                            && row < hitbox.rect.y + hitbox.rect.height
                    }) {
                        if let Some(item) = self.transcript.get_mut(hitbox.item_index) {
                            item.expanded = !item.expanded;
                        }
                    }
                }
                if button == MouseButton::Left {
                    if let Some(anchor) = self.point_at(column, row, false) {
                        self.drag_state = Some(DragState {
                            button,
                            anchor,
                            moved: false,
                        });
                    }
                }
            }
            MouseEventKind::Drag(button @ (MouseButton::Left | MouseButton::Right)) => {
                let Some(state) = self.drag_state else {
                    return (Vec::new(), None);
                };
                if state.button != button {
                    return (Vec::new(), None);
                }
                if let Some(point) = self.point_at(column, row, true) {
                    let moved = state.moved || point != state.anchor;
                    if moved {
                        self.drag_state = Some(DragState {
                            button,
                            anchor: state.anchor,
                            moved: true,
                        });
                        self.selection = Some(Selection {
                            anchor: state.anchor,
                            focus: point,
                        });
                    }
                }
            }
            MouseEventKind::Up(button @ (MouseButton::Left | MouseButton::Right)) => {
                let Some(state) = self.drag_state.take() else {
                    return (Vec::new(), None);
                };
                if state.button != button {
                    self.drag_state = Some(state);
                    return (Vec::new(), None);
                }
                let mut moved = state.moved;
                if let Some(point) = self.point_at(column, row, true) {
                    if point != state.anchor {
                        moved = true;
                        self.selection = Some(Selection {
                            anchor: state.anchor,
                            focus: point,
                        });
                    }
                }
                if !moved && button == MouseButton::Right {
                    self.clear_selection();
                }
            }
            _ => {}
        }
        (Vec::new(), None)
    }

    pub fn handle_paste(&mut self, pasted: &str) {
        self.clear_selection();
        if let Some(paths) = clipboard::parse_image_paths(pasted) {
            for path in paths {
                let name = path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .map(str::to_owned);
                if let Err(message) = self.attach_image_file(path, name.as_deref()) {
                    self.notice(&message);
                }
            }
            return;
        }
        // Bracketed paste may contain CRLF or bare CR. Ratatui treats these
        // differently from newlines; normalize before storing byte offsets.
        let text = pasted.replace("\r\n", "\n").replace('\r', "\n");
        let text: String = text
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        self.insert(&text.replace('\t', "    "));
    }

    pub fn attach_image_file(
        &mut self,
        path: PathBuf,
        display_name: Option<&str>,
    ) -> Result<(), String> {
        if self.pending_attachments.len() >= MAX_ATTACHMENTS {
            return Err(format!(
                "Attachment limit reached: maximum {MAX_ATTACHMENTS} images per message."
            ));
        }
        let metadata = std::fs::metadata(&path)
            .map_err(|_| format!("Attachment file not found: {}", path.display()))?;
        if !metadata.is_file() {
            return Err(format!(
                "Attachment is not a regular file: {}",
                path.display()
            ));
        }
        if metadata.len() > MAX_IMAGE_BYTES {
            return Err(format!(
                "Attachment '{}' is {} bytes; the maximum is {MAX_IMAGE_BYTES} bytes (10 MiB).",
                path.display(),
                metadata.len()
            ));
        }
        if metadata.len() == 0 {
            return Err(format!("Attachment '{}' is empty.", path.display()));
        }
        if !clipboard::is_image_extension(&path) {
            return Err(format!(
                "Attachment '{}' is not a supported PNG, JPEG, WebP or GIF image.",
                path.display()
            ));
        }
        let mime_type = match path
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("png") => "image/png",
            Some("jpg" | "jpeg") => "image/jpeg",
            Some("webp") => "image/webp",
            Some("gif") => "image/gif",
            _ => "application/octet-stream",
        };
        let name = display_name
            .map(str::to_owned)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                path.file_name()
                    .and_then(|value| value.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "image".to_owned());
        self.pending_attachments.push(Attachment {
            path,
            mime_type: mime_type.to_owned(),
            name,
            size: metadata.len(),
        });
        Ok(())
    }

    pub fn attach_image_bytes(&mut self, bytes: Vec<u8>, name: &str) -> Result<(), String> {
        if self.pending_attachments.len() >= MAX_ATTACHMENTS {
            return Err(format!(
                "Attachment limit reached: maximum {MAX_ATTACHMENTS} images per message."
            ));
        }
        if bytes.len() as u64 > MAX_IMAGE_BYTES {
            return Err(format!(
                "Clipboard image is {} bytes; the maximum is {MAX_IMAGE_BYTES} bytes (10 MiB).",
                bytes.len()
            ));
        }
        let Some(mime_type) = clipboard::sniff_image_mime(&bytes) else {
            return Err("Clipboard image is not a supported PNG, JPEG, WebP or GIF image.".into());
        };
        let path = clipboard::save_image_bytes(&bytes, name)
            .map_err(|error| format!("Could not save clipboard image: {error}"))?;
        let display_name = if name.trim().is_empty() {
            "clipboard.png".to_owned()
        } else {
            name.to_owned()
        };
        self.pending_attachments.push(Attachment {
            path,
            mime_type: mime_type.to_owned(),
            name: display_name,
            size: bytes.len() as u64,
        });
        Ok(())
    }

    pub fn apply_clipboard(
        &mut self,
        result: Result<clipboard::ClipboardData, clipboard::ReadError>,
    ) {
        self.clipboard_pending = false;
        match result {
            Ok(clipboard::ClipboardData::Image(bytes, name)) => {
                let size = bytes.len().div_ceil(1024);
                match self.attach_image_bytes(bytes, &name) {
                    Ok(()) => self.status = format!("Attached image: {name} ({size} KB)"),
                    Err(message) => self.notice(&message),
                }
            }
            Ok(clipboard::ClipboardData::Text(text)) => self.handle_paste(&text),
            Err(error) => self.notice(error.notice()),
        }
    }

    pub fn pop_attachment(&mut self) -> Option<Attachment> {
        let attachment = self.pending_attachments.pop();
        if let Some(attachment) = attachment.as_ref() {
            self.status = format!("Detached {}", attachment.name);
        }
        attachment
    }

    fn handle_detach(&mut self, argument: &str) {
        if self.pending_attachments.is_empty() {
            self.notice("No pending image attachments.");
            return;
        }
        let argument = argument.trim();
        if argument.is_empty() {
            if let Some(attachment) = self.pop_attachment() {
                self.notice(&format!("Detached {}.", attachment.name));
            }
            return;
        }
        if argument.eq_ignore_ascii_case("all") {
            let count = self.pending_attachments.len();
            self.pending_attachments.clear();
            self.notice(&format!("Detached {count} image(s)."));
            return;
        }
        match argument.parse::<usize>() {
            Ok(index) if index >= 1 && index <= self.pending_attachments.len() => {
                let attachment = self.pending_attachments.remove(index - 1);
                self.notice(&format!("Detached {}.", attachment.name));
            }
            _ => self.notice("Usage: /detach [n|all]"),
        }
    }

    pub fn mark_stderr(&mut self) {
        self.stderr_count += 1;
    }
}

fn previous_boundary(text: &str, cursor: usize) -> usize {
    text[..cursor]
        .char_indices()
        .last()
        .map_or(0, |(index, _)| index)
}

fn next_boundary(text: &str, cursor: usize) -> usize {
    text[cursor..]
        .char_indices()
        .nth(1)
        .map_or(text.len(), |(index, _)| cursor + index)
}

fn char_offset(text: &str, start: usize, chars: usize) -> usize {
    let line = text[start..].split('\n').next().unwrap_or("");
    line.char_indices()
        .nth(chars)
        .map_or(start + line.len(), |(index, _)| start + index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::{KeyEventKind, KeyEventState};

    fn key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent {
            code,
            modifiers,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        }
    }

    #[test]
    fn thinking_collapses_then_ctrl_t_and_click_expand_it() {
        let mut app = App::default();
        app.apply_message(&serde_json::json!({"type":"thinking_delta","text":"secret thought"}));
        app.apply_message(&serde_json::json!({"type":"thinking_done","text":"secret thought"}));
        let thought = app
            .transcript
            .iter()
            .find(|item| item.kind == ItemKind::Thought)
            .unwrap();
        assert!(thought.thought_done);
        assert!(!thought.expanded);
        app.handle_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(app.transcript.last().unwrap().expanded);
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(0, 0, 12, 1),
            item_index: 0,
        });
        app.handle_mouse(MouseEventKind::Down(MouseButton::Left), 2, 0);
        assert!(!app.transcript[0].expanded);
    }

    #[test]
    fn multiline_paste_and_editing_recover_after_new_chat() {
        let mut app = App::default();
        app.handle_paste("rather than\r\nsomething\relse");
        assert_eq!(app.composer, "rather than\nsomething\nelse");
        app.composer_width = 20;
        app.handle_paste(&"é".repeat(220));
        for code in [
            KeyCode::Left,
            KeyCode::Right,
            KeyCode::Up,
            KeyCode::Down,
            KeyCode::Home,
            KeyCode::End,
            KeyCode::Backspace,
            KeyCode::Delete,
        ] {
            app.handle_key(key(code, KeyModifiers::NONE));
            assert!(app.composer.is_char_boundary(app.cursor));
        }
        app.handle_key(key(KeyCode::Char('w'), KeyModifiers::CONTROL));
        app.handle_key(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.header.history_count = 2;
        assert!(matches!(
            app.activate_tab(TabTarget::New).as_slice(),
            [Action::Command { .. }]
        ));
        app.apply_message(&serde_json::json!({"type":"command_result","command":"/new","ok":true,
            "output":"Saved previous chat; started fresh.","state":{"history_count":0,"session_id":null}}));
        let before = app.composer.clone();
        app.handle_key(key(KeyCode::Char('x'), KeyModifiers::NONE));
        assert_ne!(app.composer, before);
        app.handle_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        assert_eq!(app.composer, before);
        assert!(matches!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE))
                .as_slice(),
            [Action::Submit(_)]
        ));
    }

    #[test]
    fn clipboard_shortcuts_never_block_editing_and_recover_after_timeout() {
        let mut app = App::default();
        for modifiers in [
            KeyModifiers::CONTROL,
            KeyModifiers::ALT,
            KeyModifiers::CONTROL | KeyModifiers::SHIFT,
        ] {
            assert_eq!(
                app.handle_key(key(KeyCode::Char('V'), modifiers)),
                vec![Action::ReadClipboard]
            );
            app.handle_key(key(KeyCode::Char('x'), KeyModifiers::NONE));
            assert!(app.composer.ends_with('x'));
            app.apply_clipboard(Err(clipboard::ReadError::Timeout));
            assert_eq!(app.status, "Clipboard read timed out");
            assert!(!app.clipboard_pending);
        }
        app.apply_clipboard(Ok(clipboard::ClipboardData::Text(
            "than\r\nsomething".into(),
        )));
        assert!(app.composer.ends_with("than\nsomething"));
    }

    #[test]
    fn rename_completes_and_updates_active_tab_immediately() {
        let mut app = App::default();
        app.composer = "/rename".into();
        assert!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE))
                .is_empty()
        );
        assert_eq!(app.composer, "/rename ");
        app.apply_message(&serde_json::json!({"type":"command_result","command":"/rename Project",
            "ok":true,"output":"Renamed chat to: Project",
            "state":{"session_id":"s1","recent_sessions":[{"id":"s1","title":"Project","message_count":2}]}}));
        assert_eq!(app.recent_sessions[0].title, "Project");
        assert_eq!(app.status, "Renamed chat to: Project");
    }

    #[test]
    fn composer_map_wraps_cells_and_tracks_utf8_byte_offsets() {
        let text = format!("{}\nthan\nsomething", "é界".repeat(100));
        let layout = ComposerLayout::new(&text, text.len(), 20);
        assert!(layout.rows.len() > 6);
        assert!(layout.cursor_col < 20);
        assert_eq!(layout.rows.last().unwrap(), "something");
        for (byte, _, col) in layout.positions {
            assert!(text.is_char_boundary(byte));
            assert!(col < 20);
        }
    }

    #[test]
    fn approval_keys_preserve_composer_and_support_escape() {
        let mut app = App::default();
        app.composer = "draft stays here".into();
        app.approval = Some(Approval {
            request_id: "a1".into(),
            category: "shell".into(),
            details: "echo safe".into(),
        });
        let actions = app.handle_key(key(KeyCode::Char('s'), KeyModifiers::NONE));
        assert_eq!(app.composer, "draft stays here");
        assert_eq!(
            actions,
            vec![Action::Approval {
                request_id: "a1".into(),
                decision: "session".into()
            }]
        );
        app.approval = Some(Approval {
            request_id: "a2".into(),
            category: "shell".into(),
            details: "echo safe".into(),
        });
        assert_eq!(
            app.handle_key(key(KeyCode::Esc, KeyModifiers::NONE)),
            vec![Action::Approval {
                request_id: "a2".into(),
                decision: "no".into()
            }]
        );
        for (character, decision) in [('y', "yes"), ('s', "session"), ('n', "no")] {
            app.approval = Some(Approval {
                request_id: format!("a-{character}"),
                category: "shell".into(),
                details: "echo safe".into(),
            });
            assert_eq!(
                app.handle_key(key(KeyCode::Char(character), KeyModifiers::NONE)),
                vec![Action::Approval {
                    request_id: format!("a-{character}"),
                    decision: decision.into()
                }]
            );
            assert_eq!(app.composer, "draft stays here");
        }
    }

    #[test]
    fn composer_submits_commands_with_ids_and_ctrl_c_clears_or_cancels() {
        let mut app = App::default();
        app.composer = "/help".into();
        assert_eq!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            vec![Action::Command {
                id: 1,
                text: "/help".into()
            }]
        );
        app.composer = "draft".into();
        app.handle_key(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.composer.is_empty());
        app.busy = true;
        assert_eq!(
            app.handle_key(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            vec![Action::Cancel]
        );
        app.composer = "saved draft".into();
        app.approval = Some(Approval {
            request_id: "approve-1".into(),
            category: "shell".into(),
            details: "echo x".into(),
        });
        assert_eq!(
            app.handle_key(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            vec![
                Action::Approval {
                    request_id: "approve-1".into(),
                    decision: "no".into(),
                },
                Action::Cancel,
            ]
        );
        assert_eq!(app.composer, "saved draft");
    }

    #[test]
    fn autocomplete_filters_selects_completes_dismisses_and_executes_exact_commands() {
        let mut app = App::default();
        app.composer = "/que".into();
        assert!(
            app.autocomplete_matches()
                .iter()
                .any(|index| COMMANDS[*index].completion == "/queue")
        );
        assert!(
            app.autocomplete_matches()
                .iter()
                .any(|index| COMMANDS[*index].completion == "/queue clear")
        );
        app.handle_key(key(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(
            app.autocomplete_selected_command().unwrap().completion,
            "/queue clear"
        );
        app.handle_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.composer, "/queue clear");
        assert_eq!(
            app.autocomplete_selected_command().unwrap().completion,
            "/queue clear"
        );
        app.composer = "/he".into();
        app.autocomplete_selected = 0;
        app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.composer, "/help");
        assert!(
            app.handle_key(key(KeyCode::Esc, KeyModifiers::NONE))
                .is_empty()
        );
        assert!(app.autocomplete_matches().is_empty());
        assert_eq!(app.composer, "/help");
        app.composer = "/help".into();
        assert_eq!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            vec![Action::Command {
                id: 1,
                text: "/help".into()
            }]
        );
        app.composer = "/queue ".into();
        assert_eq!(
            app.autocomplete_selected_command().unwrap().completion,
            "/queue clear"
        );
        app.approval = Some(Approval {
            request_id: "a1".into(),
            category: "shell".into(),
            details: "echo".into(),
        });
        assert!(app.autocomplete_matches().is_empty());
    }

    #[test]
    fn clear_is_local_busy_safe_and_keeps_backend_state_and_draft() {
        let mut app = App::default();
        app.busy = true;
        app.header.session_id = Some("session-1".into());
        app.header.history_count = 4;
        app.composer = "/clear".into();
        app.transcript
            .push(TranscriptItem::new(ItemKind::Thought, "thought"));
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(1, 1, 10, 1),
            item_index: 0,
        });
        assert!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE))
                .is_empty()
        );
        assert!(app.transcript.is_empty());
        assert!(app.thought_hitboxes.is_empty());
        assert!(app.busy);
        assert_eq!(app.header.session_id.as_deref(), Some("session-1"));
        assert_eq!(app.header.history_count, 4);
        assert_eq!(app.status, "Display cleared (context kept)");
        assert!(app.composer.is_empty());
    }

    #[test]
    fn command_output_does_not_leak_to_status_and_delete_clears_transcript() {
        let mut app = App::default();
        app.apply_message(&serde_json::json!({
            "type":"command_result","command":"/history","ok":true,
            "output":"#1 saved chat\n#2 another chat",
            "state":{"session_id":"s1","history_count":4}
        }));
        assert_eq!(app.status, "Starting Python backend...");
        assert_eq!(app.transcript.last().unwrap().kind, ItemKind::Command);
        app.transcript
            .push(TranscriptItem::new(ItemKind::Thought, "old thought"));
        app.apply_message(&serde_json::json!({
            "type":"command_result","command":"/delete","ok":true,
            "output":"Chat deleted; started fresh.",
            "state":{"session_id":null,"history_count":0}
        }));
        assert_eq!(app.transcript.len(), 1);
        assert_eq!(app.transcript[0].kind, ItemKind::Command);
        assert_eq!(app.status, "Chat deleted; started fresh");
        assert_eq!(app.header.history_count, 0);
        assert!(app.header.session_id.is_none());
    }

    #[test]
    fn argument_taking_exact_autocomplete_completes_instead_of_submitting() {
        let mut app = App::default();
        app.composer = "/history resume".into();
        assert!(
            app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE))
                .is_empty()
        );
        assert_eq!(app.composer, "/history resume ");
    }

    #[test]
    fn multiline_arrow_navigation_moves_cursor_before_history_and_restores_draft() {
        let mut app = App::default();
        app.history = vec!["previous".into()];
        app.composer = "one\ntwo".into();
        app.cursor = app.composer.len();
        app.handle_key(key(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(&app.composer[..app.cursor], "one");
        assert_eq!(app.cursor, 3);
        app.handle_key(key(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.cursor, 0);
        app.handle_key(key(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.composer, "previous");
        app.handle_key(key(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(app.composer, "one\ntwo");
        assert_eq!(app.cursor, app.composer.len());
    }

    #[test]
    fn hello_sets_ready_and_disconnect_includes_captured_stderr_once() {
        let mut app = App::default();
        assert_eq!(app.status, "Starting Python backend...");
        app.apply_message(&serde_json::json!({
            "type":"hello","protocol_version":1,"provider":"gemini","model":"model","sandbox":"trusted"
        }));
        assert_eq!(app.status, "Ready");
        app.status = "Starting Python backend...".into();
        app.mark_disconnected(&["[Configuration Error] bad value".into()]);
        assert_eq!(app.status, "disconnected");
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("[Backend exited]")
        );
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("[Configuration Error]")
        );
        app.mark_disconnected(&["duplicate".into()]);
        assert_eq!(app.transcript.len(), 1);
    }

    #[test]
    fn broken_pipe_clears_working_state_and_disconnects_header() {
        let mut app = App::default();
        app.busy = true;
        app.started = Some(Instant::now());
        app.status = "Working".into();
        app.mark_backend_write_error(&std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "pipe closed",
        ));
        assert!(!app.busy);
        assert!(app.backend_closed);
        assert_eq!(app.status, "disconnected");
        app.mark_disconnected(&["traceback".into()]);
        assert!(app.transcript[0].text.contains("traceback"));
    }

    #[test]
    fn ctrl_t_without_thought_gives_helpful_notice() {
        let mut app = App::default();
        app.handle_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("THINKING_REQUEST=auto")
        );
    }

    #[test]
    fn state_queue_scroll_and_draft_history_are_updated() {
        let mut app = App::default();
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "ok":true,
            "output":"changed",
            "state":{"workspace":"/tmp/new","provider":"ollama","model":"qwen","sandbox":"trusted","history_count":4}
        }));
        assert_eq!(app.header.workspace, "/tmp/new");
        assert_eq!(app.header.history_count, 4);
        app.apply_message(&serde_json::json!({
            "type":"queue_updated","pending":[{"id":"1"},{"id":"2"}]
        }));
        assert_eq!(app.queue_count, 2);
        app.handle_mouse(MouseEventKind::ScrollUp, 1, 1);
        assert!(!app.auto_follow);
        app.handle_key(key(KeyCode::End, KeyModifiers::NONE));
        assert!(app.auto_follow);
        app.history = vec!["old prompt".into()];
        app.composer = "unsent draft".into();
        app.handle_key(key(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.composer, "old prompt");
        app.handle_key(key(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(app.composer, "unsent draft");
    }

    #[test]
    fn mouse_drag_highlights_until_deliberate_copy_and_preserves_draft() {
        let mut app = App::default();
        app.set_transcript_layout(
            Rect::new(0, 0, 40, 10),
            0,
            vec!["alpha beta".into(), String::new(), "gamma delta".into()],
        );
        app.handle_mouse(MouseEventKind::Down(MouseButton::Left), 6, 0);
        app.handle_mouse(MouseEventKind::Drag(MouseButton::Left), 4, 2);
        let copied = app.handle_mouse(MouseEventKind::Up(MouseButton::Left), 4, 2);
        assert!(copied.is_none());
        assert_eq!(app.selection_text(), "beta\n\ngamma");
        assert!(app.selection.is_some());
        app.composer = "unsent draft".into();
        app.cursor = app.composer.len();
        app.busy = true;
        assert_eq!(
            app.handle_key(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            vec![Action::Copy("beta\n\ngamma".into())]
        );
        assert_eq!(app.composer, "unsent draft");
        assert!(!app.quit);
        assert!(app.selection.is_none());

        // Plain right click clears the highlight cleanly.
        app.handle_mouse(MouseEventKind::Down(MouseButton::Right), 1, 1);
        let cleared = app.handle_mouse(MouseEventKind::Up(MouseButton::Right), 1, 1);
        assert!(cleared.is_none());
        assert!(app.selection.is_none());

        // Left drag upward normalizes endpoints, and offset coordinates stay stable.
        let mut scrolled_rows: Vec<String> = (0..5).map(|index| format!("old {index}")).collect();
        scrolled_rows.extend(["alpha beta".into(), String::new(), "gamma delta".into()]);
        app.set_transcript_layout(Rect::new(0, 0, 40, 10), 5, scrolled_rows);
        app.handle_mouse(MouseEventKind::Down(MouseButton::Left), 4, 2);
        app.handle_mouse(MouseEventKind::Drag(MouseButton::Left), 6, 0);
        let upward = app.handle_mouse(MouseEventKind::Up(MouseButton::Left), 6, 0);
        assert!(upward.is_none());
        assert_eq!(app.selection_text(), "beta\n\ngamma");
        assert_eq!(app.normalized_selection().unwrap().0.line, 5);

        // Esc clears the selection when no popup/modal is open.
        app.handle_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.selection.is_none());
    }

    #[test]
    fn plain_left_click_still_toggles_thought_hitbox() {
        let mut app = App::default();
        app.transcript
            .push(TranscriptItem::new(ItemKind::Thought, "thought"));
        app.transcript[0].thought_done = true;
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(0, 0, 12, 1),
            item_index: 0,
        });
        app.set_transcript_layout(Rect::new(0, 1, 40, 10), 0, vec!["row".into()]);
        app.handle_mouse(MouseEventKind::Down(MouseButton::Left), 2, 0);
        assert!(app.transcript[0].expanded);
        app.handle_mouse(MouseEventKind::Up(MouseButton::Left), 2, 0);
        assert!(app.transcript[0].expanded);
    }

    fn recent_app(count: usize) -> App {
        let mut app = App::default();
        let recent = (0..count)
            .map(|index| {
                serde_json::json!({
                    "id": format!("s{index}"),
                    "title": format!("Chat {index}"),
                    "updated_at": (1000 - index) as f64,
                    "message_count": 2
                })
            })
            .collect::<Vec<_>>();
        app.apply_message(&serde_json::json!({
            "type":"hello",
            "protocol_version":1,
            "workspace":"/ws",
            "provider":"openai",
            "model":"m",
            "session_id":"s0",
            "history_count":2,
            "recent_sessions":recent
        }));
        app
    }

    fn install_tabs(app: &mut App, width: u16) -> Rect {
        let area = Rect::new(0, 1, width, 1);
        let visual = crate::ui::tab_strip_visual(app, area);
        app.set_tab_hitboxes(visual.hitboxes);
        area
    }

    fn target_rect(app: &App, target: TabTarget) -> Rect {
        app.tab_hitboxes
            .iter()
            .find(|hitbox| hitbox.target == target)
            .unwrap()
            .rect
    }

    #[test]
    fn tab_pill_click_opens_inactive_chat_and_preserves_draft() {
        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        app.composer = "unsent draft".into();
        app.cursor = app.composer.len();
        app.selection = Some(Selection {
            anchor: TranscriptPoint { line: 0, col: 0 },
            focus: TranscriptPoint { line: 0, col: 2 },
        });
        app.drag_state = Some(DragState {
            button: MouseButton::Left,
            anchor: TranscriptPoint { line: 0, col: 0 },
            moved: true,
        });
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(0, 5, 12, 1),
            item_index: 0,
        });
        let pill = target_rect(&app, TabTarget::Pill(1));
        let (actions, copied) =
            app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), pill.x + 2, pill.y);
        assert!(copied.is_none());
        assert_eq!(
            actions,
            vec![Action::Command {
                id: 1,
                text: "/history open s1".into()
            }]
        );
        assert_eq!(app.composer, "unsent draft");
        assert!(app.selection.is_none());
        assert!(app.drag_state.is_none());
        assert!(app.thought_hitboxes.is_empty());

        let active = target_rect(&app, TabTarget::Pill(0));
        let (actions, _) = app.handle_mouse_actions(
            MouseEventKind::Down(MouseButton::Left),
            active.x + 2,
            active.y,
        );
        assert!(actions.is_empty());
    }

    #[test]
    fn tab_close_click_deletes_without_triggering_pill_open() {
        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        let close = target_rect(&app, TabTarget::Close(1));
        let (actions, copied) =
            app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), close.x, close.y);
        assert!(copied.is_none());
        assert_eq!(
            actions,
            vec![Action::Command {
                id: 1,
                text: "/history delete s1".into()
            }]
        );
    }

    #[test]
    fn tab_delete_responses_preserve_inactive_and_wipe_active_state() {
        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        app.composer = "draft stays".into();
        app.transcript
            .push(TranscriptItem::new(ItemKind::User, "keep me"));
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "command":"/history delete s1",
            "ok":true,
            "output":"Deleted s1.",
            "state":{
                "session_id":"s0",
                "history_count":2,
                "recent_sessions":[
                    {"id":"s0","title":"Chat 0","updated_at":1000.0,"message_count":2}
                ]
            }
        }));
        assert_eq!(app.header.session_id.as_deref(), Some("s0"));
        assert!(
            app.transcript
                .iter()
                .any(|item| item.text.contains("keep me"))
        );
        assert_eq!(app.composer, "draft stays");
        assert_eq!(app.recent_sessions.len(), 1);

        app.selection = Some(Selection {
            anchor: TranscriptPoint { line: 0, col: 0 },
            focus: TranscriptPoint { line: 0, col: 1 },
        });
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(0, 5, 12, 1),
            item_index: 0,
        });
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "command":"/history delete s0",
            "ok":true,
            "output":"Chat deleted; started fresh.",
            "state":{"session_id":null,"history_count":0,"recent_sessions":[]},
            "transcript":[]
        }));
        assert!(app.header.session_id.is_none());
        assert!(
            !app.transcript
                .iter()
                .any(|item| item.text.contains("keep me"))
        );
        assert!(app.selection.is_none());
        assert!(app.thought_hitboxes.is_empty());
        assert_eq!(app.status, "Chat deleted; started fresh");
        assert_eq!(app.header.history_count, 0);
        assert!(app.recent_sessions.is_empty());
        assert_eq!(app.composer, "draft stays");
    }

    #[test]
    fn tab_plus_archives_nonempty_chat_or_notices_empty_fresh_chat() {
        let mut app = recent_app(1);
        install_tabs(&mut app, 80);
        let plus = target_rect(&app, TabTarget::New);
        let (actions, _) =
            app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), plus.x, plus.y);
        assert_eq!(
            actions,
            vec![Action::Command {
                id: 1,
                text: "/new".into()
            }]
        );

        let mut fresh = recent_app(1);
        fresh.header.history_count = 0;
        install_tabs(&mut fresh, 80);
        let plus = target_rect(&fresh, TabTarget::New);
        let (actions, _) =
            fresh.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), plus.x, plus.y);
        assert!(actions.is_empty());
        assert!(
            fresh
                .transcript
                .last()
                .unwrap()
                .text
                .contains("Already on a new chat")
        );
    }

    #[test]
    fn tab_strip_refuses_while_busy_and_when_approval_open() {
        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        app.busy = true;
        app.composer = "draft".into();
        app.transcript
            .push(TranscriptItem::new(ItemKind::Assistant, "streamed"));
        for target in [TabTarget::New, TabTarget::Pill(1), TabTarget::Close(1)] {
            let rect = target_rect(&app, target);
            let (actions, _) =
                app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), rect.x, rect.y);
            assert!(actions.is_empty());
        }
        assert_eq!(app.composer, "draft");
        assert!(app.transcript.iter().any(|item| item.text == "streamed"));
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("Turn in progress — wait or run /cancel first.")
        );
        assert_eq!(app.recent_sessions.len(), 2);

        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        app.approval = Some(Approval {
            request_id: "a1".into(),
            category: "shell".into(),
            details: "echo safe".into(),
        });
        let pill = target_rect(&app, TabTarget::Pill(1));
        let (actions, _) =
            app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), pill.x + 1, pill.y);
        assert!(actions.is_empty());
        assert_eq!(app.header.session_id.as_deref(), Some("s0"));
        assert_eq!(app.status, "Ready");
        assert_eq!(app.recent_sessions.len(), 2);
    }

    #[test]
    fn tab_strip_clicks_drags_and_hover_never_start_selection() {
        let mut app = recent_app(2);
        install_tabs(&mut app, 80);
        app.set_transcript_layout(
            Rect::new(0, 2, 40, 10),
            0,
            vec!["alpha beta".into(), "gamma delta".into()],
        );
        let pill = target_rect(&app, TabTarget::Pill(1));
        app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Left), pill.x + 1, pill.y);
        app.handle_mouse_actions(MouseEventKind::Drag(MouseButton::Left), 4, 3);
        app.handle_mouse_actions(MouseEventKind::Up(MouseButton::Left), 4, 3);
        assert!(app.selection.is_none());

        let close = target_rect(&app, TabTarget::Close(1));
        app.handle_mouse_actions(MouseEventKind::Down(MouseButton::Right), close.x, close.y);
        app.handle_mouse_actions(MouseEventKind::Up(MouseButton::Right), close.x, close.y);
        assert!(app.selection.is_none());

        app.selection = Some(Selection {
            anchor: TranscriptPoint { line: 0, col: 1 },
            focus: TranscriptPoint { line: 0, col: 3 },
        });
        let (_, copied) = app.handle_mouse_actions(MouseEventKind::Moved, close.x, close.y);
        assert!(copied.is_none());
        assert_eq!(app.tab_hover, Some(TabTarget::Close(1)));
        assert!(app.selection.is_some());
        app.handle_mouse_actions(MouseEventKind::Moved, 1, 9);
        assert_eq!(app.tab_hover, None);
        assert!(app.selection.is_some());
    }

    #[test]
    fn history_open_replay_replaces_transcript_and_clears_stale_state() {
        let mut app = recent_app(2);
        app.composer = "draft stays".into();
        app.transcript
            .push(TranscriptItem::new(ItemKind::User, "old chat"));
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(0, 5, 12, 1),
            item_index: 0,
        });
        app.selection = Some(Selection {
            anchor: TranscriptPoint { line: 0, col: 0 },
            focus: TranscriptPoint { line: 0, col: 1 },
        });
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "command":"/history open s1",
            "ok":true,
            "output":"Opened Chat 1 (2 messages).",
            "state":{
                "session_id":"s1",
                "history_count":2,
                "recent_sessions":[
                    {"id":"s0","title":"Chat 0","updated_at":1000.0,"message_count":2},
                    {"id":"s1","title":"Chat 1","updated_at":999.0,"message_count":2}
                ]
            },
            "transcript":[
                {"role":"user","content":"hi there"},
                {"role":"assistant","content":"hello back"}
            ]
        }));
        assert_eq!(app.transcript.len(), 2);
        assert_eq!(app.transcript[0].kind, ItemKind::User);
        assert_eq!(app.transcript[0].text, "hi there");
        assert_eq!(app.transcript[1].kind, ItemKind::Assistant);
        assert_eq!(app.transcript[1].text, "hello back");
        assert_eq!(app.header.session_id.as_deref(), Some("s1"));
        assert_eq!(app.composer, "draft stays");
        assert!(app.selection.is_none());
        assert!(app.thought_hitboxes.is_empty());
        assert!(app.auto_follow);
        assert_eq!(app.scroll, usize::MAX);
        assert_eq!(app.status, "Opened Chat 1 (2 messages).");
    }

    #[test]
    fn state_event_refreshes_recent_sessions_and_absent_field_is_compatible() {
        let mut app = App::default();
        app.apply_message(&serde_json::json!({
            "type":"state",
            "state":{"recent_sessions":[
                {"id":"new","title":"New chat","updated_at":1.0,"message_count":2}
            ]}
        }));
        assert_eq!(app.recent_sessions.len(), 1);
        assert_eq!(app.recent_sessions[0].id, "new");
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "command":"/history list",
            "ok":true,
            "output":"old backend",
            "state":{"session_id":"new","history_count":2}
        }));
        assert_eq!(app.recent_sessions.len(), 1);
        assert_eq!(app.header.session_id.as_deref(), Some("new"));
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("pyharn-app-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_image(dir: &PathBuf, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0d";

    #[test]
    fn paste_detects_image_paths_uris_escaped_paths_and_text_fallback() {
        let dir = temp_dir("paste");
        let one = write_image(&dir, "one.png", PNG);
        let spaced = write_image(&dir, "two words.jpg", b"\xff\xd8\xff\xe0");
        let mut app = App::default();
        app.handle_paste(&format!("{}\n", one.display()));
        assert_eq!(app.pending_attachments.len(), 1);
        assert!(app.composer.is_empty());
        let uri = format!("file://{}", spaced.to_string_lossy().replace(' ', "%20"));
        app.handle_paste(&format!("\"{uri}\""));
        assert_eq!(app.pending_attachments.len(), 2);
        assert_eq!(app.pending_attachments[1].name, "two words.jpg");
        app.handle_paste(&spaced.to_string_lossy().replace(' ', "\\ "));
        assert_eq!(app.pending_attachments.len(), 3);
        app.handle_paste("ordinary pasted text");
        assert_eq!(app.composer, "ordinary pasted text");
        assert_eq!(app.pending_attachments.len(), 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn image_size_and_count_caps_show_inline_notices() {
        let dir = temp_dir("caps");
        let big = dir.join("big.png");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(10 * 1024 * 1024 + 1).unwrap();
        let mut app = App::default();
        app.handle_paste(&big.to_string_lossy());
        assert!(app.pending_attachments.is_empty());
        assert!(app.transcript.last().unwrap().text.contains("maximum is"));

        let mut paths = Vec::new();
        for index in 0..5 {
            paths.push(write_image(&dir, &format!("img{index}.png"), PNG));
        }
        let pasted = paths
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("\n");
        app.handle_paste(&pasted);
        assert_eq!(app.pending_attachments.len(), 4);
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("maximum 4 images")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn detach_backspace_ctrl_v_and_submit_attachments_flow() {
        let dir = temp_dir("flow");
        let one = write_image(&dir, "ui.png", PNG);
        let two = write_image(&dir, "other.png", PNG);
        let mut app = App::default();
        app.attach_image_file(one.clone(), None).unwrap();
        app.attach_image_file(two.clone(), None).unwrap();
        assert_eq!(app.pending_attachments.len(), 2);
        app.composer = "/detach 1".into();
        app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.pending_attachments.len(), 1);
        assert_eq!(app.pending_attachments[0].name, "other.png");
        app.composer = "/detach all".into();
        app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert!(app.pending_attachments.is_empty());

        // Backspace on an empty composer pops a chip; Alt+Backspace works too.
        app.attach_image_file(one.clone(), None).unwrap();
        app.composer.clear();
        app.cursor = 0;
        app.handle_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        assert!(app.pending_attachments.is_empty());
        app.attach_image_file(one.clone(), None).unwrap();
        app.composer = "draft".into();
        app.cursor = 5;
        app.handle_key(key(KeyCode::Backspace, KeyModifiers::ALT));
        assert!(app.pending_attachments.is_empty());
        assert_eq!(app.composer, "draft");

        // Ctrl+V image probe saves a private temp file and attaches a chip.
        assert_eq!(
            app.handle_key(key(KeyCode::Char('v'), KeyModifiers::CONTROL)),
            vec![Action::ReadClipboard]
        );
        app.apply_clipboard(Ok(clipboard::ClipboardData::Image(
            PNG.to_vec(),
            "clipboard.png".into(),
        )));
        assert_eq!(app.pending_attachments.len(), 1);
        assert_eq!(app.pending_attachments[0].name, "clipboard.png");
        assert_eq!(app.pending_attachments[0].mime_type, "image/png");
        app.pending_attachments.clear();
        clipboard::cleanup_session_temp_dir();

        // Ctrl+V text fallback runs through pasted-image detection.
        assert_eq!(
            app.handle_key(key(KeyCode::Char('v'), KeyModifiers::ALT)),
            vec![Action::ReadClipboard]
        );
        app.apply_clipboard(Ok(clipboard::ClipboardData::Text(
            one.to_string_lossy().into_owned(),
        )));
        assert_eq!(app.pending_attachments.len(), 1);

        app.composer = "describe".into();
        app.cursor = app.composer.len();
        let actions = app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(actions[0], Action::SubmitAttachments { .. }));
        assert!(app.pending_attachments.is_empty());
        assert!(
            app.transcript
                .last()
                .unwrap()
                .text
                .contains("[image: ui.png]")
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
