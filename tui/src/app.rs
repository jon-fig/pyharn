use crate::protocol::{Envelope, PROTOCOL_VERSION, bool_field, event_type, string_field};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind};
use ratatui::layout::Rect;
use serde_json::Value;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Submit(String),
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

pub struct App {
    pub header: HeaderState,
    pub usage: UsageState,
    pub transcript: Vec<TranscriptItem>,
    pub composer: String,
    pub cursor: usize,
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
    stream_iteration: Option<u64>,
    pub autocomplete_selected: usize,
    pub autocomplete_dismissed: bool,
    pub stdout_closed: bool,
    pub disconnect_reported: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            header: HeaderState::default(),
            usage: UsageState::default(),
            transcript: Vec::new(),
            composer: String::new(),
            cursor: 0,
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
            stream_iteration: None,
            autocomplete_selected: 0,
            autocomplete_dismissed: false,
            stdout_closed: false,
            disconnect_reported: false,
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
                let prompt = string_field(message, "prompt");
                if !self
                    .transcript
                    .last()
                    .is_some_and(|item| item.kind == ItemKind::User && item.text == prompt)
                {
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
                let command_verb = command.split_whitespace().next().unwrap_or("");
                if ok && matches!(command_verb, "/delete" | "/new") {
                    self.clear_transcript();
                    self.usage = UsageState::default();
                    self.status = if command_verb == "/delete" {
                        "Chat deleted; started fresh".into()
                    } else {
                        "Saved previous chat; started fresh.".into()
                    };
                }
                if !output.is_empty() {
                    self.transcript.push(TranscriptItem::new(
                        if ok { ItemKind::Command } else { ItemKind::Error },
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
        self.scroll = 0;
        self.auto_follow = true;
        self.stream_iteration = None;
        self.usage = UsageState::default();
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
        if self.approval.is_some() {
            return self.handle_approval_key(key);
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
                        .map_or(0, |index| index + 1);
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
        if text.starts_with('/') {
            let id = self.next_command_id;
            self.next_command_id += 1;
            vec![Action::Command { id, text }]
        } else {
            self.transcript
                .push(TranscriptItem::new(ItemKind::User, text.clone()));
            vec![Action::Submit(text)]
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

    pub fn handle_mouse(&mut self, kind: MouseEventKind, column: u16, row: u16) {
        match kind {
            MouseEventKind::ScrollUp => {
                self.auto_follow = false;
                self.scroll = self.scroll.saturating_sub(3);
            }
            MouseEventKind::ScrollDown => {
                self.scroll = self.scroll.saturating_add(3);
            }
            MouseEventKind::Down(MouseButton::Left) => {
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
            _ => {}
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
        app.transcript.push(TranscriptItem::new(ItemKind::Thought, "thought"));
        app.thought_hitboxes.push(ThoughtHitbox {
            rect: Rect::new(1, 1, 10, 1),
            item_index: 0,
        });
        assert!(app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)).is_empty());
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
        app.transcript.push(TranscriptItem::new(ItemKind::Thought, "old thought"));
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
        assert!(app.handle_key(key(KeyCode::Enter, KeyModifiers::NONE)).is_empty());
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
}
