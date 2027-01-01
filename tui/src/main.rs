mod app;
mod backend;
mod clipboard;
mod markdown;
mod protocol;
mod ui;

use app::{Action, App};
use backend::Backend;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyEventKind,
    },
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use std::io::{self, Stdout};
use std::panic;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

pub struct TerminalSession {
    pub terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalSession {
    pub fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(error) = execute!(
            stdout,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        ) {
            let _ = disable_raw_mode();
            return Err(error);
        }
        match Terminal::new(CrosstermBackend::new(stdout)) {
            Ok(terminal) => Ok(Self { terminal }),
            Err(error) => {
                cleanup_terminal();
                Err(error)
            }
        }
    }
}

impl Drop for TerminalSession {
    fn drop(&mut self) {
        let _ = self.terminal.show_cursor();
        cleanup_terminal();
    }
}

fn cleanup_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(
        io::stdout(),
        DisableBracketedPaste,
        DisableMouseCapture,
        LeaveAlternateScreen
    );
    clipboard::cleanup_session_temp_dir();
}

fn install_panic_hook() {
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        cleanup_terminal();
        previous(info);
    }));
}

enum ClipboardEvent {
    Read(Result<clipboard::ClipboardData, clipboard::ReadError>),
    Copied(String, bool),
}

fn apply_action(
    action: Action,
    backend: &mut Backend,
    app: &mut App,
    clipboard_tx: &mpsc::Sender<ClipboardEvent>,
) -> bool {
    let result = match action {
        Action::ReadClipboard => {
            let send = clipboard_tx.clone();
            thread::spawn(move || {
                let _ = send.send(ClipboardEvent::Read(clipboard::read_clipboard()));
            });
            return false;
        }
        Action::Copy(text) => {
            let send = clipboard_tx.clone();
            thread::spawn(move || {
                let copied = clipboard::copy_with_os_tools(text.as_bytes());
                let _ = send.send(ClipboardEvent::Copied(text, copied));
            });
            return false;
        }
        Action::Submit(text) => backend.submit(&text),
        Action::SubmitAttachments { text, attachments } => {
            backend.submit_with_attachments(&text, &attachments)
        }
        Action::Command { id, text } => backend.command(id, &text),
        Action::Approval {
            request_id,
            decision,
        } => backend.approval_response(&request_id, &decision),
        Action::Cancel => backend.cancel(),
        Action::ShowStderr => {
            let lines = backend
                .stderr_lines()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            app.show_stderr(&lines);
            return false;
        }
        Action::Quit => {
            backend.shutdown();
            return true;
        }
    };
    if let Err(error) = result {
        app.mark_backend_write_error(&error);
    }
    false
}

fn is_benign_backend_stderr(line: &str) -> bool {
    line.starts_with("[Client] Connected to ")
}

fn run() -> io::Result<()> {
    install_panic_hook();
    let args = backend::forwarded_args(std::env::args().skip(1));
    let mut backend = Backend::spawn(args)?;
    let mut app = App::default();
    let (clipboard_tx, clipboard_rx) = mpsc::channel();
    let mut terminal = TerminalSession::enter()?;

    while !app.quit {
        while let Ok(event) = clipboard_rx.try_recv() {
            match event {
                ClipboardEvent::Read(result) => app.apply_clipboard(result),
                ClipboardEvent::Copied(text, copied) => {
                    let outcome =
                        clipboard::copy_text_with(&text, &mut io::stdout(), &mut |_| copied);
                    app.status = outcome.notice();
                }
            }
        }
        while let Some(message) = backend.try_recv() {
            match message {
                protocol::BackendMessage::Json(value) => app.apply_message(&value),
                protocol::BackendMessage::Stderr(line) => {
                    if is_benign_backend_stderr(&line) {
                        app.notice(&line);
                    } else {
                        app.mark_stderr();
                    }
                }
                protocol::BackendMessage::StderrClosed => {}
                protocol::BackendMessage::Closed => {
                    app.stdout_closed = true;
                    app.status = "disconnected".into();
                }
            }
        }
        if let Some(exit) = backend.poll_exit() {
            app.backend_closed = true;
            app.status = format!("disconnected ({exit})");
        }
        if backend.output_closed() && backend.stderr_closed() && !app.disconnect_reported {
            let stderr = backend
                .stderr_lines()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            app.mark_disconnected(&stderr);
        }

        terminal.terminal.draw(|frame| ui::draw(frame, &mut app))?;
        let tick = if app.busy {
            Duration::from_millis(24)
        } else {
            Duration::from_millis(100)
        };
        if event::poll(tick)? {
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    let actions = app.handle_key(key);
                    for action in actions {
                        if apply_action(action, &mut backend, &mut app, &clipboard_tx) {
                            app.quit = true;
                            break;
                        }
                    }
                }
                Event::Mouse(mouse) => {
                    let (actions, _) =
                        app.handle_mouse_actions(mouse.kind, mouse.column, mouse.row);
                    for action in actions {
                        if apply_action(action, &mut backend, &mut app, &clipboard_tx) {
                            app.quit = true;
                            break;
                        }
                    }
                }
                Event::Paste(text) => {
                    app.handle_paste(&text);
                }
                _ => {}
            }
        }
    }
    backend.shutdown();
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("pyharn-tui: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, repo_root};
    use std::path::Path;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn provider_connection_info_is_muted_not_counted_as_stderr_warning() {
        let line = "[Client] Connected to Google Gemini (endpoint) (Model: gemini-flash)";
        assert!(is_benign_backend_stderr(line));
        let mut app = App::default();
        app.notice(line);
        assert_eq!(app.stderr_count, 0);
        assert!(app.transcript.last().unwrap().text.starts_with("[Client]"));
    }

    #[test]
    fn local_python_jsonl_smoke_hello_help_bye() {
        let root = repo_root();
        let python = if cfg!(windows) {
            root.join(".venv/Scripts/python.exe")
        } else {
            root.join(".venv/bin/python")
        };
        if !python.is_file() {
            eprintln!("skipping local JSONL smoke test: {}", python.display());
            return;
        }
        let mut backend = Backend::spawn(vec![
            "--provider".into(),
            "ollama".into(),
            "--no-session".into(),
            "--workspace".into(),
            root.to_string_lossy().into_owned(),
        ])
        .expect("spawn Python JSONL backend");
        let hello_deadline = Instant::now() + Duration::from_secs(8);
        let mut saw_hello = false;
        while Instant::now() < hello_deadline {
            if let Some(protocol::BackendMessage::Json(value)) = backend.try_recv() {
                if protocol::event_type(&value) == "hello" {
                    assert_eq!(value["protocol_version"], protocol::PROTOCOL_VERSION);
                    saw_hello = true;
                    break;
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(saw_hello, "Python backend did not emit hello");
        backend.command(1, "/help").expect("send /help command");
        let command_deadline = Instant::now() + Duration::from_secs(8);
        let mut saw_command = false;
        while Instant::now() < command_deadline {
            if let Some(protocol::BackendMessage::Json(value)) = backend.try_recv() {
                if protocol::event_type(&value) == "command_result" {
                    assert_eq!(value["id"], "1");
                    assert!(
                        value["output"]
                            .as_str()
                            .unwrap_or_default()
                            .contains("/queue")
                    );
                    saw_command = true;
                    break;
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(saw_command, "Python backend did not answer /help");
        backend
            .send(serde_json::json!({"type":"shutdown"}))
            .expect("send shutdown");
        let bye_deadline = Instant::now() + Duration::from_secs(4);
        let mut saw_bye = false;
        while Instant::now() < bye_deadline {
            if let Some(protocol::BackendMessage::Json(value)) = backend.try_recv() {
                if protocol::event_type(&value) == "bye" {
                    saw_bye = true;
                }
            }
            if saw_bye && !backend.is_running() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(saw_bye, "Python backend did not emit bye");
        assert!(!backend.is_running(), "Python backend did not exit cleanly");
    }

    #[test]
    fn python_resolution_prefers_manifest_repository_venv() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let candidates = backend::python_candidates(root);
        #[cfg(not(windows))]
        assert_eq!(candidates[0], root.join(".venv/bin/python"));
    }
}
