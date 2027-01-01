use crate::app::Attachment;
use crate::protocol::{self, BackendMessage};
use serde_json::json;
use std::collections::VecDeque;
use std::env;
use std::io::{self, BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

const STDERR_CAPACITY: usize = 200;
const SHUTDOWN_WAIT: Duration = Duration::from_millis(900);

pub struct Backend {
    child: Child,
    input: BufWriter<ChildStdin>,
    receiver: Receiver<BackendMessage>,
    stderr_lines: VecDeque<String>,
    closed: bool,
    stdout_closed: bool,
    stderr_closed: bool,
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

pub fn python_candidates(root: &Path) -> Vec<PathBuf> {
    python_candidates_with_override(root, env::var_os("PYHARN_PYTHON"))
}

pub fn python_candidates_with_override(
    root: &Path,
    override_path: Option<std::ffi::OsString>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(value) = override_path.filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(value));
    }
    #[cfg(windows)]
    candidates.push(root.join(".venv").join("Scripts").join("python.exe"));
    #[cfg(not(windows))]
    candidates.push(root.join(".venv").join("bin").join("python"));
    candidates.push(PathBuf::from("python3"));
    candidates
}

pub fn resolve_python(root: &Path) -> PathBuf {
    for candidate in python_candidates(root) {
        if candidate.components().count() == 1 {
            return candidate;
        }
        if candidate.is_file() {
            // Preserve the venv path: on POSIX `.venv/bin/python` is commonly
            // a symlink, and canonicalizing it makes Python reject its venv.
            return candidate;
        }
    }
    PathBuf::from("python3")
}

pub fn forwarded_args(args: impl IntoIterator<Item = String>) -> Vec<String> {
    args.into_iter().collect()
}

pub fn submit_message(text: &str, attachments: &[Attachment]) -> serde_json::Value {
    let mut message = json!({"type":"submit", "text":text});
    if !attachments.is_empty() {
        message["attachments"] = serde_json::Value::Array(
            attachments
                .iter()
                .map(|attachment| {
                    json!({
                        "path": attachment.path.to_string_lossy(),
                        "mime_type": attachment.mime_type,
                        "name": attachment.name
                    })
                })
                .collect(),
        );
    }
    message
}

impl Backend {
    pub fn spawn(cli_args: Vec<String>) -> io::Result<Self> {
        let root = repo_root();
        let python = resolve_python(&root);
        let mut command = Command::new(python);
        command
            .current_dir(&root)
            .args(["-m", "src.main", "--protocol", "jsonl"])
            .args(forwarded_args(cli_args))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn()?;
        let input = child.stdin.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "backend stdin was not piped")
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "backend stdout was not piped")
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "backend stderr was not piped")
        })?;

        let (sender, receiver) = mpsc::channel();
        spawn_stdout_reader(stdout, sender.clone());
        spawn_stderr_reader(stderr, sender);

        Ok(Self {
            child,
            input: BufWriter::new(input),
            receiver,
            stderr_lines: VecDeque::new(),
            closed: false,
            stdout_closed: false,
            stderr_closed: false,
        })
    }

    pub fn send(&mut self, value: serde_json::Value) -> io::Result<()> {
        protocol::write_message(&mut self.input, &value)
    }

    pub fn submit(&mut self, text: &str) -> io::Result<()> {
        self.submit_with_attachments(text, &[])
    }

    pub fn submit_with_attachments(
        &mut self,
        text: &str,
        attachments: &[Attachment],
    ) -> io::Result<()> {
        self.send(submit_message(text, attachments))
    }

    pub fn command(&mut self, id: u64, text: &str) -> io::Result<()> {
        self.send(json!({"type":"command", "id":id.to_string(), "text":text}))
    }

    pub fn approval_response(&mut self, request_id: &str, decision: &str) -> io::Result<()> {
        self.send(json!({
            "type":"approval_response",
            "request_id":request_id,
            "decision":decision
        }))
    }

    pub fn cancel(&mut self) -> io::Result<()> {
        self.send(json!({"type":"cancel"}))
    }

    pub fn try_recv(&mut self) -> Option<BackendMessage> {
        match self.receiver.try_recv() {
            Ok(BackendMessage::Stderr(line)) => {
                if self.stderr_lines.len() == STDERR_CAPACITY {
                    self.stderr_lines.pop_front();
                }
                self.stderr_lines.push_back(line);
                // Return it too so the UI can update the stderr hint.
                Some(BackendMessage::Stderr(
                    self.stderr_lines.back().cloned().unwrap_or_default(),
                ))
            }
            Ok(BackendMessage::StderrClosed) => {
                self.stderr_closed = true;
                Some(BackendMessage::StderrClosed)
            }
            Ok(BackendMessage::Closed) => {
                self.stdout_closed = true;
                Some(BackendMessage::Closed)
            }
            Ok(message) => Some(message),
            Err(_) => None,
        }
    }

    pub fn stderr_lines(&self) -> impl Iterator<Item = &str> {
        self.stderr_lines.iter().map(String::as_str)
    }

    pub fn poll_exit(&mut self) -> Option<String> {
        if self.closed {
            return None;
        }
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.closed = true;
                Some(status.to_string())
            }
            Ok(None) => None,
            Err(error) => {
                self.closed = true;
                Some(format!("could not inspect backend process: {error}"))
            }
        }
    }

    pub fn output_closed(&self) -> bool {
        self.stdout_closed
    }

    pub fn stderr_closed(&self) -> bool {
        self.stderr_closed
    }

    #[cfg(test)]
    pub fn is_running(&mut self) -> bool {
        match self.child.try_wait() {
            Ok(Some(_)) => {
                self.closed = true;
                false
            }
            Ok(None) => true,
            Err(_) => false,
        }
    }

    pub fn shutdown(&mut self) {
        if self.closed {
            return;
        }
        let _ = self.send(json!({"type":"shutdown"}));
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    self.closed = true;
                    return;
                }
                Ok(None) => thread::sleep(Duration::from_millis(20)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.closed = true;
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn spawn_stdout_reader(stdout: impl io::Read + Send + 'static, sender: Sender<BackendMessage>) {
    thread::spawn(move || {
        protocol::read_json_lines(stdout, |message| {
            let _ = sender.send(message);
        })
    });
}

fn spawn_stderr_reader(stderr: impl io::Read + Send + 'static, sender: Sender<BackendMessage>) {
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            match line {
                Ok(line) => {
                    if sender.send(BackendMessage::Stderr(line)).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.send(BackendMessage::Stderr(format!(
                        "stderr reader error: {error}"
                    )));
                    break;
                }
            }
        }
        let _ = sender.send(BackendMessage::StderrClosed);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_override_wins_and_repo_venv_is_next() {
        let root = Path::new("/repo");
        let candidates = python_candidates_with_override(
            root,
            Some(std::ffi::OsString::from("/custom/pyharn-python")),
        );
        assert_eq!(candidates[0], PathBuf::from("/custom/pyharn-python"));
        #[cfg(not(windows))]
        assert_eq!(candidates[1], root.join(".venv/bin/python"));
    }

    #[test]
    fn arguments_are_forwarded_without_rewriting() {
        let args = vec!["--workspace".into(), ".".into(), "--no-session".into()];
        assert_eq!(forwarded_args(args.clone()), args);
    }

    #[test]
    fn submit_json_omits_empty_attachments_and_includes_full_entries() {
        let plain = submit_message("hello", &[]);
        assert_eq!(plain, json!({"type":"submit", "text":"hello"}));
        assert!(plain.get("attachments").is_none());
        let attachment = Attachment {
            path: PathBuf::from("/tmp/ui.png"),
            mime_type: "image/png".into(),
            name: "ui.png".into(),
            size: 123,
        };
        let with = submit_message("look", &[attachment]);
        assert_eq!(with["type"], "submit");
        assert_eq!(with["attachments"][0]["path"], "/tmp/ui.png");
        assert_eq!(with["attachments"][0]["mime_type"], "image/png");
        assert_eq!(with["attachments"][0]["name"], "ui.png");
    }
}
