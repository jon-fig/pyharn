//! Clipboard helpers with no extra dependencies.
//!
//! Text copy uses a best-effort OS clipboard tool plus an OSC 52 terminal
//! sequence. Tests use an injected writer/trait so they never touch the real
//! system clipboard. Image probing reads PNG bytes from the OS clipboard and can
//! save them into a private session temp directory.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_millis(1500);
const MAX_BYTES: usize = 10 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum ClipboardData {
    Image(Vec<u8>, String),
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadError {
    Missing,
    Timeout,
    Failed,
    TooLarge,
}

impl ReadError {
    pub fn notice(&self) -> &'static str {
        match self {
            Self::Missing => {
                "Image paste requires wl-clipboard (sudo pacman -S wl-clipboard) or xclip."
            }
            Self::Timeout => "Clipboard read timed out",
            Self::Failed => "Clipboard read failed",
            Self::TooLarge => "Clipboard exceeds the 10 MiB limit",
        }
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyOutcome {
    pub chars: usize,
    pub lines: usize,
    pub external: bool,
    pub osc52: bool,
}

impl CopyOutcome {
    pub fn notice(&self) -> String {
        if !self.external {
            return "Copied via OSC 52".to_owned();
        }
        format!("Copied {} chars", self.chars)
    }
}

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let a = chunk[0];
        let b = chunk.get(1).copied().unwrap_or(0);
        let c = chunk.get(2).copied().unwrap_or(0);
        let value = ((a as u32) << 16) | ((b as u32) << 8) | c as u32;
        out.push(TABLE[((value >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((value >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((value >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(value & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn osc52_sequence(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()))
}

/// Copies text through an injectable OSC 52 writer and external-copy callback.
pub fn copy_text_with<W: Write>(
    text: &str,
    out: &mut W,
    external_copy: &mut dyn FnMut(&[u8]) -> bool,
) -> CopyOutcome {
    let bytes = text.as_bytes();
    let external = external_copy(bytes);
    let payload = osc52_sequence(text);
    let osc52 = out
        .write_all(payload.as_bytes())
        .and_then(|_| out.flush())
        .is_ok();
    CopyOutcome {
        chars: text.chars().count(),
        lines: text.lines().count().max(1),
        external,
        osc52,
    }
}

fn run_pipe(program: &str, args: &[&str], bytes: &[u8]) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let mut stdin = child.stdin.take().unwrap();
    let bytes = bytes.to_vec();
    let (send, recv) = mpsc::channel();
    thread::spawn(move || {
        let _ = send.send(stdin.write_all(&bytes).is_ok());
    });
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return status.success() && recv.recv_timeout(TIMEOUT).unwrap_or(false);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return false;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

pub fn copy_with_os_tools(bytes: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    if run_pipe("pbcopy", &[], bytes) {
        return true;
    }
    if env::var_os("WAYLAND_DISPLAY").is_some_and(|value| !value.is_empty())
        && run_pipe("wl-copy", &[], bytes)
    {
        return true;
    }
    if run_pipe("xclip", &["-selection", "clipboard"], bytes) {
        return true;
    }
    if run_pipe("xsel", &["--clipboard", "--input"], bytes) {
        return true;
    }
    #[cfg(target_os = "macos")]
    {
        return false;
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

fn capture_stdout(program: &str, args: &[&str]) -> Result<Vec<u8>, ReadError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                ReadError::Missing
            } else {
                ReadError::Failed
            }
        })?;
    let stdout = child.stdout.take().unwrap();
    let (send, recv) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .take((MAX_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|_| ReadError::Failed)
            .and_then(|_| {
                if bytes.len() > MAX_BYTES {
                    Err(ReadError::TooLarge)
                } else {
                    Ok(bytes)
                }
            });
        let _ = send.send(result);
    });
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(ReadError::Failed);
                }
                return recv
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .map_err(|_| ReadError::Timeout)?;
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ReadError::Failed);
            }
            _ => {}
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ReadError::Timeout);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

pub fn read_clipboard() -> Result<ClipboardData, ReadError> {
    read_clipboard_with(
        env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty()),
        env::var_os("DISPLAY").is_some_and(|v| !v.is_empty()),
        &mut capture_stdout,
    )
}

pub fn read_clipboard_with(
    wayland: bool,
    x11: bool,
    run: &mut dyn FnMut(&str, &[&str]) -> Result<Vec<u8>, ReadError>,
) -> Result<ClipboardData, ReadError> {
    let mut last = ReadError::Missing;
    for (enabled, program, list_args) in [
        (wayland, "wl-paste", vec!["--list-types"]),
        (
            x11,
            "xclip",
            vec!["-selection", "clipboard", "-t", "TARGETS", "-o"],
        ),
    ] {
        if !enabled {
            continue;
        }
        let types = match run(program, &list_args) {
            Ok(types) => String::from_utf8_lossy(&types).into_owned(),
            Err(ReadError::Missing) => continue,
            Err(error) => {
                last = error;
                continue;
            }
        };
        let mime = [
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
            "text/plain;charset=utf-8",
            "text/plain",
            "UTF8_STRING",
            "STRING",
        ]
        .into_iter()
        .find(|mime| types.lines().any(|line| line.trim() == *mime))
        .ok_or(ReadError::Failed)?;
        let args = if program == "wl-paste" {
            vec!["--no-newline", "--type", mime]
        } else {
            vec!["-selection", "clipboard", "-t", mime, "-o"]
        };
        let bytes = run(program, &args)?;
        if bytes.len() > MAX_BYTES {
            return Err(ReadError::TooLarge);
        }
        return if mime.starts_with("image/") {
            if sniff_image_mime(&bytes) != Some(mime) {
                return Err(ReadError::Failed);
            }
            let extension = match mime {
                "image/jpeg" => "jpg",
                "image/webp" => "webp",
                "image/gif" => "gif",
                _ => "png",
            };
            Ok(ClipboardData::Image(
                bytes,
                format!("clipboard.{extension}"),
            ))
        } else {
            String::from_utf8(bytes)
                .map(ClipboardData::Text)
                .map_err(|_| ReadError::Failed)
        };
    }
    Err(last)
}

pub fn session_temp_dir() -> PathBuf {
    env::temp_dir().join(format!("pyharn-images-{}", std::process::id()))
}

fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn sanitize_stem(name_hint: &str) -> String {
    let stem = Path::new(name_hint)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("clipboard");
    let cleaned: String = stem
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        .collect();
    if cleaned.is_empty() {
        "clipboard".to_owned()
    } else {
        cleaned.chars().take(48).collect()
    }
}

pub fn save_image_bytes(bytes: &[u8], name_hint: &str) -> io::Result<PathBuf> {
    if bytes.len() > MAX_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "image exceeds 10 MiB",
        ));
    }
    let Some(mime) = sniff_image_mime(bytes) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "clipboard data is not a supported PNG, JPEG, WebP or GIF image",
        ));
    };
    let extension = match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        _ => "gif",
    };
    let dir = session_temp_dir();
    ensure_private_dir(&dir)?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stem = sanitize_stem(name_hint);
    let path = dir.join(format!(
        "{}-{}-{}.{}",
        std::process::id(),
        counter,
        stem,
        extension
    ));
    fs::write(&path, bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(path)
}

pub fn cleanup_session_temp_dir() {
    let _ = fs::remove_dir_all(session_temp_dir());
}

pub fn is_image_extension(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "gif")
    )
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[index + 1..index + 3]) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    out.push(byte);
                    index += 3;
                    continue;
                }
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn normalize_path_token(token: &str) -> Option<PathBuf> {
    let token = token.trim();
    if token.is_empty() {
        return None;
    }
    if let Some(rest) = token.strip_prefix("file://") {
        let path_part = rest.strip_prefix("localhost").unwrap_or(rest);
        let decoded = percent_decode(path_part);
        let normalized =
            if cfg!(windows) && decoded.starts_with('/') && decoded.chars().nth(2) == Some(':') {
                decoded[1..].to_owned()
            } else {
                decoded
            };
        return Some(PathBuf::from(normalized));
    }
    if let Some(rest) = token.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return Some(PathBuf::from(home).join(rest));
        }
    }
    Some(PathBuf::from(token))
}

fn split_shell_like(input: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(active) = quote {
            if ch == active {
                quote = None;
            } else if ch == '\\' && active == '"' {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else {
                current.push(ch);
            }
            continue;
        }
        if ch.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            continue;
        }
        if ch == '\\' {
            if let Some(next) = chars.next() {
                current.push(next);
            } else {
                current.push('\\');
            }
            continue;
        }
        current.push(ch);
    }
    if quote.is_some() {
        return None;
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    Some(tokens)
}

/// Parses pasted text when every token is an existing local image file path.
pub fn parse_image_paths(input: &str) -> Option<Vec<PathBuf>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let tokens = split_shell_like(trimmed)?;
    if tokens.is_empty() {
        return None;
    }
    let mut paths = Vec::new();
    for token in tokens {
        let path = normalize_path_token(&token)?;
        if !path.is_file() || !is_image_extension(&path) {
            return None;
        }
        paths.push(path);
    }
    Some(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mime_probe_fetches_only_offered_image_and_preserves_text() {
        for (wayland, mime, bytes) in [
            (true, "image/png", b"\x89PNG\r\n\x1a\nrest".to_vec()),
            (false, "image/jpeg", b"\xff\xd8\xffrest".to_vec()),
            (true, "text/plain", b"rather than\r\nsomething".to_vec()),
        ] {
            let mut calls = 0;
            let result = read_clipboard_with(wayland, !wayland, &mut |program, args| {
                calls += 1;
                assert_eq!(program, if wayland { "wl-paste" } else { "xclip" });
                if calls == 1 {
                    assert!(args.contains(&"--list-types") || args.contains(&"TARGETS"));
                    Ok(mime.as_bytes().to_vec())
                } else {
                    assert!(args.contains(&mime));
                    Ok(bytes.clone())
                }
            })
            .unwrap();
            assert_eq!(calls, 2);
            match result {
                ClipboardData::Text(text) => assert_eq!(text, "rather than\r\nsomething"),
                ClipboardData::Image(data, _) => assert_eq!(data, bytes),
            }
        }
    }

    #[test]
    fn mime_probe_reports_missing_timeout_error_and_invalid_image() {
        for error in [ReadError::Missing, ReadError::Timeout, ReadError::Failed] {
            assert_eq!(
                read_clipboard_with(true, false, &mut |_, _| Err(error.clone())),
                Err(error)
            );
        }
        assert!(
            ReadError::Missing
                .notice()
                .contains("sudo pacman -S wl-clipboard")
        );
        assert_eq!(ReadError::Timeout.notice(), "Clipboard read timed out");
        let mut calls = 0;
        assert_eq!(
            read_clipboard_with(true, false, &mut |_, _| {
                calls += 1;
                Ok(if calls == 1 {
                    b"image/png".to_vec()
                } else {
                    b"not an image".to_vec()
                })
            }),
            Err(ReadError::Failed)
        );
    }

    #[cfg(unix)]
    #[test]
    fn hung_clipboard_child_is_killed_within_deadline() {
        let start = Instant::now();
        assert_eq!(
            capture_stdout("sh", &["-c", "exec sleep 30"]),
            Err(ReadError::Timeout)
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn base64_and_osc52_encoder_are_valid() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
        assert_eq!(osc52_sequence("hi"), "\x1b]52;c;aGk=\x07");
    }

    #[test]
    fn copy_text_uses_injected_writer_and_reports_notice() {
        let mut buffer = Vec::new();
        let mut external = |_bytes: &[u8]| false;
        let outcome = copy_text_with("line one\nline two", &mut buffer, &mut external);
        assert_eq!(
            String::from_utf8(buffer).unwrap(),
            osc52_sequence("line one\nline two")
        );
        assert!(!outcome.external);
        assert!(outcome.osc52);
        assert_eq!(outcome.notice(), "Copied via OSC 52");

        let mut buffer = Vec::new();
        let mut external = |bytes: &[u8]| {
            assert_eq!(bytes, b"hello");
            true
        };
        let outcome = copy_text_with("hello", &mut buffer, &mut external);
        assert_eq!(outcome.notice(), "Copied 5 chars");
        assert_eq!(outcome.lines, 1);
    }

    #[test]
    fn paste_parser_handles_quotes_escapes_uris_and_multiple_images() {
        let dir = env::temp_dir().join(format!("pyharn-clip-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let plain = dir.join("a.png");
        let spaced = dir.join("two words.jpg");
        fs::write(&plain, b"\x89PNG\r\n\x1a\n").unwrap();
        fs::write(&spaced, b"\xff\xd8\xff").unwrap();
        assert_eq!(
            parse_image_paths(&plain.to_string_lossy()),
            Some(vec![plain.clone()])
        );
        assert_eq!(
            parse_image_paths(&format!("\"{}\"", spaced.display())),
            Some(vec![spaced.clone()])
        );
        assert_eq!(
            parse_image_paths(&format!(
                "{}",
                spaced.display().to_string().replace(' ', "\\ ")
            )),
            Some(vec![spaced.clone()])
        );
        let uri = format!(
            "file://{}",
            percent_decode(&dir.join("a.png").to_string_lossy()).replace(' ', "%20")
        );
        assert_eq!(parse_image_paths(&uri), Some(vec![plain.clone()]));
        assert_eq!(
            parse_image_paths(&format!("{}\n\"{}\"\n", plain.display(), spaced.display())),
            Some(vec![plain.clone(), spaced.clone()])
        );
        assert_eq!(parse_image_paths("just some normal text"), None);
        let text_file = dir.join("fake.png");
        fs::write(&text_file, b"not an image").unwrap();
        // Path detection relies on extension and existence; magic validation
        // happens again in the Python backend before sending.
        assert_eq!(
            parse_image_paths(&text_file.to_string_lossy()),
            Some(vec![text_file])
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn image_save_uses_private_session_dir_and_cleanup() {
        let path = save_image_bytes(b"\x89PNG\r\n\x1a\nrest", "clipboard.png").unwrap();
        assert!(path.starts_with(session_temp_dir()));
        assert!(path.exists());
        assert_eq!(
            sniff_image_mime(&fs::read(&path).unwrap()),
            Some("image/png")
        );
        assert!(save_image_bytes(b"plain text", "bad.png").is_err());
        cleanup_session_temp_dir();
        assert!(!path.exists());
    }
}
