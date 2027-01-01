//! Tiny zero-dependency, UTF-8-safe Markdown and diff renderer.
//!
//! The renderer works only on `char` indices and returns per-character styles
//! alongside plain visible text. The UI wraps those styled lines and uses the
//! same plain text for mouse selection and copying, so no ANSI bytes or marker
//! noise can leak into the clipboard.

use ratatui::style::{Color, Modifier, Style};

pub const CODE_BG: Color = Color::Rgb(20, 24, 34); // #141822
pub const CYAN: Color = Color::Rgb(76, 201, 240);
pub const GOLD: Color = Color::Rgb(245, 190, 90);
pub const EMERALD: Color = Color::Rgb(65, 210, 145);
pub const MUTED: Color = Color::Rgb(145, 152, 168);
pub const RED: Color = Color::Rgb(220, 110, 110);
const CODE_FG: Color = Color::Rgb(205, 212, 224);

#[derive(Clone, Debug, PartialEq)]
pub struct StyledLine {
    pub text: String,
    /// One style per `char` in `text` (never per UTF-8 byte).
    pub styles: Vec<Style>,
    /// Spaces prefixed to wrapped continuation lines (list hanging indent).
    pub hanging_indent: usize,
    /// True for fenced code/diff lines where spacing must stay intact.
    pub preserve_spacing: bool,
    pub code_block: bool,
    pub diff_line: bool,
}

impl StyledLine {
    pub fn new() -> Self {
        Self {
            text: String::new(),
            styles: Vec::new(),
            hanging_indent: 0,
            preserve_spacing: false,
            code_block: false,
            diff_line: false,
        }
    }

    pub fn push_char(&mut self, ch: char, style: Style) {
        self.text.push(ch);
        self.styles.push(style);
    }

    pub fn push_str(&mut self, text: &str, style: Style) {
        for ch in text.chars() {
            self.push_char(ch, style);
        }
    }

    #[allow(dead_code)]
    pub fn style_at(&self, char_index: usize) -> Style {
        self.styles.get(char_index).copied().unwrap_or_default()
    }
}

impl Default for StyledLine {
    fn default() -> Self {
        Self::new()
    }
}

struct Fence {
    diff: bool,
}

pub fn render_markdown(text: &str) -> Vec<StyledLine> {
    let mut lines = Vec::new();
    let mut fence: Option<Fence> = None;
    for raw in text.split('\n') {
        let trimmed_start = raw.trim_start_matches(' ');
        if let Some(rest) = trimmed_start.strip_prefix("```") {
            if fence.is_some() {
                fence = None;
                continue;
            }
            let lang = rest.trim().to_ascii_lowercase();
            if !lang.is_empty() {
                let mut label = StyledLine::new();
                label.code_block = true;
                label.preserve_spacing = true;
                label.push_str(
                    &format!(" {lang}"),
                    Style::default()
                        .fg(MUTED)
                        .bg(CODE_BG)
                        .add_modifier(Modifier::ITALIC),
                );
                lines.push(label);
            }
            fence = Some(Fence {
                diff: matches!(lang.as_str(), "diff" | "patch"),
            });
            continue;
        }
        if let Some(active) = fence.as_ref() {
            lines.push(render_code_line(raw, active.diff));
            continue;
        }
        lines.push(render_markdown_line(raw));
    }
    lines
}

fn render_code_line(raw: &str, diff: bool) -> StyledLine {
    let mut line = StyledLine::new();
    line.code_block = true;
    line.preserve_spacing = true;
    line.diff_line = diff;
    let style = if diff {
        diff_style(raw)
    } else {
        Style::default().fg(CODE_FG).bg(CODE_BG)
    };
    line.push_str(raw, style);
    line
}

fn diff_style(line: &str) -> Style {
    let base = Style::default().bg(CODE_BG);
    if line.starts_with("diff --git")
        || line.starts_with("---")
        || line.starts_with("+++")
    {
        base.fg(MUTED).add_modifier(Modifier::BOLD)
    } else if line.starts_with("@@") {
        base.fg(GOLD).add_modifier(Modifier::BOLD)
    } else if line.starts_with('+') {
        base.fg(EMERALD)
    } else if line.starts_with('-') {
        base.fg(RED)
    } else {
        base.fg(CODE_FG)
    }
}

fn inline_code_style() -> Style {
    Style::default()
        .fg(Color::Rgb(220, 226, 236))
        .bg(CODE_BG)
}

fn heading_prefix(raw: &str) -> Option<usize> {
    let hashes = raw.chars().take_while(|ch| *ch == '#').count();
    if !(1..=3).contains(&hashes) {
        return None;
    }
    let next = raw.chars().nth(hashes);
    if next.is_none() || next == Some(' ') {
        Some(hashes)
    } else {
        None
    }
}

fn list_marker(chars: &[char]) -> Option<(usize, usize)> {
    let mut index = 0;
    while index < chars.len() && chars[index] == ' ' {
        index += 1;
    }
    if index + 1 < chars.len()
        && matches!(chars[index], '-' | '*')
        && chars[index + 1] == ' '
    {
        return Some((index + 2, index + 2));
    }
    if index < chars.len() && chars[index].is_ascii_digit() {
        let mut end = index;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }
        if end + 1 < chars.len() && chars[end] == '.' && chars[end + 1] == ' ' {
            return Some((end + 2, end + 2));
        }
    }
    None
}

fn render_markdown_line(raw: &str) -> StyledLine {
    let mut line = StyledLine::new();
    if let Some(hashes) = heading_prefix(raw) {
        let base = Style::default()
            .fg(CYAN)
            .add_modifier(Modifier::BOLD);
        let marker = Style::default().fg(MUTED).add_modifier(Modifier::BOLD);
        line.push_str(&"#".repeat(hashes), marker);
        let rest: String = raw.chars().skip(hashes).collect();
        parse_inline_into(&mut line, &rest, base);
        return line;
    }

    let chars: Vec<char> = raw.chars().collect();
    if let Some((content_start, indent)) = list_marker(&chars) {
        line.hanging_indent = indent;
        let base = Style::default();
        let marker = Style::default().fg(CYAN);
        let leading: String = chars[..content_start].iter().collect();
        line.push_str(&leading, marker);
        let rest: String = chars[content_start..].iter().collect();
        parse_inline_into(&mut line, &rest, base);
        return line;
    }

    parse_inline_into(&mut line, raw, Style::default());
    line
}

fn find_char(chars: &[char], start: usize, needle: char) -> Option<usize> {
    let mut index = start;
    while index < chars.len() {
        if chars[index] == needle {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn find_double_asterisk(chars: &[char], start: usize) -> Option<usize> {
    let mut index = start;
    while index + 1 < chars.len() {
        if chars[index] == '*' && chars[index + 1] == '*' {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn parse_inline_into(line: &mut StyledLine, text: &str, base: Style) {
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == '`' {
            if let Some(end) = find_char(&chars, index + 1, '`') {
                if end > index + 1 {
                    let content: String = chars[index + 1..end].iter().collect();
                    line.push_str(&content, base.patch(inline_code_style()));
                    index = end + 1;
                    continue;
                }
            }
        }
        if chars[index] == '*' && index + 1 < chars.len() && chars[index + 1] == '*' {
            if let Some(end) = find_double_asterisk(&chars, index + 2) {
                if end > index + 2 {
                    let content: String = chars[index + 2..end].iter().collect();
                    line.push_str(
                        &content,
                        base.patch(Style::default().add_modifier(Modifier::BOLD)),
                    );
                    index = end + 2;
                    continue;
                }
            }
        }
        if chars[index] == '*' {
            if let Some(end) = find_char(&chars, index + 1, '*') {
                if end > index + 1 && !(index + 1 < chars.len() && chars[index + 1] == '*') {
                    let content: String = chars[index + 1..end].iter().collect();
                    line.push_str(
                        &content,
                        base.patch(Style::default().add_modifier(Modifier::ITALIC)),
                    );
                    index = end + 1;
                    continue;
                }
            }
        }
        line.push_char(chars[index], base);
        index += 1;
    }
}

pub fn looks_like_diff(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    lines.iter().any(|line| {
        line.starts_with("diff --git ")
            || line.starts_with("@@ ")
            || line.starts_with("@@ -")
            || line.starts_with("*** Begin Patch")
    }) || (lines.iter().any(|line| line.starts_with("--- "))
        && lines.iter().any(|line| line.starts_with("+++ ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fenced_code_blocks_and_unclosed_streaming_fences_render_safely() {
        let lines = render_markdown("before\n```rust\nfn main() {\n  body();\n```\nafter");
        assert!(lines.iter().any(|line| line.text == " rust" && line.code_block));
        let code = lines.iter().find(|line| line.text == "fn main() {").unwrap();
        assert_eq!(code.style_at(0).bg, Some(CODE_BG));
        assert!(lines.iter().any(|line| line.text == "  body();"));
        assert_eq!(lines.last().unwrap().text, "after");
        let unclosed = render_markdown("```diff\n+added\n-removed\n@@ -1 +1 @@");
        assert!(unclosed.iter().any(|line| line.text == " diff" && line.code_block));
        assert_eq!(unclosed[1].style_at(0).fg, Some(EMERALD));
        assert_eq!(unclosed[2].style_at(0).fg, Some(RED));
        assert_eq!(unclosed[3].style_at(0).fg, Some(GOLD));
    }

    #[test]
    fn diff_headers_are_muted_bold_and_diff_shape_is_detected() {
        let lines = render_markdown(
            "```patch\ndiff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n-old\n+new\n```",
        );
        let header = lines.iter().find(|line| line.text.starts_with("diff --git")).unwrap();
        assert!(header.style_at(0).add_modifier.contains(Modifier::BOLD));
        assert_eq!(header.style_at(0).fg, Some(MUTED));
        assert_eq!(lines.iter().find(|line| line.text == "-old").unwrap().style_at(0).fg, Some(RED));
        assert_eq!(lines.iter().find(|line| line.text == "+new").unwrap().style_at(0).fg, Some(EMERALD));
        assert!(looks_like_diff("diff --git a/a b/a\n@@ -1 +1 @@"));
        assert!(!looks_like_diff("normal markdown\n- list item"));
    }

    #[test]
    fn headings_inline_spans_and_lists_keep_char_boundaries() {
        let lines = render_markdown("# Title\nnormal `code` and **bold** and *italic*\n- item one");
        let heading = &lines[0];
        assert!(heading.text.starts_with("# Title"));
        assert_eq!(heading.style_at(2).fg, Some(CYAN));
        assert!(heading.style_at(2).add_modifier.contains(Modifier::BOLD));

        let inline = &lines[1];
        assert_eq!(inline.text, "normal code and bold and italic");
        let code_at = inline.text.find("code").unwrap();
        assert_eq!(inline.style_at(code_at).bg, Some(CODE_BG));
        let bold_at = inline.text.find("bold").unwrap();
        assert!(inline.style_at(bold_at).add_modifier.contains(Modifier::BOLD));
        let italic_at = inline.text.find("italic").unwrap();
        assert!(inline.style_at(italic_at).add_modifier.contains(Modifier::ITALIC));

        let list = &lines[2];
        assert_eq!(list.text, "- item one");
        assert_eq!(list.hanging_indent, 2);
        assert_eq!(list.style_at(0).fg, Some(CYAN));
    }

    #[test]
    fn utf8_multibyte_text_is_never_split_mid_character() {
        let lines = render_markdown("# héllo 世界\n**größer** `日本語` *ünïcode*");
        assert_eq!(lines[0].text, "# héllo 世界");
        assert_eq!(lines[0].styles.len(), lines[0].text.chars().count());
        assert_eq!(lines[1].text, "größer 日本語 ünïcode");
        assert_eq!(lines[1].styles.len(), lines[1].text.chars().count());
        let markers = render_markdown("`unclosed **still");
        assert_eq!(markers[0].text, "`unclosed **still");
    }
}
