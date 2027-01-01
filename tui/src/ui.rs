use crate::app::{App, ComposerLayout, ItemKind, TabHitbox, TabTarget, ThoughtHitbox};
use crate::markdown::{self, StyledLine};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph};
use std::path::Path;

const CANVAS: Color = Color::Rgb(14, 15, 20);
const SURFACE: Color = Color::Rgb(22, 25, 34);
const HEADER: Color = Color::Rgb(18, 20, 28);
const BORDER: Color = Color::Rgb(42, 47, 61);
const CYAN: Color = Color::Rgb(76, 201, 240);
const GOLD: Color = Color::Rgb(245, 190, 90);
const EMERALD: Color = Color::Rgb(65, 210, 145);
const SELECTION_BG: Color = Color::Rgb(38, 79, 120);
const TAB_STRIP_BG: Color = Color::Rgb(22, 25, 34);
const TAB_PILL_ACTIVE_BG: Color = Color::Rgb(20, 44, 58);
const TAB_PILL_HOVER_BG: Color = Color::Rgb(30, 34, 46);
const TAB_MUTED: Color = Color::Rgb(145, 152, 168);
const TAB_CLOSE: Color = Color::Rgb(170, 90, 95);
const TAB_CLOSE_HOVER: Color = Color::Rgb(255, 115, 115);
const TAB_TITLE_MAX: usize = 26;

pub fn draw(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    frame.render_widget(
        Block::default().style(Style::default().fg(Color::White).bg(CANVAS)),
        area,
    );
    app.composer_width = area.width.saturating_sub(2).max(1) as usize;
    let composer = ComposerLayout::new(&app.composer, app.cursor, app.composer_width);
    let composer_height =
        composer.rows.len().clamp(1, 6) as u16 + 2 + u16::from(!app.pending_attachments.is_empty());
    let show_tabs = !app.recent_sessions.is_empty();
    let mut constraints = vec![Constraint::Length(1)];
    if show_tabs {
        constraints.push(Constraint::Length(1));
    }
    constraints.extend([
        Constraint::Min(3),
        Constraint::Length(1),
        Constraint::Length(composer_height),
    ]);
    let rows = Layout::vertical(constraints).split(area);
    let mut row = 0;
    draw_header(frame, app, rows[row]);
    row += 1;
    if show_tabs {
        draw_tab_strip(frame, app, rows[row]);
        row += 1;
    } else {
        app.clear_tab_hitboxes();
    }
    let transcript_row = rows[row];
    row += 1;
    let status_row = rows[row];
    row += 1;
    let composer_row = rows[row];
    draw_transcript(frame, app, transcript_row);
    draw_status(frame, app, status_row);
    draw_composer(frame, app, composer_row);
    if app.approval.is_none() {
        draw_autocomplete(frame, app, composer_row);
    }
    if app.approval.is_some() {
        draw_approval(frame, app, area);
    }
}

fn draw_header(frame: &mut Frame, app: &App, area: Rect) {
    let workspace = Path::new(&app.header.workspace)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("workspace");
    let provider_model = provider_model(app);
    let sandbox = if app.header.sandbox.is_empty() {
        "sandbox: ?"
    } else if app.header.sandbox == "bwrap" {
        "sandbox: bwrap"
    } else {
        "sandbox: trusted"
    };
    let line = Line::from(vec![
        Span::styled(
            " pyharn ",
            Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(BORDER)),
        Span::styled(workspace, Style::default().fg(Color::White)),
        Span::styled(" │ ", Style::default().fg(BORDER)),
        Span::styled(provider_model, Style::default().fg(GOLD)),
        Span::styled(" │ ", Style::default().fg(BORDER)),
        Span::styled(
            sandbox,
            Style::default().fg(if app.header.sandbox == "bwrap" {
                CYAN
            } else {
                EMERALD
            }),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(HEADER)),
        area,
    );
}

fn provider_model(app: &App) -> String {
    match (
        app.backend_closed || app.status.starts_with("disconnected"),
        app.header.provider.as_str(),
        app.header.model.as_str(),
    ) {
        (true, _, _) => "disconnected".to_owned(),
        (false, "", "") => "connecting".to_owned(),
        (false, provider, model) if model.is_empty() => provider.to_owned(),
        (false, provider, model) if provider.is_empty() => model.to_owned(),
        (false, provider, model) => format!("{provider} / {model}"),
    }
}

pub struct TabStripVisual {
    pub spans: Vec<Span<'static>>,
    pub hitboxes: Vec<TabHitbox>,
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn sanitized_tab_title(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let collapsed = if collapsed.is_empty() {
        "Untitled".to_owned()
    } else {
        collapsed
    };
    truncate_chars(&collapsed, TAB_TITLE_MAX)
}

pub fn tab_strip_visual(app: &App, area: Rect) -> TabStripVisual {
    let width = area.width as usize;
    let mut spans = Vec::new();
    let mut hitboxes = Vec::new();
    if width == 0 || app.recent_sessions.is_empty() {
        return TabStripVisual { spans, hitboxes };
    }
    let x = area.x;
    let y = area.y;
    let plus_style = if app.tab_hover == Some(TabTarget::New) {
        Style::default()
            .fg(Color::White)
            .bg(TAB_PILL_HOVER_BG)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
            .fg(CYAN)
            .bg(TAB_STRIP_BG)
            .add_modifier(Modifier::BOLD)
    };
    let plus_text = truncate_chars(" + ", width);
    let plus_width = plus_text.chars().count();
    if plus_width > 0 {
        hitboxes.push(TabHitbox {
            rect: Rect::new(x, y, plus_width as u16, 1),
            target: TabTarget::New,
        });
        spans.push(Span::styled(plus_text, plus_style));
    }
    if width <= plus_width {
        return TabStripVisual { spans, hitboxes };
    }
    let titles: Vec<String> = app
        .recent_sessions
        .iter()
        .map(|session| sanitized_tab_title(&session.title))
        .collect();
    let count = titles.len();
    let pill_widths: Vec<usize> = titles
        .iter()
        .map(|title| title.chars().count() + 4)
        .collect();
    let available = width - plus_width;
    let overflow_text = |overflow: usize| format!(" +{overflow} ");
    let mut best_k = None;
    let mut pill_cost = 0usize;
    for k in 0..=count {
        if k > 0 {
            pill_cost += 1 + pill_widths[k - 1];
        }
        let mut total = pill_cost;
        if k < count {
            total += 1 + overflow_text(count - k).chars().count();
        }
        if total <= available {
            best_k = Some(k);
        } else if k > 0 {
            break;
        }
    }
    let Some(kept) = best_k else {
        return TabStripVisual { spans, hitboxes };
    };
    let mut cursor = x + plus_width as u16;
    for index in 0..kept {
        spans.push(Span::styled(
            "│",
            Style::default().fg(BORDER).bg(TAB_STRIP_BG),
        ));
        cursor += 1;
        let title = &titles[index];
        let title_len = title.chars().count();
        let active =
            app.header.session_id.as_deref() == Some(app.recent_sessions[index].id.as_str());
        let hovered = app.tab_hover == Some(TabTarget::Pill(index));
        let pill_style = if active {
            Style::default()
                .fg(CYAN)
                .bg(TAB_PILL_ACTIVE_BG)
                .add_modifier(Modifier::BOLD)
        } else if hovered {
            Style::default().fg(Color::White).bg(TAB_PILL_HOVER_BG)
        } else {
            Style::default().fg(TAB_MUTED).bg(TAB_STRIP_BG)
        };
        let pill_width = pill_widths[index];
        hitboxes.push(TabHitbox {
            rect: Rect::new(cursor, y, pill_width as u16, 1),
            target: TabTarget::Pill(index),
        });
        spans.push(Span::styled(" ", pill_style));
        spans.push(Span::styled(title.clone(), pill_style));
        spans.push(Span::styled(" ", pill_style));
        let close_x = cursor + title_len as u16 + 2;
        let close_hovered = app.tab_hover == Some(TabTarget::Close(index));
        let pill_bg = if active {
            TAB_PILL_ACTIVE_BG
        } else if hovered {
            TAB_PILL_HOVER_BG
        } else {
            TAB_STRIP_BG
        };
        let close_style = if close_hovered {
            Style::default()
                .fg(TAB_CLOSE_HOVER)
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(TAB_CLOSE).bg(pill_bg)
        };
        hitboxes.push(TabHitbox {
            rect: Rect::new(close_x, y, 1, 1),
            target: TabTarget::Close(index),
        });
        spans.push(Span::styled("×", close_style));
        spans.push(Span::styled(" ", pill_style));
        cursor += pill_width as u16;
    }
    if kept < count {
        spans.push(Span::styled(
            "│",
            Style::default().fg(BORDER).bg(TAB_STRIP_BG),
        ));
        spans.push(Span::styled(
            overflow_text(count - kept),
            Style::default().fg(TAB_MUTED).bg(TAB_STRIP_BG),
        ));
    }
    let _ = cursor;
    TabStripVisual { spans, hitboxes }
}

fn draw_tab_strip(frame: &mut Frame, app: &mut App, area: Rect) {
    if app.recent_sessions.is_empty() || area.width == 0 {
        app.clear_tab_hitboxes();
        return;
    }
    let visual = tab_strip_visual(app, area);
    app.set_tab_hitboxes(visual.hitboxes);
    frame.render_widget(
        Paragraph::new(Line::from(visual.spans)).style(Style::default().bg(TAB_STRIP_BG)),
        area,
    );
}

#[derive(Clone)]
struct DisplayRow {
    text: String,
    styles: Vec<Style>,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
}

impl DisplayRow {
    fn blank() -> Self {
        Self {
            text: String::new(),
            styles: Vec::new(),
            item_index: None,
            thought: false,
            kind: None,
        }
    }

    fn plain(
        text: String,
        item_index: Option<usize>,
        thought: bool,
        kind: Option<ItemKind>,
    ) -> Self {
        Self {
            text,
            styles: Vec::new(),
            item_index,
            thought,
            kind,
        }
    }
}

fn wrapped_rows(app: &App, width: usize) -> Vec<DisplayRow> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for (index, item) in app.transcript.iter().enumerate() {
        if !rows.is_empty() {
            rows.push(DisplayRow::blank());
        }
        match item.kind {
            ItemKind::Thought if item.thought_done && !item.expanded => {
                let summary = format!(
                    "▸ Thought ({} chars / {} lines) — click or Ctrl+T to expand",
                    item.char_count, item.line_count
                );
                push_wrapped(
                    &mut rows,
                    &summary,
                    width,
                    Some(index),
                    true,
                    Some(ItemKind::Thought),
                );
            }
            ItemKind::Thought if item.thought_done && item.expanded => {
                push_wrapped(
                    &mut rows,
                    "▾ Thought",
                    width,
                    Some(index),
                    true,
                    Some(ItemKind::Thought),
                );
                push_wrapped(
                    &mut rows,
                    &item.text,
                    width,
                    Some(index),
                    true,
                    Some(ItemKind::Thought),
                );
            }
            ItemKind::Thought => {
                let preview = rolling_preview(&item.text, 3);
                let text = if preview.is_empty() {
                    "• Thinking…".to_owned()
                } else {
                    format!("• Thinking… {preview}")
                };
                push_wrapped(
                    &mut rows,
                    &text,
                    width,
                    Some(index),
                    true,
                    Some(ItemKind::Thought),
                );
            }
            ItemKind::Tool => {
                if item.text.contains('\n') && markdown::looks_like_diff(&item.text) {
                    push_tool_diff_rows(&mut rows, item, width, index);
                } else {
                    rows.push(DisplayRow::plain(
                        tool_row_text(item, width),
                        Some(index),
                        false,
                        Some(ItemKind::Tool),
                    ));
                }
            }
            ItemKind::User => {
                push_wrapped(
                    &mut rows,
                    &format!("› {}", item.text),
                    width,
                    Some(index),
                    false,
                    Some(ItemKind::User),
                );
            }
            ItemKind::Assistant => {
                if !item.text.is_empty() {
                    for line in markdown::render_markdown(&item.text) {
                        push_styled_line(
                            &mut rows,
                            &line,
                            width,
                            Some(index),
                            false,
                            Some(ItemKind::Assistant),
                            "",
                            "",
                        );
                    }
                }
            }
            ItemKind::Command => {
                push_prefixed_block(
                    &mut rows,
                    &item.text,
                    width,
                    Some(index),
                    Some(ItemKind::Command),
                    "│ ",
                    "│ ",
                );
            }
            ItemKind::Error => {
                push_prefixed_block(
                    &mut rows,
                    &item.text,
                    width,
                    Some(index),
                    Some(ItemKind::Error),
                    "│ ",
                    "│ ",
                );
            }
            ItemKind::Notice => {
                push_prefixed_block(
                    &mut rows,
                    &item.text,
                    width,
                    Some(index),
                    Some(ItemKind::Notice),
                    "· ",
                    "  ",
                );
            }
        }
    }
    if rows.is_empty() {
        rows.push(DisplayRow::plain(
            "Type a prompt, or /help for commands.".into(),
            None,
            false,
            None,
        ));
    }
    rows
}

fn tool_marker(name: &str) -> &'static str {
    match name {
        "ok" => "✓",
        "truncated" => "!",
        "error" => "✗",
        _ => "•",
    }
}

fn tool_row_text(item: &crate::app::TranscriptItem, width: usize) -> String {
    let marker = tool_marker(&item.tool_state);
    let prefix = format!("{marker} ");
    let available = width.saturating_sub(prefix.chars().count());
    format!("{prefix}{}", truncate_at_boundary(&item.text, available))
}

fn push_tool_diff_rows(
    rows: &mut Vec<DisplayRow>,
    item: &crate::app::TranscriptItem,
    width: usize,
    index: usize,
) {
    let marker = format!("{} ", tool_marker(&item.tool_state));
    let continuation = " ".repeat(marker.chars().count());
    let rendered = markdown::render_markdown(&item.text);
    for (line_index, line) in rendered.iter().enumerate() {
        let first_prefix = if line_index == 0 { marker.as_str() } else { "" };
        push_styled_line(
            rows,
            line,
            width,
            Some(index),
            false,
            Some(ItemKind::Tool),
            first_prefix,
            &continuation,
        );
    }
}

fn rolling_preview(text: &str, count: usize) -> String {
    text.lines()
        .rev()
        .take(count)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" / ")
}

fn truncate_at_boundary(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    if width == 0 {
        return String::new();
    }
    let usable = width.saturating_sub(2);
    let mut end = 0;
    for (index, word) in text.split_whitespace().scan(0usize, |offset, word| {
        let start = text[*offset..]
            .find(word)
            .map_or(*offset, |found| *offset + found);
        *offset = start + word.len();
        Some((start, word))
    }) {
        let word_end = index + word.len();
        if word_end > usable {
            break;
        }
        end = word_end;
    }
    if end == 0 {
        return "…".to_owned();
    }
    format!("{} …", text[..end].trim_end())
}

fn char_width(text: &str) -> usize {
    text.chars().count()
}

fn push_wrapped(
    rows: &mut Vec<DisplayRow>,
    text: &str,
    width: usize,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
) {
    let width = width.max(1);
    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            rows.push(DisplayRow::plain(
                String::new(),
                item_index,
                thought,
                kind.clone(),
            ));
            continue;
        }
        let leading: String = paragraph.chars().take_while(|ch| *ch == ' ').collect();
        let mut line = leading;
        let mut line_width = char_width(&line);
        let mut has_word = false;
        for word in paragraph.split_whitespace() {
            let word_width = word.chars().count();
            let extra = usize::from(has_word);
            if has_word && line_width + extra + word_width > width {
                rows.push(DisplayRow::plain(
                    std::mem::take(&mut line),
                    item_index,
                    thought,
                    kind.clone(),
                ));
                line = String::new();
                line_width = 0;
                has_word = false;
            }
            let extra = usize::from(has_word);
            if line_width + extra + word_width > width && !has_word && word_width > width {
                // Hard-wrap a single very long token.
                let mut remaining: Vec<char> = word.chars().collect();
                while !remaining.is_empty() {
                    let available = width.saturating_sub(line_width).max(1);
                    let take = available.min(remaining.len());
                    let chunk: String = remaining.drain(..take).collect();
                    line.push_str(&chunk);
                    line_width += take;
                    if !remaining.is_empty() {
                        rows.push(DisplayRow::plain(
                            std::mem::take(&mut line),
                            item_index,
                            thought,
                            kind.clone(),
                        ));
                        line_width = 0;
                    }
                }
                has_word = true;
                continue;
            }
            if has_word {
                line.push(' ');
                line_width += 1;
            }
            line.push_str(word);
            line_width += word_width;
            has_word = true;
        }
        if !line.is_empty() {
            rows.push(DisplayRow::plain(line, item_index, thought, kind.clone()));
        }
    }
}

fn wrap_plain_to_width(text: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    let mut scratch = Vec::new();
    push_wrapped(&mut scratch, text, width, None, false, None);
    rows.extend(scratch.into_iter().map(|row| row.text));
    rows
}

fn push_prefixed_block(
    rows: &mut Vec<DisplayRow>,
    text: &str,
    width: usize,
    item_index: Option<usize>,
    kind: Option<ItemKind>,
    first_prefix: &str,
    continuation_prefix: &str,
) {
    let prefix_width = char_width(first_prefix).max(char_width(continuation_prefix));
    let inner_width = width.saturating_sub(prefix_width).max(1);
    let wrapped = wrap_plain_to_width(text, inner_width);
    for (index, line) in wrapped.into_iter().enumerate() {
        let prefix = if index == 0 {
            first_prefix
        } else {
            continuation_prefix
        };
        rows.push(DisplayRow::plain(
            format!("{prefix}{line}"),
            item_index,
            false,
            kind.clone(),
        ));
    }
}

fn push_styled_line(
    rows: &mut Vec<DisplayRow>,
    line: &StyledLine,
    width: usize,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
    first_prefix: &str,
    continuation_prefix: &str,
) {
    let width = width.max(1);
    let cells: Vec<(char, Style)> = line
        .text
        .chars()
        .enumerate()
        .map(|(index, ch)| (ch, line.styles.get(index).copied().unwrap_or_default()))
        .collect();
    let continuation = format!("{}{}", continuation_prefix, " ".repeat(line.hanging_indent));
    if line.preserve_spacing {
        let mut start = 0;
        let mut first = true;
        if cells.is_empty() {
            rows.push(styled_row(
                first_prefix,
                Vec::new(),
                item_index,
                thought,
                kind.clone(),
            ));
            return;
        }
        while start < cells.len() {
            let prefix = if first {
                first_prefix
            } else {
                continuation.as_str()
            };
            let available = width.saturating_sub(char_width(prefix)).max(1);
            let end = (start + available).min(cells.len());
            rows.push(styled_row(
                prefix,
                cells[start..end].to_vec(),
                item_index,
                thought,
                kind.clone(),
            ));
            start = end;
            first = false;
        }
        return;
    }

    let mut words: Vec<Vec<(char, Style)>> = Vec::new();
    let mut current_word: Vec<(char, Style)> = Vec::new();
    for (ch, style) in cells {
        if ch.is_whitespace() {
            if !current_word.is_empty() {
                words.push(std::mem::take(&mut current_word));
            }
        } else {
            current_word.push((ch, style));
        }
    }
    if !current_word.is_empty() {
        words.push(current_word);
    }

    let mut first = true;
    let mut current: Vec<(char, Style)> = Vec::new();
    let mut prefix_text = first_prefix.to_owned();
    let mut has_word = false;

    let flush = |rows: &mut Vec<DisplayRow>,
                 current: &mut Vec<(char, Style)>,
                 prefix_text: &str,
                 first: &mut bool| {
        rows.push(styled_row(
            prefix_text,
            std::mem::take(current),
            item_index,
            thought,
            kind.clone(),
        ));
        *first = false;
    };

    if words.is_empty() {
        rows.push(styled_row(
            first_prefix,
            Vec::new(),
            item_index,
            thought,
            kind.clone(),
        ));
        return;
    }

    for word in words {
        let word_len = word.len();
        let mut remaining = word;
        loop {
            let prefix_width = char_width(&prefix_text);
            let line_len = prefix_width + current.len();
            if has_word && line_len + 1 + remaining.len() > width {
                flush(rows, &mut current, &prefix_text, &mut first);
                prefix_text = continuation.clone();
                has_word = false;
            }
            let available = width
                .saturating_sub(char_width(&prefix_text) + current.len())
                .max(1);
            if !has_word && remaining.len() > available {
                // Hard wrap a long token across rows.
                let take = available.min(remaining.len());
                let chunk: Vec<(char, Style)> = remaining.drain(..take).collect();
                if !current.is_empty() {
                    current.push((' ', Style::default()));
                }
                current.extend(chunk);
                flush(rows, &mut current, &prefix_text, &mut first);
                prefix_text = continuation.clone();
                has_word = false;
                if remaining.is_empty() {
                    break;
                }
                continue;
            }
            if has_word {
                current.push((' ', Style::default()));
            }
            current.extend(remaining.drain(..));
            has_word = true;
            break;
        }
        let _ = word_len;
    }
    if !current.is_empty() || first {
        rows.push(styled_row(&prefix_text, current, item_index, thought, kind));
    }
}

fn styled_row(
    prefix: &str,
    cells: Vec<(char, Style)>,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
) -> DisplayRow {
    let mut text = String::new();
    let mut styles = Vec::new();
    for ch in prefix.chars() {
        text.push(ch);
        styles.push(Style::default());
    }
    for (ch, style) in cells {
        text.push(ch);
        styles.push(style);
    }
    DisplayRow {
        text,
        styles,
        item_index,
        thought,
        kind,
    }
}

fn row_base_style(row: &DisplayRow) -> Style {
    if row.thought {
        Style::default().fg(Color::Rgb(195, 150, 235))
    } else {
        match row.kind {
            Some(ItemKind::User) => Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
            Some(ItemKind::Error) => Style::default().fg(Color::Rgb(255, 115, 115)),
            Some(ItemKind::Command) => Style::default().fg(Color::Rgb(145, 152, 168)),
            Some(ItemKind::Notice) => Style::default()
                .fg(Color::Rgb(145, 152, 168))
                .add_modifier(Modifier::ITALIC),
            Some(ItemKind::Tool) => {
                if row.text.starts_with("✗") || row.text.contains(" error") {
                    Style::default().fg(Color::Rgb(255, 115, 115))
                } else {
                    Style::default().fg(Color::Rgb(175, 183, 198))
                }
            }
            _ => Style::default().fg(Color::White),
        }
    }
}

fn selection_range_for_line(
    selection: Option<((usize, usize), (usize, usize))>,
    line_idx: usize,
    line_len: usize,
) -> Option<(usize, usize)> {
    let (start, end) = selection?;
    if line_idx < start.0 || line_idx > end.0 {
        return None;
    }
    let from = if line_idx == start.0 {
        start.1.min(line_len)
    } else {
        0
    };
    let to = if line_idx == end.0 {
        (end.1 + 1).min(line_len)
    } else {
        line_len
    };
    if from < to { Some((from, to)) } else { None }
}

fn draw_transcript(frame: &mut Frame, app: &mut App, area: Rect) {
    let inner = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(BORDER).bg(CANVAS))
        .title(Line::from(" Conversation "));
    let content = inner.inner(area);
    frame.render_widget(inner, area);
    let rows = wrapped_rows(app, content.width as usize);
    let viewport = content.height as usize;
    let maximum = rows.len().saturating_sub(viewport);
    let offset = if app.auto_follow {
        maximum
    } else {
        app.scroll.min(maximum)
    };
    app.scroll = offset;
    let plain_rows: Vec<String> = rows.iter().map(|row| row.text.clone()).collect();
    app.set_transcript_layout(content, offset, plain_rows);
    let selection = app.normalized_selection_points();
    let visible: Vec<Line> = rows
        .iter()
        .skip(offset)
        .take(viewport)
        .enumerate()
        .map(|(screen_row, row)| {
            let line_idx = offset + screen_row;
            let base = row_base_style(row);
            let range = selection_range_for_line(selection, line_idx, row.text.chars().count());
            let mut spans: Vec<Span> = Vec::new();
            let mut current_style: Option<Style> = None;
            let mut current_text = String::new();
            for (col, ch) in row.text.chars().enumerate() {
                let mut style = base.patch(row.styles.get(col).copied().unwrap_or_default());
                if range.is_some_and(|(from, to)| col >= from && col < to) {
                    style = style.patch(Style::default().bg(SELECTION_BG).fg(Color::White));
                }
                if current_style == Some(style) {
                    current_text.push(ch);
                } else {
                    if let Some(previous) = current_style.take() {
                        spans.push(Span::styled(std::mem::take(&mut current_text), previous));
                    }
                    current_style = Some(style);
                    current_text.push(ch);
                }
            }
            if let Some(previous) = current_style {
                spans.push(Span::styled(current_text, previous));
            }
            Line::from(spans)
        })
        .collect();
    frame.render_widget(
        Paragraph::new(visible).style(Style::default().fg(Color::White).bg(CANVAS)),
        content,
    );
    app.thought_hitboxes.clear();
    for (screen_row, row) in rows.iter().skip(offset).take(viewport).enumerate() {
        if row.thought {
            if let Some(item_index) = row.item_index {
                app.thought_hitboxes.push(ThoughtHitbox {
                    rect: Rect::new(content.x, content.y + screen_row as u16, content.width, 1),
                    item_index,
                });
            }
        }
    }
}

fn draw_status(frame: &mut Frame, app: &App, area: Rect) {
    let line = status_line(app, area.width as usize);
    let color = if app.status.starts_with("[Error")
        || app.status.starts_with("Command failed")
        || app.status.starts_with("disconnected")
    {
        Color::Rgb(255, 115, 115)
    } else {
        Color::Rgb(175, 183, 198)
    };
    frame.render_widget(
        Paragraph::new(line).style(Style::default().fg(color).bg(SURFACE)),
        area,
    );
}

fn status_line(app: &App, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let elapsed = app
        .started
        .map_or(0.0, |started| started.elapsed().as_secs_f32());
    let turn = if app.busy {
        format!("working {elapsed:.1}s")
    } else {
        app.status.clone()
    };
    let input = app.usage.input.map(compact_number);
    let output = app.usage.output.map(compact_number);
    let cached = app
        .usage
        .cached
        .filter(|value| *value > 0)
        .map(compact_number);
    let tokens = match (input, output, cached) {
        (Some(input), Some(output), Some(cached)) => {
            Some(format!("in {input}/out {output}/cached {cached}"))
        }
        (Some(input), Some(output), None) => Some(format!("in {input}/out {output}")),
        (Some(input), None, _) => Some(format!("in {input}")),
        (None, Some(output), _) => Some(format!("out {output}")),
        _ => None,
    };
    let has_thought = app
        .transcript
        .iter()
        .any(|item| item.kind == ItemKind::Thought);
    let mut segments = Vec::new();
    if let Some(tokens) = tokens {
        segments.push(tokens);
    }
    if app.queue_count > 0 {
        segments.push(format!("q:{}", app.queue_count));
    }
    if app.stderr_count > 0 {
        segments.push(format!("stderr:{}", app.stderr_count));
    }
    if has_thought {
        segments.push("Ctrl+T thought".to_owned());
    }
    segments.push("Ctrl+C cancel/quit".to_owned());
    let mut accepted = Vec::new();
    let turn_reserve = turn.chars().count().min(12);
    for segment in segments {
        let addition = format!(" │ {segment}");
        let used = accepted
            .iter()
            .map(|part: &String| part.chars().count() + 3)
            .sum::<usize>();
        if turn_reserve + used + addition.chars().count() <= width {
            accepted.push(segment);
        }
    }
    let suffix = accepted
        .iter()
        .map(|segment| format!(" │ {segment}"))
        .collect::<String>();
    let available = width.saturating_sub(suffix.chars().count());
    let line = truncate_at_boundary(&turn, available);
    let mut line = line;
    line.push_str(&suffix);
    line
}

fn compact_number(value: u64) -> String {
    if value >= 1_000_000 {
        format!("{:.1}m", value as f64 / 1_000_000.0)
    } else if value >= 10_000 {
        format!("{}k", value / 1_000)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

fn format_size(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{} KB", bytes.div_ceil(1024))
    } else {
        format!("{bytes} B")
    }
}

fn attachment_strip(app: &App) -> String {
    app.pending_attachments
        .iter()
        .enumerate()
        .map(|(index, attachment)| {
            format!(
                "[{}: {} ({})]",
                index + 1,
                attachment.name,
                format_size(attachment.size)
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn draw_composer(frame: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(
            Style::default()
                .fg(if app.approval.is_some() { GOLD } else { CYAN })
                .bg(SURFACE),
        )
        .title(Line::from(" Prompt "));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let mut text_area = inner;
    if !app.pending_attachments.is_empty() && inner.height > 1 {
        frame.render_widget(
            Paragraph::new(attachment_strip(app)).style(Style::default().fg(GOLD).bg(SURFACE)),
            Rect::new(inner.x, inner.y, inner.width, 1),
        );
        text_area = Rect::new(inner.x, inner.y + 1, inner.width, inner.height - 1);
    }
    if text_area.width == 0 || text_area.height == 0 {
        return;
    }
    let layout = ComposerLayout::new(&app.composer, app.cursor, text_area.width as usize);
    let offset = layout
        .cursor_row
        .saturating_sub(text_area.height as usize - 1);
    let visible: Vec<Line> = layout
        .rows
        .iter()
        .skip(offset)
        .take(text_area.height as usize)
        .map(|row| Line::from(row.clone()))
        .collect();
    frame.render_widget(
        Paragraph::new(visible).style(Style::default().fg(Color::White).bg(SURFACE)),
        text_area,
    );
    let y = text_area.y + (layout.cursor_row - offset) as u16;
    let x = text_area.x + (layout.cursor_col as u16).min(text_area.width - 1);
    frame.set_cursor_position(Position::new(x, y));
}

fn draw_autocomplete(frame: &mut Frame, app: &App, composer_area: Rect) {
    let matches = app.autocomplete_matches();
    if matches.is_empty() || composer_area.y == 0 {
        return;
    }
    let visible_rows = matches.len().min(7);
    let height = (visible_rows + 2) as u16;
    let height = height.min(composer_area.y.max(1));
    let visible_rows = (height as usize).saturating_sub(2);
    if visible_rows == 0 {
        return;
    }
    let y = composer_area.y.saturating_sub(height);
    let rect = Rect::new(composer_area.x, y, composer_area.width, height);
    frame.render_widget(Clear, rect);
    let offset = if app.autocomplete_selected >= visible_rows {
        app.autocomplete_selected + 1 - visible_rows
    } else {
        0
    };
    let lines = matches
        .iter()
        .skip(offset)
        .take(visible_rows)
        .enumerate()
        .map(|(visible, index)| {
            let command = crate::app::COMMANDS[*index];
            let selected = offset + visible == app.autocomplete_selected;
            let style = if selected {
                Style::default()
                    .fg(Color::Rgb(14, 15, 20))
                    .bg(CYAN)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Rgb(185, 193, 208)).bg(SURFACE)
            };
            let text = format!("{:<24} {}", command.completion, command.description);
            Line::from(Span::styled(text, style))
        })
        .collect::<Vec<_>>();
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(BORDER))
                .style(Style::default().bg(SURFACE)),
        ),
        rect,
    );
}

fn draw_approval(frame: &mut Frame, app: &App, area: Rect) {
    let Some(approval) = app.approval.as_ref() else {
        return;
    };
    let width = area.width.min(76).max(1);
    let height = area.height.min(9).max(1);
    let rect = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    frame.render_widget(Clear, rect);
    let details = format!(
        "Category: {}\n\n{}\n\n[y] once   [s] session   [n] deny / Esc",
        approval.category, approval.details
    );
    frame.render_widget(
        Paragraph::new(details)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(GOLD).bg(SURFACE))
                    .title(Line::from(" Approval required ")),
            )
            .style(Style::default().fg(Color::White).bg(SURFACE)),
        rect,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composer_grows_to_six_rows_and_scrolls_to_visible_cursor() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut terminal = Terminal::new(TestBackend::new(40, 18)).unwrap();
        let mut app = App::default();
        app.handle_paste("than\r\nsomething");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let position = terminal.get_cursor_position().unwrap();
        assert_eq!(position.y, 16);
        assert_eq!(position.x, 10);
        let prompt_row = |terminal: &Terminal<TestBackend>| {
            (0..18)
                .find(|y| {
                    (0..40)
                        .map(|x| terminal.backend().buffer()[(x, *y)].symbol())
                        .collect::<String>()
                        .contains("Prompt")
                })
                .unwrap()
        };
        assert_eq!(prompt_row(&terminal), 14); // two lines plus borders
        app.handle_paste(&"é界".repeat(200));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(prompt_row(&terminal), 10); // six-line cap plus borders
        let position = terminal.get_cursor_position().unwrap();
        assert!(position.x > 0 && position.x < 39);
        assert!(position.y > 10 && position.y < 17);
        app.cursor = 0;
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let position = terminal.get_cursor_position().unwrap();
        assert_eq!(position.x, 1);
        assert_eq!(position.y, 11);
    }
    use crate::app::TranscriptItem;

    fn item(kind: ItemKind, text: &str) -> TranscriptItem {
        TranscriptItem {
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

    #[test]
    fn thought_rows_auto_collapse_and_expansion_has_click_rows() {
        let mut app = App::default();
        let mut thought = item(ItemKind::Thought, "reasoning detail");
        thought.thought_done = true;
        thought.char_count = 16;
        thought.line_count = 1;
        app.transcript.push(thought);
        let collapsed = wrapped_rows(&app, 80);
        assert!(collapsed[0].text.contains("▸ Thought"));
        app.transcript[0].expanded = true;
        let expanded = wrapped_rows(&app, 80);
        assert_eq!(expanded[0].text, "▾ Thought");
        assert_eq!(expanded[1].text, "reasoning detail");
    }

    #[test]
    fn wrapped_notice_indents_continuations_without_repeating_dot() {
        let mut app = App::default();
        app.transcript.push(item(
            ItemKind::Notice,
            "this notice is long enough that it wraps over several visual lines cleanly",
        ));
        let rows = wrapped_rows(&app, 24);
        assert!(rows[0].text.starts_with("· "), "{:?}", rows[0].text);
        assert!(rows.len() > 2);
        for row in rows.iter().skip(1) {
            assert!(row.text.starts_with("  "), "{:?}", row.text);
            assert!(!row.text.starts_with("· "), "{:?}", row.text);
        }
    }

    #[test]
    fn command_and_error_blocks_keep_left_bar_on_every_line() {
        let mut app = App::default();
        app.transcript.push(item(
            ItemKind::Command,
            "one long command output line that must wrap several times here",
        ));
        let rows = wrapped_rows(&app, 22);
        assert!(rows.len() > 2);
        for row in rows {
            assert!(row.text.starts_with("│ "), "{:?}", row.text);
        }
    }

    #[test]
    fn markdown_assistant_rows_keep_plain_text_and_styles() {
        let mut app = App::default();
        app.transcript.push(item(
            ItemKind::Assistant,
            "# Heading\n```diff\n-old\n+new\n```\n- list item",
        ));
        let rows = wrapped_rows(&app, 40);
        let texts: Vec<&str> = rows.iter().map(|row| row.text.as_str()).collect();
        assert!(texts.iter().any(|text| text.contains("# Heading")));
        assert!(texts.iter().any(|text| text.trim() == "diff"));
        assert!(texts.iter().any(|text| *text == "-old"));
        assert!(texts.iter().any(|text| *text == "+new"));
        let list_row = rows.iter().find(|row| row.text == "- list item").unwrap();
        assert_eq!(list_row.styles[0].fg, Some(CYAN));
    }

    #[test]
    fn status_line_never_exceeds_narrow_medium_or_wide_width() {
        let mut app = App::default();
        app.status = "[Error: this is a very long provider error message with details]".into();
        app.queue_count = 4;
        app.stderr_count = 12;
        app.usage.input = Some(2366);
        app.usage.output = Some(43);
        app.usage.cached = Some(0);
        let mut thought = item(ItemKind::Thought, "thought");
        thought.thought_done = true;
        thought.char_count = 7;
        thought.line_count = 1;
        app.transcript.push(thought);
        for width in [60, 80, 100, 140] {
            let line = status_line(&app, width);
            assert!(line.chars().count() <= width, "{width}: {line}");
        }
        let narrow = status_line(&app, 60);
        assert!(narrow.contains("in 2.4k/out 43"));
        assert!(narrow.contains("q:4"));
        assert!(narrow.contains("stderr:12"));
        assert!(!narrow.contains("· Ct"));
        let mut without_thought = App::default();
        without_thought.status = "Ready".into();
        assert!(!status_line(&without_thought, 80).contains("Ctrl+T thought"));
    }

    #[test]
    fn header_model_label_changes_from_connecting_to_ready_and_disconnected() {
        let mut app = App::default();
        assert_eq!(provider_model(&app), "connecting");
        app.apply_message(&serde_json::json!({
            "type":"hello","protocol_version":1,"provider":"gemini","model":"gemini-flash"
        }));
        assert_eq!(provider_model(&app), "gemini / gemini-flash");
        app.backend_closed = true;
        app.status = "disconnected".into();
        assert_eq!(provider_model(&app), "disconnected");
    }

    fn recent_app(count: usize, title: &str) -> App {
        let mut app = App::default();
        let recent = (0..count)
            .map(|index| {
                serde_json::json!({
                    "id": format!("s{index}"),
                    "title": title,
                    "updated_at": (1000 - index) as f64,
                    "message_count": 2
                })
            })
            .collect::<Vec<_>>();
        app.apply_message(&serde_json::json!({
            "type":"hello",
            "protocol_version":1,
            "provider":"openai",
            "model":"m",
            "session_id":"s0",
            "recent_sessions": recent
        }));
        app
    }

    #[test]
    fn tab_strip_hides_when_empty_and_renders_plus_pills_and_close() {
        let empty = App::default();
        let hidden = tab_strip_visual(&empty, Rect::new(0, 1, 80, 1));
        assert!(hidden.spans.is_empty());
        assert!(hidden.hitboxes.is_empty());

        let app = recent_app(2, "Chat title");
        let visual = tab_strip_visual(&app, Rect::new(0, 1, 80, 1));
        let text: String = visual
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect();
        assert!(text.starts_with(" + "), "{text:?}");
        assert!(text.contains("Chat title"));
        assert_eq!(text.matches('×').count(), 2);
        assert_eq!(visual.hitboxes.len(), 5);
        let active = visual
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "Chat title")
            .unwrap();
        assert_eq!(active.style.fg, Some(CYAN));
        let close = visual
            .hitboxes
            .iter()
            .find(|hitbox| hitbox.target == TabTarget::Close(0))
            .unwrap();
        assert_eq!(close.rect.width, 1);
        let pill = visual
            .hitboxes
            .iter()
            .find(|hitbox| hitbox.target == TabTarget::Pill(0))
            .unwrap();
        assert!(close.rect.x > pill.rect.x);
        assert!(close.rect.x + close.rect.width <= pill.rect.x + pill.rect.width);
    }

    #[test]
    fn tab_strip_respects_width_and_truncates_utf8_titles_safely() {
        let long_title = "日本語のとても長いセッションタイトルがここに続きますもう少し長くします";
        let app = recent_app(5, long_title);
        let truncated = sanitized_tab_title(long_title);
        assert_eq!(truncated.chars().count(), TAB_TITLE_MAX);
        assert!(truncated.ends_with('…'));
        for width in [60u16, 90, 140] {
            let area = Rect::new(3, 1, width, 1);
            let visual = tab_strip_visual(&app, area);
            let text: String = visual
                .spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect();
            assert!(
                text.chars().count() <= width as usize,
                "{width}: {} chars",
                text.chars().count()
            );
            assert!(!text.contains('\n'));
            let expected_overflow = match width {
                60 => "+4",
                90 => "+3",
                _ => "+1",
            };
            assert!(text.contains(expected_overflow), "{width}: {text:?}");
            for hitbox in &visual.hitboxes {
                assert!(hitbox.rect.x >= area.x);
                assert!(hitbox.rect.x + hitbox.rect.width <= area.x + area.width);
            }
        }
        let narrow = sanitized_tab_title("abcdefghijklmnopqrstuvwxyz0123456789");
        assert_eq!(narrow.chars().count(), TAB_TITLE_MAX);
        assert!(narrow.ends_with('…'));
    }

    #[test]
    fn resumed_replay_renders_separated_user_and_assistant_blocks() {
        let mut app = App::default();
        app.apply_message(&serde_json::json!({
            "type":"command_result",
            "command":"/history open s1",
            "ok":true,
            "output":"Opened older chat (2 messages).",
            "state":{"session_id":"s1","history_count":2},
            "transcript":[
                {"role":"user","content":"hello there"},
                {"role":"assistant","content":"hi back"}
            ]
        }));
        assert_eq!(app.transcript.len(), 2);
        assert_eq!(app.transcript[0].kind, ItemKind::User);
        assert_eq!(app.transcript[1].kind, ItemKind::Assistant);
        assert!(app.auto_follow);
        let rows = wrapped_rows(&app, 60);
        let texts: Vec<&str> = rows.iter().map(|row| row.text.as_str()).collect();
        let user = texts
            .iter()
            .position(|text| text.contains("hello there"))
            .unwrap();
        let assistant = texts
            .iter()
            .position(|text| text.contains("hi back"))
            .unwrap();
        assert!(assistant > user + 1);
        assert_eq!(texts[user + 1], "");
    }

    #[test]
    fn tool_rows_use_one_status_glyph_and_truncate_at_word_boundary() {
        let mut tool = item(
            ItemKind::Tool,
            "glob src/a_very_long_filename.py — 42 matches",
        );
        tool.call_id = "c1".into();
        tool.tool_name = "glob".into();
        tool.tool_state = "running".into();
        let row = tool_row_text(&tool, 24);
        assert!(row.starts_with("• glob "));
        assert!(!row.starts_with("• •"));
        assert!(row.ends_with('…'));
        assert!(!row.contains("py…"));
        tool.tool_state = "error".into();
        assert!(tool_row_text(&tool, 24).starts_with("✗ glob "));
    }
}
