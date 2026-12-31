use crate::app::{App, ItemKind, ThoughtHitbox};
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

pub fn draw(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    frame.render_widget(
        Block::default().style(Style::default().fg(Color::White).bg(CANVAS)),
        area,
    );
    let rows = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(3),
        Constraint::Length(1),
        Constraint::Length(3),
    ])
    .split(area);
    draw_header(frame, app, rows[0]);
    draw_transcript(frame, app, rows[1]);
    draw_status(frame, app, rows[2]);
    draw_composer(frame, app, rows[3]);
    if app.approval.is_none() {
        draw_autocomplete(frame, app, rows[3]);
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

#[derive(Clone)]
struct DisplayRow {
    text: String,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
}

fn wrapped_rows(app: &App, width: usize) -> Vec<DisplayRow> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for (index, item) in app.transcript.iter().enumerate() {
        if !rows.is_empty() {
            rows.push(DisplayRow {
                text: String::new(),
                item_index: None,
                thought: false,
                kind: None,
            });
        }
        match item.kind {
            ItemKind::Thought if item.thought_done && !item.expanded => {
                let summary = format!(
                    "▸ Thought ({} chars / {} lines) — click or Ctrl+T to expand",
                    item.char_count, item.line_count
                );
                push_wrapped(&mut rows, &summary, width, Some(index), true, Some(ItemKind::Thought));
            }
            ItemKind::Thought if item.thought_done && item.expanded => {
                push_wrapped(&mut rows, "▾ Thought", width, Some(index), true, Some(ItemKind::Thought));
                push_wrapped(&mut rows, &item.text, width, Some(index), true, Some(ItemKind::Thought));
            }
            ItemKind::Thought => {
                let preview = rolling_preview(&item.text, 3);
                let text = if preview.is_empty() {
                    "• Thinking…".to_owned()
                } else {
                    format!("• Thinking… {preview}")
                };
                push_wrapped(&mut rows, &text, width, Some(index), true, Some(ItemKind::Thought));
            }
            ItemKind::Tool => {
                let text = tool_row_text(item, width);
                rows.push(DisplayRow {
                    text,
                    item_index: Some(index),
                    thought: false,
                    kind: Some(ItemKind::Tool),
                });
            }
            ItemKind::User => {
                push_wrapped(&mut rows, &format!("› {}", item.text), width, Some(index), false, Some(ItemKind::User));
            }
            ItemKind::Assistant => {
                if !item.text.is_empty() {
                    push_wrapped(&mut rows, &item.text, width, Some(index), false, Some(ItemKind::Assistant));
                }
            }
            ItemKind::Command | ItemKind::Error | ItemKind::Notice => {
                push_wrapped(&mut rows, &item.text, width, Some(index), false, Some(item.kind.clone()));
            }
        }
    }
    if rows.is_empty() {
        rows.push(DisplayRow {
            text: "Type a prompt, or /help for commands.".into(),
            item_index: None,
            thought: false,
            kind: None,
        });
    }
    rows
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

fn tool_row_text(item: &crate::app::TranscriptItem, width: usize) -> String {
    let marker = match item.tool_state.as_str() {
        "ok" => "✓",
        "truncated" => "!",
        "error" => "✗",
        _ => "•",
    };
    let prefix = format!("{marker} ");
    let available = width.saturating_sub(prefix.chars().count());
    format!("{prefix}{}", truncate_at_boundary(&item.text, available))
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

fn push_wrapped(
    rows: &mut Vec<DisplayRow>,
    text: &str,
    width: usize,
    item_index: Option<usize>,
    thought: bool,
    kind: Option<ItemKind>,
) {
    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            rows.push(DisplayRow {
                text: String::new(),
                item_index,
                thought,
                kind: kind.clone(),
            });
            continue;
        }
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let extra = usize::from(!line.is_empty());
            if !line.is_empty() && line.chars().count() + extra + word.chars().count() > width {
                rows.push(DisplayRow {
                    text: std::mem::take(&mut line),
                    item_index,
                    thought,
                    kind: kind.clone(),
                });
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            rows.push(DisplayRow {
                text: line,
                item_index,
                thought,
                kind: kind.clone(),
            });
        }
    }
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
    let visible: Vec<Line> = rows
        .iter()
        .skip(offset)
        .take(viewport)
        .map(|row| {
            let (text, style) = if row.thought {
                (row.text.clone(), Style::default().fg(Color::Rgb(195, 150, 235)))
            } else if row.kind == Some(ItemKind::User) {
                (row.text.clone(), Style::default().fg(CYAN).add_modifier(Modifier::BOLD))
            } else if row.kind == Some(ItemKind::Error) {
                (format!("│ {}", row.text), Style::default().fg(Color::Rgb(255, 115, 115)))
            } else if row.kind == Some(ItemKind::Command) {
                (format!("│ {}", row.text), Style::default().fg(Color::Rgb(145, 152, 168)))
            } else if row.kind == Some(ItemKind::Notice) {
                (format!("· {}", row.text), Style::default().fg(Color::Rgb(145, 152, 168)).add_modifier(Modifier::ITALIC))
            } else if row.kind == Some(ItemKind::Tool) {
                let style = if row.text.starts_with("✗") || row.text.contains("error") {
                    Style::default().fg(Color::Rgb(255, 115, 115))
                } else {
                    Style::default().fg(Color::Rgb(175, 183, 198))
                };
                (row.text.clone(), style)
            } else {
                (row.text.clone(), Style::default().fg(Color::White))
            };
            Line::from(Span::styled(text, style))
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
    frame.render_widget(
        Paragraph::new(app.composer.as_str()).style(Style::default().fg(Color::White).bg(SURFACE)),
        inner,
    );
    let before = &app.composer[..app.cursor.min(app.composer.len())];
    let line = before.matches('\n').count();
    let col = before.rsplit('\n').next().unwrap_or("").chars().count();
    let y = inner
        .y
        .saturating_add(line as u16)
        .min(inner.y.saturating_add(inner.height.saturating_sub(1)));
    let x = inner
        .x
        .saturating_add(col as u16)
        .min(inner.x.saturating_add(inner.width.saturating_sub(1)));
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
    use crate::app::TranscriptItem;

    #[test]
    fn thought_rows_auto_collapse_and_expansion_has_click_rows() {
        let mut app = App::default();
        app.transcript.push(crate::app::TranscriptItem {
            kind: ItemKind::Thought,
            text: "reasoning detail".into(),
            call_id: String::new(),
            tool_name: String::new(),
            tool_state: String::new(),
            truncated: false,
            error: false,
            thought_done: true,
            expanded: false,
            char_count: 16,
            line_count: 1,
        });
        let collapsed = wrapped_rows(&app, 80);
        assert!(collapsed[0].text.contains("▸ Thought"));
        app.transcript[0].expanded = true;
        let expanded = wrapped_rows(&app, 80);
        assert_eq!(expanded[0].text, "▾ Thought");
        assert_eq!(expanded[1].text, "reasoning detail");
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
        app.transcript.push(TranscriptItem {
            kind: ItemKind::Thought,
            text: "thought".into(),
            call_id: String::new(),
            tool_name: String::new(),
            tool_state: String::new(),
            truncated: false,
            error: false,
            thought_done: true,
            expanded: false,
            char_count: 7,
            line_count: 1,
        });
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

    #[test]
    fn tool_rows_use_one_status_glyph_and_truncate_at_word_boundary() {
        let mut item = TranscriptItem {
            kind: ItemKind::Tool,
            text: "glob src/a_very_long_filename.py — 42 matches".into(),
            call_id: "c1".into(),
            tool_name: "glob".into(),
            tool_state: "running".into(),
            truncated: false,
            error: false,
            thought_done: false,
            expanded: false,
            char_count: 0,
            line_count: 0,
        };
        let row = tool_row_text(&item, 24);
        assert!(row.starts_with("• glob "));
        assert!(!row.starts_with("• •"));
        assert!(row.ends_with('…'));
        assert!(!row.contains("py…"));
        item.tool_state = "error".into();
        assert!(tool_row_text(&item, 24).starts_with("✗ glob "));
    }
}
