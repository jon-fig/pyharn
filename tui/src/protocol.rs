use serde_json::Value;
use std::io::{self, BufRead, BufReader, Write};

pub const PROTOCOL_VERSION: u64 = 1;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecentSession {
    pub id: String,
    pub title: String,
    pub updated_at: f64,
    pub message_count: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayTurn {
    pub role: String,
    pub content: String,
}

pub fn recent_sessions(state: &Value) -> Vec<RecentSession> {
    state
        .get("recent_sessions")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.to_owned();
                    let title = item
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("Untitled")
                        .to_owned();
                    let updated_at = item
                        .get("updated_at")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let message_count = item
                        .get("message_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    Some(RecentSession {
                        id,
                        title,
                        updated_at,
                        message_count,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn transcript_turns(message: &Value) -> Option<Vec<ReplayTurn>> {
    let array = message.get("transcript")?.as_array()?;
    Some(
        array
            .iter()
            .filter_map(|turn| {
                let role = turn.get("role")?.as_str()?;
                if role != "user" && role != "assistant" {
                    return None;
                }
                let content = turn.get("content")?.as_str()?.to_owned();
                Some(ReplayTurn {
                    role: role.to_owned(),
                    content,
                })
            })
            .collect(),
    )
}

#[derive(Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Envelope {
    #[serde(rename = "type")]
    pub kind: String,
    pub protocol_version: Option<u64>,
    pub id: Option<String>,
    pub command: Option<String>,
    pub ok: Option<bool>,
    pub output: Option<String>,
    pub state: Option<Value>,
}

#[derive(Debug)]
pub enum BackendMessage {
    Json(Value),
    Stderr(String),
    StderrClosed,
    Closed,
}

pub fn parse_line(line: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str(line)
}

pub fn write_message<W: Write>(writer: &mut W, value: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, value).map_err(io::Error::other)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

pub fn read_json_lines<R: io::Read>(reader: R, send: impl Fn(BackendMessage)) {
    let reader = BufReader::new(reader);
    for line in reader.lines() {
        match line {
            Ok(line) => match parse_line(&line) {
                Ok(value) => send(BackendMessage::Json(value)),
                Err(error) => send(BackendMessage::Json(serde_json::json!({
                    "type": "protocol_error",
                    "error": format!("invalid JSON from backend: {error}")
                }))),
            },
            Err(error) => {
                send(BackendMessage::Json(serde_json::json!({
                    "type": "protocol_error",
                    "error": format!("could not read backend stdout: {error}")
                })));
                break;
            }
        }
    }
    send(BackendMessage::Closed);
}

pub fn event_type(value: &Value) -> &str {
    value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
}

pub fn string_field<'a>(value: &'a Value, field: &str) -> &'a str {
    value.get(field).and_then(Value::as_str).unwrap_or("")
}

pub fn bool_field(value: &Value, field: &str) -> bool {
    value.get(field).and_then(Value::as_bool).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_every_python_event_and_all_protocol_envelopes() {
        let samples = [
            serde_json::json!({"type":"hello","protocol_version":1,"workspace":"/repo","provider":"ollama","model":"qwen","auth_env":"none","context_window":8192,"max_output_tokens":1024,"sandbox":"trusted","history_count":0,"session_id":null}),
            serde_json::json!({"type":"turn_started","turn_id":"t1","prompt":"hi","timestamp":1.0,"monotonic":2.0}),
            serde_json::json!({"type":"thinking_delta","turn_id":"t1","iteration":1,"text":"hmm"}),
            serde_json::json!({"type":"thinking_done","turn_id":"t1","iteration":1,"text":"hmm"}),
            serde_json::json!({"type":"text_delta","turn_id":"t1","iteration":1,"text":"hello"}),
            serde_json::json!({"type":"tool_requested","turn_id":"t1","call_id":"c1","name":"read_file","summary":"src/main.py"}),
            serde_json::json!({"type":"tool_started","turn_id":"t1","call_id":"c1","name":"read_file"}),
            serde_json::json!({"type":"tool_completed","turn_id":"t1","call_id":"c1","name":"read_file","preview":"ok","truncated":false,"error":false}),
            serde_json::json!({"type":"approval_requested","turn_id":"t1","request_id":"a1","category":"shell","details":"echo safe"}),
            serde_json::json!({"type":"approval_resolved","turn_id":"t1","request_id":"a1","decision":"session"}),
            serde_json::json!({"type":"usage_updated","turn_id":"t1","input_tokens":10,"output_tokens":2,"cached_tokens":1,"total_tokens":12,"estimated_input":10}),
            serde_json::json!({"type":"status","turn_id":"t1","message":"retrying"}),
            serde_json::json!({"type":"prompt_queued","turn_id":"t1","id":"p1","preview":"next","pending":[{"id":"p1","preview":"next"}]}),
            serde_json::json!({"type":"queue_updated","turn_id":"t1","pending":[]}),
            serde_json::json!({"type":"turn_completed","turn_id":"t1","final_text":"done","elapsed_ms":100.0,"cancelled":false}),
            serde_json::json!({"type":"turn_error","turn_id":"t1","error":"failed","elapsed_ms":100.0}),
            serde_json::json!({"type":"command_result","id":"r1","command":"/help","ok":true,"output":"help","state":{"workspace":"/repo","provider":"ollama","model":"qwen","context_window":8192,"max_output_tokens":1024,"sandbox":"trusted","session_id":null,"history_count":0}}),
            serde_json::json!({"type":"protocol_error","error":"bad json"}),
            serde_json::json!({"type":"bye"}),
        ];
        for sample in samples {
            let kind = event_type(&sample).to_owned();
            let mut sample = sample;
            sample["future_field"] = serde_json::json!({"ok":true});
            let value = parse_line(&sample.to_string()).unwrap();
            assert_eq!(event_type(&value), kind);
            assert_eq!(value["future_field"]["ok"], true);
            let envelope: Envelope = serde_json::from_value(value).unwrap();
            assert_eq!(envelope.kind, kind);
        }
    }

    #[test]
    fn encodes_each_python_inbound_request_shape() {
        let requests = [
            serde_json::json!({"type":"submit","text":"hello"}),
            serde_json::json!({"type":"command","id":"r1","text":"/help"}),
            serde_json::json!({"type":"approval_response","request_id":"a1","decision":"yes"}),
            serde_json::json!({"type":"cancel"}),
            serde_json::json!({"type":"shutdown"}),
        ];
        for request in requests {
            assert!(parse_line(&request.to_string()).is_ok());
        }
    }

    #[test]
    fn decodes_recent_sessions_and_replay_transcripts_with_backward_compat() {
        let hello = serde_json::json!({
            "type":"hello",
            "recent_sessions":[
                {"id":"s2","title":"newest","updated_at":200.0,"message_count":4},
                {"id":"s1","title":"older","updated_at":100.0,"message_count":2}
            ]
        });
        let parsed = recent_sessions(&hello);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].id, "s2");
        assert_eq!(parsed[0].title, "newest");
        assert_eq!(parsed[0].message_count, 4);
        assert!((parsed[0].updated_at - 200.0).abs() < f64::EPSILON);

        let legacy = serde_json::json!({"type":"hello","provider":"openai"});
        assert!(recent_sessions(&legacy).is_empty());
        let legacy_result = serde_json::json!({
            "type":"command_result",
            "state":{"session_id":null,"history_count":0}
        });
        assert!(recent_sessions(&legacy_result["state"]).is_empty());

        let result = serde_json::json!({
            "type":"command_result",
            "state":{
                "session_id":"s2",
                "recent_sessions":[
                    {"id":"s2","title":"newest","updated_at":200.0,"message_count":4}
                ]
            },
            "transcript":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"hello"}
            ]
        });
        assert_eq!(recent_sessions(&result["state"])[0].id, "s2");
        let turns = transcript_turns(&result).unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, "user");
        assert_eq!(turns[1].content, "hello");
        assert!(transcript_turns(&legacy_result).is_none());
        let empty_delete = serde_json::json!({"type":"command_result","transcript":[]});
        assert_eq!(transcript_turns(&empty_delete).unwrap().len(), 0);
    }

    #[test]
    fn unknown_future_events_are_preserved_without_failure() {
        let value = parse_line(r#"{"type":"future_event","new":1}"#).unwrap();
        assert_eq!(event_type(&value), "future_event");
        assert_eq!(value["new"], 1);
    }

    #[test]
    fn protocol_writes_one_flushed_json_line() {
        let mut bytes = Vec::new();
        write_message(&mut bytes, &serde_json::json!({"type":"cancel"})).unwrap();
        assert_eq!(String::from_utf8(bytes).unwrap(), "{\"type\":\"cancel\"}\n");
    }
}
