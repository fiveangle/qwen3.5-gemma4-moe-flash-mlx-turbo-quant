//! Streaming parser that splits model output into plain text and tool-call
//! blocks. Gemma 4's chat template emits tool calls as:
//!
//!     <|tool_call>call:NAME{arg1:<|"|>value<|"|>,arg2:42}<tool_call|>
//!
//! We buffer as little as possible so text can stream to clients in real time.

const START_MARKER: &str = "<|tool_call>";
const END_MARKER: &str = "<tool_call|>";
const STRING_QUOTE: &str = "<|\"|>";
const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

#[derive(Debug)]
pub enum ParseEvent {
    /// Plain text to pass through to `delta.content`.
    Text(String),
    /// One completed tool call. `arguments` is a JSON string (per OpenAI spec).
    ToolCall { name: String, arguments: String },
}

enum State {
    Text,
    InCall,
    InChannel,
}

pub struct ToolCallParser {
    buf: String,
    state: State,
}

impl ToolCallParser {
    pub fn new() -> Self {
        Self { buf: String::new(), state: State::Text }
    }

    /// Append text from the model; return any complete events that can be emitted.
    pub fn push(&mut self, chunk: &str) -> Vec<ParseEvent> {
        self.buf.push_str(chunk);
        self.drain(false)
    }

    /// Flush any remaining buffered text as-is. Called when generation ends.
    pub fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn drain(&mut self, flushing: bool) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        loop {
            match self.state {
                State::Text => {
                    let call_idx = self.buf.find(START_MARKER);
                    let chan_idx = self.buf.find(CHANNEL_OPEN);
                    let (first_idx, is_call) = match (call_idx, chan_idx) {
                        (Some(a), Some(b)) if a <= b => (Some(a), true),
                        (Some(_), Some(b)) => (Some(b), false),
                        (Some(a), None) => (Some(a), true),
                        (None, Some(b)) => (Some(b), false),
                        (None, None) => (None, false),
                    };
                    if let Some(i) = first_idx {
                        if i > 0 {
                            let text: String = self.buf.drain(..i).collect();
                            events.push(ParseEvent::Text(text));
                        }
                        if is_call {
                            self.buf.drain(..START_MARKER.len());
                            self.state = State::InCall;
                        } else {
                            self.buf.drain(..CHANNEL_OPEN.len());
                            self.state = State::InChannel;
                        }
                        continue;
                    }
                    // No markers. Emit everything except a trailing prefix
                    // that could still be the start of either marker.
                    let safe = safe_emit_len_multi(
                        &self.buf,
                        &[START_MARKER, CHANNEL_OPEN],
                        flushing,
                    );
                    if safe > 0 {
                        let text: String = self.buf.drain(..safe).collect();
                        events.push(ParseEvent::Text(text));
                    }
                    break;
                }
                State::InCall => {
                    if let Some(j) = self.buf.find(END_MARKER) {
                        let body: String = self.buf.drain(..j).collect();
                        self.buf.drain(..END_MARKER.len());
                        if let Some((name, args)) = parse_call_body(&body) {
                            events.push(ParseEvent::ToolCall { name, arguments: args });
                        } else {
                            // Malformed — surface as text rather than dropping silently.
                            events.push(ParseEvent::Text(format!(
                                "{}{}{}", START_MARKER, body, END_MARKER
                            )));
                        }
                        self.state = State::Text;
                        continue;
                    }
                    // End marker not present yet. If we're flushing at the end
                    // of generation, surface the partial call as text.
                    if flushing && !self.buf.is_empty() {
                        let body: String = self.buf.drain(..).collect();
                        events.push(ParseEvent::Text(format!("{}{}", START_MARKER, body)));
                    }
                    break;
                }
                State::InChannel => {
                    if let Some(j) = self.buf.find(CHANNEL_CLOSE) {
                        // Discard the channel body entirely (thinking/metadata).
                        self.buf.drain(..j);
                        self.buf.drain(..CHANNEL_CLOSE.len());
                        self.state = State::Text;
                        continue;
                    }
                    // Close marker not present yet. Discard what we have so it
                    // doesn't leak. Keep a trailing prefix that could start the
                    // close marker so we don't miss it next chunk.
                    let keep = max_marker_prefix_suffix(&self.buf, CHANNEL_CLOSE);
                    let drop_to = self.buf.len() - keep;
                    if drop_to > 0 {
                        self.buf.drain(..drop_to);
                    }
                    if flushing {
                        // End of generation inside a channel block — drop everything.
                        self.buf.clear();
                    }
                    break;
                }
            }
        }
        events
    }
}

/// How much of `buf` we can safely emit without possibly cutting through a
/// future match of any of `markers`. When `flushing`, we emit everything.
fn safe_emit_len_multi(buf: &str, markers: &[&str], flushing: bool) -> usize {
    if flushing {
        return buf.len();
    }
    let mut cutoff = buf.len();
    for m in markers {
        let c = safe_emit_len(buf, m, false);
        if c < cutoff {
            cutoff = c;
        }
    }
    cutoff
}

/// How much of `buf` we can safely emit without possibly cutting through a
/// future marker match. Returns up to `buf.len() - max_prefix_match`. When
/// `flushing`, we emit everything.
fn safe_emit_len(buf: &str, marker: &str, flushing: bool) -> usize {
    if flushing {
        return buf.len();
    }
    let max_hold = marker.len() - 1;
    // Find the longest suffix of buf that is a prefix of marker.
    // Simple O(n*m) scan, with n, m small.
    let len = buf.len();
    let start = len.saturating_sub(max_hold);
    // Must be on a char boundary; walk forward if not.
    let start = (start..=len).find(|&i| buf.is_char_boundary(i)).unwrap_or(len);
    for i in start..=len {
        if !buf.is_char_boundary(i) {
            continue;
        }
        let tail = &buf[i..];
        if marker.starts_with(tail) {
            return i;
        }
    }
    len
}

/// Length of the longest suffix of `buf` that is a (non-empty) prefix of
/// `marker`. Used when we're discarding buffered content but must keep a
/// trailing slice that could start a marker.
fn max_marker_prefix_suffix(buf: &str, marker: &str) -> usize {
    let max_hold = marker.len().saturating_sub(1);
    let len = buf.len();
    let start = len.saturating_sub(max_hold);
    let start = (start..=len).find(|&i| buf.is_char_boundary(i)).unwrap_or(len);
    for i in start..len {
        if !buf.is_char_boundary(i) {
            continue;
        }
        let tail = &buf[i..];
        if marker.starts_with(tail) {
            return len - i;
        }
    }
    0
}

/// Parse `call:NAME{body}` and return `(name, json_args_string)`.
fn parse_call_body(body: &str) -> Option<(String, String)> {
    let s = body.trim();
    let s = s.strip_prefix("call:")?;
    let open = s.find('{')?;
    let name = s[..open].trim().to_string();
    if name.is_empty() {
        return None;
    }
    // Find matching closing brace.
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut close = None;
    let mut in_str = false;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'"' { in_str = false; }
        } else if bytes[i..].starts_with(STRING_QUOTE.as_bytes()) {
            // Advance past the synthetic quote.
            i += STRING_QUOTE.len();
            in_str = true;
            continue;
        } else {
            match b {
                b'"' => { in_str = true; }
                b'{' => { depth += 1; }
                b'}' => {
                    depth -= 1;
                    if depth == 0 { close = Some(i); break; }
                }
                _ => {}
            }
        }
        i += 1;
    }
    let close = close?;
    let raw = &s[open..=close];

    let json = normalize_to_json(raw);
    Some((name, json))
}

/// Best-effort conversion of Gemma's call body to valid JSON.
/// - Replace `<|"|>` with `"`
/// - Quote bare identifier keys.
/// - If parseable as JSON, re-serialize compactly.
/// - Otherwise, return the result of the textual substitution as-is.
fn normalize_to_json(body: &str) -> String {
    let mut s = body.replace(STRING_QUOTE, "\"");
    s = quote_bare_keys(&s);
    match serde_json::from_str::<serde_json::Value>(&s) {
        Ok(v) => serde_json::to_string(&v).unwrap_or(s),
        Err(_) => s,
    }
}

fn quote_bare_keys(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'"' { in_str = false; }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        // Potential bare key: after `{` or `,` (and optional whitespace) comes an identifier, then `:`.
        let is_key_pos = matches!(b, b'{' | b',');
        out.push(b as char);
        i += 1;
        if !is_key_pos {
            continue;
        }
        // Skip whitespace
        while i < bytes.len() && (bytes[i] as char).is_whitespace() {
            out.push(bytes[i] as char);
            i += 1;
        }
        // Is there an unquoted identifier?
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' {
                i += 1;
            } else {
                break;
            }
        }
        if i > start {
            // Check if followed by `:` (maybe after whitespace).
            let mut j = i;
            while j < bytes.len() && (bytes[j] as char).is_whitespace() { j += 1; }
            if j < bytes.len() && bytes[j] == b':' {
                out.push('"');
                out.push_str(&s[start..i]);
                out.push('"');
            } else {
                out.push_str(&s[start..i]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_streams_through() {
        let mut p = ToolCallParser::new();
        let evs = p.push("Hello, world!");
        assert_eq!(evs.len(), 1);
        matches!(&evs[0], ParseEvent::Text(s) if s == "Hello, world!");
    }

    #[test]
    fn simple_tool_call() {
        let mut p = ToolCallParser::new();
        p.push("before ");
        let call = format!("<|tool_call>call:get_weather{{city:<|\"|>Paris<|\"|>}}<tool_call|>");
        let evs = p.push(&call);
        let mut saw_call = false;
        for e in evs {
            if let ParseEvent::ToolCall { name, arguments } = e {
                assert_eq!(name, "get_weather");
                let v: serde_json::Value = serde_json::from_str(&arguments).unwrap();
                assert_eq!(v["city"], "Paris");
                saw_call = true;
            }
        }
        assert!(saw_call);
    }

    #[test]
    fn channel_block_is_stripped() {
        let mut p = ToolCallParser::new();
        let mut all: Vec<ParseEvent> = Vec::new();
        all.extend(p.push("hello <|channel>thought"));
        all.extend(p.push("ing stuff<channel|> world"));
        all.extend(p.finish());
        let text: String = all.iter().filter_map(|e| match e {
            ParseEvent::Text(s) => Some(s.clone()),
            _ => None,
        }).collect();
        assert_eq!(text, "hello  world", "events: {:?}", all);
    }

    #[test]
    fn channel_block_split_across_many_chunks() {
        let mut p = ToolCallParser::new();
        let mut all: Vec<ParseEvent> = Vec::new();
        all.extend(p.push("pre <|chan"));
        all.extend(p.push("nel>thinking"));
        all.extend(p.push(" more <chan"));
        all.extend(p.push("nel|>post"));
        all.extend(p.finish());
        let text: String = all.iter().filter_map(|e| match e {
            ParseEvent::Text(s) => Some(s.clone()),
            _ => None,
        }).collect();
        assert_eq!(text, "pre post", "events: {:?}", all);
    }

    #[test]
    fn split_markers_across_chunks() {
        let mut p = ToolCallParser::new();
        let mut all: Vec<ParseEvent> = Vec::new();
        all.extend(p.push("hi <|tool"));
        all.extend(p.push("_call>call:f{x:1}<tool_call|>bye"));
        all.extend(p.finish());
        let has_call = all.iter().any(|e| matches!(e, ParseEvent::ToolCall { name, .. } if name == "f"));
        assert!(has_call, "events: {:?}", all);
        let tail_text: String = all.iter().filter_map(|e| match e {
            ParseEvent::Text(s) => Some(s.clone()),
            _ => None,
        }).collect();
        assert!(tail_text.contains("bye"));
    }
}
