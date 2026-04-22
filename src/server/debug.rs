//! Server-side debug logging.
//!
//! Two independent tiers, controlled via env vars:
//!
//! * **Sane** (`FLASH_DEBUG_PROMPT=1`): prints a concise summary per request
//!   to stderr — char length, token count, head/tail snippets of the rendered
//!   prompt, plus a final completion summary. Intended to always be safe to
//!   leave on.
//!
//! * **YOLO** (`FLASH_DEBUG_YOLO=<dir>`): dumps *everything* for each request
//!   to a single file in `<dir>` — the raw inbound JSON bytes, the rendered
//!   chat-template prompt, the full token-id vector, every inbound worker
//!   event, every outbound SSE frame, and the final response. Intended for
//!   "something's wrong and I don't care about disk" diagnosis. Off by default.
//!
//! The two tiers are independent: you can enable either, both, or neither.
//! Both are cheap when disabled (single env-var check per request).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::SystemTime;

/// Per-request debug context. Cheap to construct; methods are no-ops when
/// the corresponding tier is disabled.
pub struct DebugCtx {
    /// `true` if `FLASH_DEBUG_PROMPT=1`.
    sane: bool,
    /// Optional YOLO file handle (behind a mutex — the SSE stream and the
    /// generation thread both want to write to it).
    yolo: Option<Mutex<File>>,
    /// Opaque request id used in sane log lines.
    req_id: String,
}

impl DebugCtx {
    /// Build a new context from env. `req_id_hint` is a short string used
    /// both in stderr lines and (if YOLO is on) in the dump filename.
    pub fn from_env(req_id_hint: &str) -> Self {
        let sane = std::env::var("FLASH_DEBUG_PROMPT")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);

        let yolo = match std::env::var("FLASH_DEBUG_YOLO") {
            Ok(dir) if !dir.is_empty() => {
                let dir = PathBuf::from(dir);
                if let Err(e) = std::fs::create_dir_all(&dir) {
                    eprintln!(
                        "[flash-moe debug] FLASH_DEBUG_YOLO: cannot create {}: {} — yolo disabled",
                        dir.display(), e
                    );
                    None
                } else {
                    let ts = SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    let path = dir.join(format!("req-{}-{}.log", ts, req_id_hint));
                    match OpenOptions::new().create(true).append(true).open(&path) {
                        Ok(f) => {
                            eprintln!("[flash-moe debug] YOLO dump → {}", path.display());
                            Some(Mutex::new(f))
                        }
                        Err(e) => {
                            eprintln!(
                                "[flash-moe debug] FLASH_DEBUG_YOLO: cannot open {}: {} — yolo disabled",
                                path.display(), e
                            );
                            None
                        }
                    }
                }
            }
            _ => None,
        };

        Self { sane, yolo, req_id: req_id_hint.to_string() }
    }

    #[inline]
    pub fn sane(&self) -> bool { self.sane }
    #[inline]
    pub fn yolo(&self) -> bool { self.yolo.is_some() }
    #[inline]
    pub fn any(&self) -> bool { self.sane || self.yolo() }

    // ---------- YOLO writes ----------

    /// Append a section to the YOLO dump. No-op if YOLO is off.
    fn yolo_section(&self, header: &str, body: &[u8]) {
        if let Some(f) = &self.yolo {
            if let Ok(mut f) = f.lock() {
                let _ = writeln!(f, "\n===== {} =====", header);
                let _ = f.write_all(body);
                if !body.ends_with(b"\n") {
                    let _ = writeln!(f);
                }
            }
        }
    }

    fn yolo_line(&self, header: &str, line: &str) {
        if let Some(f) = &self.yolo {
            if let Ok(mut f) = f.lock() {
                let _ = writeln!(f, "[{}] {}", header, line);
            }
        }
    }

    // ---------- Public log points ----------

    /// Raw inbound request bytes (before JSON parsing), plus method/path/headers
    /// rendered as a readable preamble. `headers_text` should already be a
    /// formatted string; we don't introspect it here.
    pub fn log_raw_request(&self, method: &str, path: &str, headers_text: &str, body: &[u8]) {
        if !self.yolo() { return; }
        let preamble = format!("{} {}\n{}\n", method, path, headers_text);
        self.yolo_section("REQUEST (raw)", preamble.as_bytes());
        self.yolo_section("REQUEST BODY (raw bytes as UTF-8)", body);
    }

    /// Rendered prompt after chat-template application, prior to tokenization.
    pub fn log_rendered_prompt(&self, prompt: &str) {
        if self.sane {
            let (head, tail) = head_tail(prompt, 200);
            eprintln!(
                "[flash-moe debug {}] rendered prompt: {} chars\n  head: {:?}\n  tail: {:?}",
                self.req_id,
                prompt.len(),
                head,
                tail,
            );
        }
        if self.yolo() {
            self.yolo_section("RENDERED PROMPT", prompt.as_bytes());
        }
    }

    /// Token IDs after tokenization. The sane tier reports counts only; YOLO
    /// dumps the full list.
    pub fn log_prompt_ids(&self, ids: &[u32]) {
        if self.sane {
            eprintln!(
                "[flash-moe debug {}] tokenized: {} tokens (first 32: {:?})",
                self.req_id,
                ids.len(),
                &ids[..ids.len().min(32)],
            );
        }
        if self.yolo() {
            let s = format!("count={}\n{:?}\n", ids.len(), ids);
            self.yolo_section("PROMPT TOKEN IDS", s.as_bytes());
        }
    }

    /// Inbound event from the generator (raw text delta, worker-level event,
    /// etc). YOLO only — way too chatty for sane.
    pub fn log_worker_event(&self, kind: &str, payload: &str) {
        self.yolo_line(&format!("WORKER {}", kind), payload);
    }

    /// Outbound SSE frame as it's emitted to the client.
    pub fn log_sse_out(&self, frame: &str) {
        self.yolo_line("SSE OUT", frame);
    }

    /// Outbound non-streaming response (final JSON payload).
    pub fn log_final_response(&self, body: &str) {
        if self.yolo() {
            self.yolo_section("RESPONSE BODY", body.as_bytes());
        }
    }

    /// End-of-request completion summary.
    pub fn log_completion(
        &self,
        finish_reason: &str,
        had_tool_call: bool,
        prompt_tokens: u32,
        completion_tokens: u32,
        text_chars: usize,
    ) {
        if self.sane {
            eprintln!(
                "[flash-moe debug {}] done: {} tok in, {} tok out ({} chars), finish={}, tool_call={}",
                self.req_id, prompt_tokens, completion_tokens, text_chars, finish_reason, had_tool_call
            );
        }
        if self.yolo() {
            let line = format!(
                "finish_reason={} had_tool_call={} prompt_tokens={} completion_tokens={} text_chars={}",
                finish_reason, had_tool_call, prompt_tokens, completion_tokens, text_chars
            );
            self.yolo_section("COMPLETION SUMMARY", line.as_bytes());
        }
    }

    /// Error path.
    pub fn log_error(&self, stage: &str, err: &str) {
        if self.sane {
            eprintln!("[flash-moe debug {}] error during {}: {}", self.req_id, stage, err);
        }
        if self.yolo() {
            let line = format!("stage={} error={}", stage, err);
            self.yolo_section("ERROR", line.as_bytes());
        }
    }
}

/// Extract readable head/tail snippets from a string, respecting char
/// boundaries. Returns `(head, tail)`; if the string is shorter than
/// `2*n`, the head is the whole string and the tail is empty.
fn head_tail(s: &str, n: usize) -> (String, String) {
    if s.chars().count() <= n * 2 {
        return (s.to_string(), String::new());
    }
    let head: String = s.chars().take(n).collect();
    let total = s.chars().count();
    let tail: String = s.chars().skip(total - n).collect();
    (head, tail)
}
