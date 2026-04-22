//! Dedicated generation thread. Owns `Runtime` because `mlx_rs::Array` and
//! the model's Metal buffers are not `Send`-safe across arbitrary tokio tasks.
//! Axum handlers send `GenRequest`s into an mpsc; this thread pulls them one
//! at a time (natural serialization) and drives template rendering, encoding,
//! and generation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;

use crate::engine::{self, FinishReason, SamplingParams, StreamControl, StreamEvent};
use crate::runtime::Runtime;
use super::debug::DebugCtx;
use super::openai::{IncomingMessage, Tool};
use super::template;
use super::tool_parser::{ParseEvent, ToolCallParser};

pub enum WorkerEvent {
    /// Plain text delta to emit as `delta.content`.
    Text(String),
    /// Complete tool call parsed from the model's output.
    ToolCall { name: String, arguments: String },
    /// Generation finished.
    Done {
        finish_reason: FinishReason,
        had_tool_call: bool,
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    Error(String),
}

pub struct GenRequest {
    pub messages: Vec<IncomingMessage>,
    pub tools: Option<Vec<Tool>>,
    pub params: SamplingParams,
    pub reply_tx: mpsc::Sender<WorkerEvent>,
    pub cancel: Arc<AtomicBool>,
    pub debug: Arc<DebugCtx>,
}

/// Spawn the worker on a dedicated std thread.
pub fn spawn(mut rt: Runtime) -> mpsc::Sender<GenRequest> {
    let (tx, mut rx) = mpsc::channel::<GenRequest>(16);
    std::thread::Builder::new()
        .name("flash-moe-gen".into())
        .spawn(move || {
            while let Some(req) = rx.blocking_recv() {
                handle_request(&mut rt, req);
            }
        })
        .expect("failed to spawn generation thread");
    tx
}

fn handle_request(rt: &mut Runtime, req: GenRequest) {
    let GenRequest { messages, tools, params, reply_tx, cancel, debug } = req;

    let prompt = match template::render_prompt(&rt.tokenizer, &messages, tools.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            debug.log_error("template_render", &e.to_string());
            let _ = reply_tx.blocking_send(WorkerEvent::Error(format!(
                "chat template render failed: {}", e
            )));
            return;
        }
    };
    debug.log_rendered_prompt(&prompt);

    let prompt_ids = match rt.tokenizer.encode(&prompt) {
        Ok(ids) => ids,
        Err(e) => {
            debug.log_error("tokenize", &e.to_string());
            let _ = reply_tx.blocking_send(WorkerEvent::Error(format!("tokenize failed: {}", e)));
            return;
        }
    };
    debug.log_prompt_ids(&prompt_ids);

    let prompt_tokens = prompt_ids.len() as u32;
    let mut parser = ToolCallParser::new();
    let mut last_finish = FinishReason::Length;
    let mut had_tool_call = false;
    let mut completion_tokens: u32 = 0;

    let cooccur = rt.cooccur.clone();
    let cb_tx = reply_tx.clone();
    let cb_cancel = cancel.clone();
    let cb_debug = debug.clone();

    let result = engine::generate_stream(
        &mut rt.model,
        &rt.tokenizer,
        &prompt_ids,
        params,
        &rt.mem_mgr,
        rt.kv_quant_bits,
        rt.speculate,
        cooccur,
        None,
        |event| {
            if cb_cancel.load(Ordering::Relaxed) {
                return StreamControl::Stop;
            }
            match event {
                StreamEvent::TextDelta(s) => {
                    completion_tokens += 1;
                    if std::env::var("FLASH_TRACE_RAW").is_ok() {
                        eprint!("{}", s);
                        use std::io::Write as _;
                        let _ = std::io::stderr().flush();
                    }
                    cb_debug.log_worker_event("raw_delta", &s);
                    let events = parser.push(s);
                    if !forward(&cb_tx, events, &mut had_tool_call) {
                        return StreamControl::Stop;
                    }
                }
                StreamEvent::Done(reason) => {
                    last_finish = reason;
                }
            }
            StreamControl::Continue
        },
    );

    // Flush parser tail (in case generation ended mid-buffer).
    let tail = parser.finish();
    let _ = forward(&reply_tx, tail, &mut had_tool_call);

    match result {
        Ok(_recorder) => {
            let _ = reply_tx.blocking_send(WorkerEvent::Done {
                finish_reason: last_finish,
                had_tool_call,
                prompt_tokens,
                completion_tokens,
            });
        }
        Err(e) => {
            let _ = reply_tx.blocking_send(WorkerEvent::Error(format!("{}", e)));
        }
    }
}

fn forward(
    tx: &mpsc::Sender<WorkerEvent>,
    events: Vec<ParseEvent>,
    had_tool_call: &mut bool,
) -> bool {
    for e in events {
        let msg = match e {
            ParseEvent::Text(s) => {
                let clean = crate::engine::strip_display_specials(&s);
                if clean.is_empty() { continue; }
                WorkerEvent::Text(clean)
            }
            ParseEvent::ToolCall { name, arguments } => {
                *had_tool_call = true;
                WorkerEvent::ToolCall { name, arguments }
            }
        };
        if tx.blocking_send(msg).is_err() {
            return false;
        }
    }
    true
}
