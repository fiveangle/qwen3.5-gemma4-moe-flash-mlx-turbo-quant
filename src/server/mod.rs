//! OpenAI-compatible HTTP server.

mod debug;
mod openai;
mod template;
mod tool_parser;
mod worker;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures::stream::Stream;
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;

use debug::DebugCtx;

use crate::config::ModelType;
use crate::engine::{FinishReason, SamplingParams};
use crate::runtime::Runtime;
use openai::*;
use worker::{GenRequest, WorkerEvent};

const DEFAULT_MODEL_ID: &str = "flash-moe";

/// Advertised context limit. Gemma 4's nominal trained context is 128K and
/// Qwen 3.5 is 256K, but on a 16 GB M4 page-cache eviction destroys decode
/// throughput well before those limits (empirically >~16K tokens). We
/// advertise a conservative practical ceiling; clients that know better can
/// still send larger prompts — we won't reject them, they'll just be slow.
const PRACTICAL_CONTEXT_GEMMA4: u32 = 16_384;
const PRACTICAL_CONTEXT_QWEN: u32 = 16_384;

/// Snapshot of model metadata captured at server startup (so `/v1/models` can
/// describe the model without cross-thread access to `Runtime`, which is
/// owned by the generation worker).
#[derive(Clone)]
struct ModelMeta {
    architecture: &'static str,
    quantization: String,
    context_length: u32,
    description: String,
}

#[derive(Clone)]
struct AppState {
    tx: mpsc::Sender<GenRequest>,
    model_id: String,
    default_max_tokens: usize,
    meta: ModelMeta,
}

pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub default_max_tokens: usize,
    pub model_id: Option<String>,
}

pub fn run(rt: Runtime, opts: ServeOptions) -> Result<()> {
    let model_id = opts.model_id.unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    let meta = snapshot_meta(&rt);
    let tx = worker::spawn(rt);
    let state = AppState {
        tx,
        model_id,
        default_max_tokens: opts.default_max_tokens,
        meta,
    };

    let app = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/health", get(health))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", opts.host, opts.port).parse()?;

    let tokio_rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    tokio_rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("flash-moe server listening on http://{}", addr);
        axum::serve(listener, app).await?;
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

async fn health() -> &'static str { "ok" }

async fn list_models(State(state): State<AppState>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: vec![ModelInfo {
            id: state.model_id.clone(),
            object: "model",
            created: now_secs(),
            owned_by: "flash-moe",
            description: Some(state.meta.description.clone()),
            architecture: Some(state.meta.architecture.to_string()),
            quantization: Some(state.meta.quantization.clone()),
            context_length: Some(state.meta.context_length),
            // Advertised output ceiling — half the context, leaving room for
            // an 8K prompt. Distinct from `--default-max-tokens`, which is
            // only the fallback when a client omits `max_tokens` on a
            // request. Clients may still request more; the real cap is KV
            // cache pressure, not a hard server limit.
            max_output_tokens: Some((state.meta.context_length / 2).max(2048)),
            capabilities: Some(ModelCapabilities {
                streaming: true,
                tools: true,
                vision: false,
                json_mode: false,
            }),
        }],
    })
}

/// Build the advertised model metadata from the loaded `Runtime`. Called once
/// at server startup, before the worker takes ownership of `Runtime`.
fn snapshot_meta(rt: &Runtime) -> ModelMeta {
    let (architecture, base_desc, ctx) = match rt.args.model_type() {
        ModelType::Gemma4 => (
            "gemma4",
            "Gemma 4 26B-A4B (30 layers, 128 experts, top_k=8)",
            PRACTICAL_CONTEXT_GEMMA4,
        ),
        ModelType::Qwen => (
            "qwen3_5_moe",
            "Qwen 3.5 35B-A3B (40 layers, 256 experts, top_k=8)",
            PRACTICAL_CONTEXT_QWEN,
        ),
    };

    // Build a human-readable quantization descriptor. If per-component
    // overrides exist (Unsloth UD) we report the mix; otherwise uniform bits.
    let quantization = match rt.quant.as_ref() {
        Some(q) if !q.overrides.is_empty() => format!(
            "UD mixed-precision (base {}-bit, group {})",
            q.bits, q.group_size
        ),
        Some(q) => format!("{}-bit (group {})", q.bits, q.group_size),
        None => "bf16".to_string(),
    };

    let kv_note = rt.kv_quant_bits
        .map(|b| format!(", {}-bit TurboQuant KV cache", b))
        .unwrap_or_default();

    let description = format!("{} · {}{}", base_desc, quantization, kv_note);

    ModelMeta { architecture, quantization, context_length: ctx, description }
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Per-request id hint; doubles as YOLO-filename suffix.
    let req_id: String = uuid::Uuid::new_v4().simple().to_string().chars().take(8).collect();
    let dbg = Arc::new(DebugCtx::from_env(&req_id));

    // YOLO: dump the full raw request before any parsing so we capture bytes
    // exactly as the client sent them (headers included for harness diagnosis).
    if dbg.yolo() {
        let hdrs: String = headers.iter()
            .filter(|(k, _)| {
                // Redact authorization-ish headers — still useful to know they
                // existed, but don't dump tokens to disk.
                let n = k.as_str().to_ascii_lowercase();
                !(n == "authorization" || n == "proxy-authorization" || n == "cookie")
            })
            .map(|(k, v)| format!("{}: {}", k, v.to_str().unwrap_or("<non-utf8>")))
            .collect::<Vec<_>>()
            .join("\n");
        dbg.log_raw_request("POST", "/v1/chat/completions", &hdrs, &body);
    }

    // Parse the JSON body ourselves so bad JSON still gets logged above.
    let req: ChatCompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            dbg.log_error("json_parse", &e.to_string());
            return (
                StatusCode::BAD_REQUEST,
                Json(ApiError::new("invalid_request", format!("invalid JSON body: {}", e))),
            ).into_response();
        }
    };

    if let Err(e) = reject_vision_parts(&req.messages) {
        dbg.log_error("vision_rejected", &e.error.message);
        return (StatusCode::BAD_REQUEST, Json(e)).into_response();
    }

    let max_tokens = req.max_tokens.unwrap_or(state.default_max_tokens);
    let params = SamplingParams {
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
    };
    let stream = req.stream;
    let model_id = state.model_id.clone();

    let (reply_tx, reply_rx) = mpsc::channel::<WorkerEvent>(64);
    let cancel = Arc::new(AtomicBool::new(false));

    let gen_req = GenRequest {
        messages: req.messages,
        tools: req.tools,
        params,
        reply_tx,
        cancel: cancel.clone(),
        debug: dbg.clone(),
    };

    if state.tx.send(gen_req).await.is_err() {
        dbg.log_error("dispatch", "generation worker is not running");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ApiError::new("worker_unavailable", "generation worker is not running")),
        ).into_response();
    }

    if stream {
        stream_response(reply_rx, model_id, cancel, dbg).into_response()
    } else {
        collect_response(reply_rx, model_id, dbg).await.into_response()
    }
}

// ---------------- Non-streaming path ----------------

async fn collect_response(
    mut rx: mpsc::Receiver<WorkerEvent>,
    model_id: String,
    dbg: Arc<DebugCtx>,
) -> Response {
    let mut text_buf = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut had_tool_call = false;
    let mut usage = Usage::default();

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Text(s) => {
                dbg.log_worker_event("text", &s);
                text_buf.push_str(&s);
            }
            WorkerEvent::ToolCall { name, arguments } => {
                dbg.log_worker_event("tool_call", &format!("{}({})", name, arguments));
                tool_calls.push(ToolCall {
                    id: format!("call_{}", uuid::Uuid::new_v4().simple()),
                    tool_type: "function".into(),
                    function: ToolCallFunction { name, arguments },
                });
            }
            WorkerEvent::Done { finish_reason: fr, had_tool_call: htc, prompt_tokens, completion_tokens } => {
                had_tool_call = htc;
                usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                };
                finish_reason = match (fr, htc) {
                    (_, true) => "tool_calls".into(),
                    (FinishReason::Length, _) => "length".into(),
                    (FinishReason::Stop, _) => "stop".into(),
                };
                dbg.log_completion(&finish_reason, had_tool_call, prompt_tokens, completion_tokens, text_buf.len());
            }
            WorkerEvent::Error(e) => {
                dbg.log_error("generation", &e);
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ApiError::new("generation_error", e)),
                ).into_response();
            }
        }
    }

    let message = AssistantMessage {
        role: "assistant",
        content: if text_buf.is_empty() && had_tool_call { None } else { Some(text_buf) },
        tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
    };

    let resp = ChatCompletionResponse {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        object: "chat.completion",
        created: now_secs(),
        model: model_id,
        choices: vec![Choice { index: 0, message, finish_reason }],
        usage,
    };
    let body = serde_json::to_string(&resp).unwrap_or_default();
    dbg.log_final_response(&body);
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body,
    ).into_response()
}

// ---------------- Streaming (SSE) path ----------------

fn stream_response(
    rx: mpsc::Receiver<WorkerEvent>,
    model_id: String,
    cancel: Arc<AtomicBool>,
    dbg: Arc<DebugCtx>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let stream = build_sse_stream(rx, model_id, completion_id, cancel, dbg);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(15)))
}

fn build_sse_stream(
    mut rx: mpsc::Receiver<WorkerEvent>,
    model_id: String,
    completion_id: String,
    cancel: Arc<AtomicBool>,
    dbg: Arc<DebugCtx>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        // Helper: serialize + log + yield a single SSE data frame.
        macro_rules! emit {
            ($data:expr) => {{
                let s: String = $data;
                dbg.log_sse_out(&s);
                yield Ok(Event::default().data(s));
            }};
        }

        // Role delta first (many clients require it)
        {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created: now_secs(),
                model: model_id.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: Delta { role: Some("assistant"), ..Default::default() },
                    finish_reason: None,
                }],
            };
            emit!(serde_json::to_string(&chunk).unwrap());
        }

        let mut tool_idx: u32 = 0;
        let mut finish_reason: Option<String> = None;
        let mut had_tool_call = false;
        let mut text_chars: usize = 0;
        let mut prompt_tokens_final: u32 = 0;
        let mut completion_tokens_final: u32 = 0;

        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Text(s) => {
                    dbg.log_worker_event("text", &s);
                    text_chars += s.len();
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created: now_secs(),
                        model: model_id.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta { content: Some(s), ..Default::default() },
                            finish_reason: None,
                        }],
                    };
                    emit!(serde_json::to_string(&chunk).unwrap());
                }
                WorkerEvent::ToolCall { name, arguments } => {
                    dbg.log_worker_event("tool_call", &format!("{}({})", name, arguments));
                    had_tool_call = true;
                    let id = format!("call_{}", uuid::Uuid::new_v4().simple());
                    // Emit a single delta carrying the whole tool call (we have
                    // the full arguments string by the time we get here).
                    let delta = Delta {
                        tool_calls: Some(vec![ToolCallDelta {
                            index: tool_idx,
                            id: Some(id),
                            tool_type: Some("function"),
                            function: ToolCallFunctionDelta {
                                name: Some(name),
                                arguments: Some(arguments),
                            },
                        }]),
                        ..Default::default()
                    };
                    tool_idx += 1;
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created: now_secs(),
                        model: model_id.clone(),
                        choices: vec![ChunkChoice { index: 0, delta, finish_reason: None }],
                    };
                    emit!(serde_json::to_string(&chunk).unwrap());
                }
                WorkerEvent::Done { finish_reason: fr, had_tool_call: htc, prompt_tokens, completion_tokens } => {
                    had_tool_call = had_tool_call || htc;
                    prompt_tokens_final = prompt_tokens;
                    completion_tokens_final = completion_tokens;
                    finish_reason = Some(match (fr, had_tool_call) {
                        (_, true) => "tool_calls".into(),
                        (FinishReason::Length, _) => "length".into(),
                        (FinishReason::Stop, _) => "stop".into(),
                    });
                }
                WorkerEvent::Error(e) => {
                    dbg.log_error("generation", &e);
                    let err_chunk = ApiError::new("generation_error", e);
                    emit!(serde_json::to_string(&err_chunk).unwrap());
                    break;
                }
            }
        }

        // Final chunk with finish_reason
        let fr_str = finish_reason.unwrap_or_else(|| "stop".into());
        dbg.log_completion(&fr_str, had_tool_call, prompt_tokens_final, completion_tokens_final, text_chars);
        let chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created: now_secs(),
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(fr_str),
            }],
        };
        emit!(serde_json::to_string(&chunk).unwrap());
        emit!("[DONE]".to_string());

        // If the SSE stream is dropped (client disconnect), signal cancel.
        // Reaching this point normally means we're already done, so this is a no-op.
        cancel.store(true, Ordering::Relaxed);
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
