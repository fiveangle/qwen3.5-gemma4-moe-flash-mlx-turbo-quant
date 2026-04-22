//! OpenAI Chat Completions schema types.
//!
//! Focused on what coding harnesses actually send: chat messages, tools, and
//! streaming. Vision (`image_url`) is accepted by the parser but rejected by
//! the handler.

use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<IncomingMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default)]
    pub user: Option<String>,
    // Fields we ignore but must accept without 4xx-ing harnesses:
    #[serde(default, rename = "n")]
    pub _n: Option<u32>,
    #[serde(default)]
    pub _presence_penalty: Option<f32>,
    #[serde(default)]
    pub _frequency_penalty: Option<f32>,
    #[serde(default)]
    pub _logit_bias: Option<serde_json::Value>,
    #[serde(default)]
    pub _seed: Option<u64>,
}

fn default_temperature() -> f32 { 0.7 }
fn default_top_p() -> f32 { 0.9 }

/// Message as received from the client. Keep it permissive — we normalize later.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct IncomingMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    /// Some clients send `null` for assistant messages that only have tool_calls.
    Null(serde_json::Value),
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl {
        #[serde(rename = "image_url")]
        image_url: ImageUrlPart,
    },
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ImageUrlPart {
    pub url: String,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Tool {
    #[serde(rename = "type", default = "default_tool_type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

fn default_tool_type() -> String { "function".to_string() }

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_tool_type")]
    pub tool_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ToolCallFunction {
    pub name: String,
    /// Arguments are a stringified JSON per OpenAI spec.
    #[serde(default)]
    pub arguments: String,
}

// ---------- Responses ----------

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: AssistantMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize, Clone)]
pub struct AssistantMessage {
    pub role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Serialize, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

// Streaming (SSE) types
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub tool_type: Option<&'static str>,
    pub function: ToolCallFunctionDelta,
}

#[derive(Debug, Serialize, Default)]
pub struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// /v1/models
#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelInfo>,
}

/// Extended OpenAI `Model` object. The four required fields (`id`, `object`,
/// `created`, `owned_by`) are spec; everything else is non-standard metadata
/// that some clients read:
///
/// * `context_length` / `max_output_tokens` — OpenRouter / LM Studio / opencode
///   UI surface these if present.
/// * `capabilities` — nested object mirrors OpenRouter's model metadata and is
///   understood by several SDK compat layers. Harmlessly ignored by strict
///   OpenAI clients.
/// * `description` / `architecture` / `quantization` — purely display.
#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,

    /// Practical context window we're comfortable serving on this hardware.
    /// Intentionally lower than the model's trained context — on a 16 GB M4
    /// page-cache eviction degrades decode throughput long before the nominal
    /// limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// Default max output tokens (matches `--default-max-tokens`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ModelCapabilities>,
}

#[derive(Debug, Serialize)]
pub struct ModelCapabilities {
    pub streaming: bool,
    pub tools: bool,
    pub vision: bool,
    pub json_mode: bool,
}

// Error shape
#[derive(Debug, Serialize)]
pub struct ApiError {
    pub error: ApiErrorInner,
}

#[derive(Debug, Serialize)]
pub struct ApiErrorInner {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: &'static str,
}

impl ApiError {
    pub fn new(error_type: &'static str, message: impl Into<String>) -> Self {
        Self { error: ApiErrorInner { message: message.into(), error_type } }
    }
}

/// Reject any `image_url` content parts in the request (vision not supported).
pub fn reject_vision_parts(messages: &[IncomingMessage]) -> Result<(), ApiError> {
    for m in messages {
        if let Some(MessageContent::Parts(parts)) = &m.content {
            for p in parts {
                if let ContentPart::ImageUrl { .. } = p {
                    return Err(ApiError::new(
                        "unsupported_media",
                        "vision input not supported; this server only accepts text messages and tool calls",
                    ));
                }
            }
        }
    }
    Ok(())
}
