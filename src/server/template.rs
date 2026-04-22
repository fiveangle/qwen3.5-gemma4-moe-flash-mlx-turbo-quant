//! Translate OpenAI messages + tools into the JSON context the Gemma 4 chat
//! template expects. The template already understands `tools`, `tool_calls`,
//! and `role:"tool"` with `tool_call_id`; we just shape the JSON correctly.

use anyhow::Result;
use serde_json::{json, Value};

use super::openai::{ContentPart, IncomingMessage, MessageContent, Tool};
use crate::tokenizer::QwenTokenizer;

/// Build the context dict and render the chat template.
/// Produces the model-ready prompt string (with `<start_of_turn>model` suffix).
pub fn render_prompt(
    tokenizer: &QwenTokenizer,
    messages: &[IncomingMessage],
    tools: Option<&[Tool]>,
) -> Result<String> {
    let messages_json: Vec<Value> = messages.iter().map(normalize_message).collect();
    let mut ctx = serde_json::Map::new();
    ctx.insert("messages".into(), Value::Array(messages_json));
    if let Some(tools) = tools {
        let tools_json: Vec<Value> = tools.iter().map(|t| {
            json!({
                "type": t.tool_type,
                "function": {
                    "name": t.function.name,
                    "description": t.function.description.clone().unwrap_or_default(),
                    "parameters": t.function.parameters.clone().unwrap_or_else(|| json!({})),
                }
            })
        }).collect();
        ctx.insert("tools".into(), Value::Array(tools_json));
    }
    tokenizer.apply_chat_template_json(Value::Object(ctx))
}

fn normalize_message(msg: &IncomingMessage) -> Value {
    let content = match &msg.content {
        Some(MessageContent::Text(s)) => Value::String(s.clone()),
        Some(MessageContent::Parts(parts)) => {
            // Only text parts should survive; image parts are rejected earlier.
            let text: String = parts.iter().filter_map(|p| match p {
                ContentPart::Text { text } => Some(text.clone()),
                ContentPart::ImageUrl { .. } => None,
            }).collect::<Vec<_>>().join("\n");
            Value::String(text)
        }
        Some(MessageContent::Null(_)) | None => Value::String(String::new()),
    };

    let mut out = serde_json::Map::new();
    out.insert("role".into(), Value::String(msg.role.clone()));
    out.insert("content".into(), content);

    // Assistant messages carrying tool_calls: convert OpenAI stringified
    // arguments (a JSON string) into a parsed object, which is what the Gemma
    // template expects when it iterates `function['arguments'] | items`.
    if let Some(tool_calls) = &msg.tool_calls {
        let calls: Vec<Value> = tool_calls.iter().map(|tc| {
            let args = parse_arguments(&tc.function.arguments);
            json!({
                "id": tc.id,
                "type": tc.tool_type,
                "function": {
                    "name": tc.function.name,
                    "arguments": args,
                }
            })
        }).collect();
        out.insert("tool_calls".into(), Value::Array(calls));
    }

    if let Some(id) = &msg.tool_call_id {
        out.insert("tool_call_id".into(), Value::String(id.clone()));
    }

    if let Some(name) = &msg.name {
        out.insert("name".into(), Value::String(name.clone()));
    }

    Value::Object(out)
}

fn parse_arguments(s: &str) -> Value {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Value::Object(serde_json::Map::new());
    }
    serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(s.to_string()))
}
