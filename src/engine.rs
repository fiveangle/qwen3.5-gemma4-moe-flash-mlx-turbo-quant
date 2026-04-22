use std::cell::RefCell;
use std::io::Write;
use std::time::Instant;

use mlx_rs::error::Exception;
use mlx_rs::Array;

use crate::memory::ExpertMemoryManager;
use crate::model::Model;
use crate::model::moe::{TransitionProfiler, CooccurrencePredictor, CalibrationRecorder, RouterWeightsRef};
use crate::model::MoeVariant;
use crate::perf::PerfStats;
use crate::tokenizer::QwenTokenizer;

#[derive(Clone, Copy, Debug)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum FinishReason {
    Stop,
    Length,
}

pub enum StreamEvent<'a> {
    /// New text chunk produced since the last event. May occasionally be empty
    /// when a token completes a multi-byte UTF-8 boundary started earlier.
    TextDelta(&'a str),
    /// Generation finished.
    Done(FinishReason),
}

pub enum StreamControl {
    Continue,
    Stop,
}

/// Streaming generation. Emits text deltas via `on_event`. Returns the calibration
/// recorder if one was passed in (so the caller can save co-occurrence stats).
pub fn generate_stream(
    model: &mut Model,
    tokenizer: &QwenTokenizer,
    prompt_ids: &[u32],
    params: SamplingParams,
    mem: &ExpertMemoryManager,
    kv_quant_bits: Option<u8>,
    speculate: bool,
    cooccur: Option<CooccurrencePredictor>,
    recorder: Option<CalibrationRecorder>,
    mut on_event: impl FnMut(StreamEvent) -> StreamControl,
) -> anyhow::Result<Option<CalibrationRecorder>> {
    let perf = PerfStats::new();
    let num_layers = model.model.layers.len();
    let mut tp_inner = TransitionProfiler::new(num_layers);
    tp_inner.cooccur = cooccur;
    tp_inner.recorder = recorder;

    // Populate Level B router weights from Gemma4 layers (pre-convert to f32 for CPU)
    for layer in &model.model.layers {
        if let MoeVariant::Gemma4(ref moe) = layer.mlp {
            let rs_f32 = moe.router_scale.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            mlx_rs::transforms::eval(std::iter::once(&rs_f32)).unwrap();
            let rs_data: &[f32] = rs_f32.as_slice();

            let w_data: &[u32] = moe.router_proj.weight.as_slice();
            let s_f32 = moe.router_proj.scales.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            let b_f32 = moe.router_proj.biases.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            mlx_rs::transforms::eval([&s_f32, &b_f32]).unwrap();
            let s_data: &[f32] = s_f32.as_slice();
            let b_data: &[f32] = b_f32.as_slice();

            let hidden_size = rs_data.len();
            let num_experts = moe.router_proj.weight.dim(0) as usize;

            tp_inner.router_weights.push(RouterWeightsRef {
                router_scale_f32: rs_data.to_vec(),
                proj_weight_u32: w_data.to_vec(),
                proj_scales_f32: s_data.to_vec(),
                proj_biases_f32: b_data.to_vec(),
                num_experts,
                hidden_size,
                group_size: moe.group_size as usize,
                root_size: moe.root_size,
                rms_norm_eps: moe.rms_norm_eps,
            });
        }
    }
    if !tp_inner.router_weights.is_empty() {
        eprintln!("Level B prediction (CPU): {} layers", tp_inner.router_weights.len());
    }

    let tp = RefCell::new(tp_inner);
    let mut cache = model.make_cache(kv_quant_bits);

    // Prefill — chunked to keep per-layer attention score tensors
    // (`[1, heads, chunk, cache_offset + chunk]` at fp32) under Metal's
    // per-buffer cap (~20 GB on M4). A single-shot forward on a ~26K token
    // prompt materializes an 8 × N × N × 4 bytes = ~22 GB tensor per layer and
    // OOMs. Chunk size of 2048 keeps each pass well under the limit for any
    // reasonable context length. The KV cache (`cache.offset`) carries state
    // across chunks; RoPE, causal masks, and cache appends all respect it.
    eprintln!("Prefilling {} tokens...", prompt_ids.len());
    let t0 = Instant::now();
    let prefill_chunk_env: usize = std::env::var("FLASH_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let prefill_chunk: usize = prefill_chunk_env;
    let mut logits_opt: Option<Array> = None;
    let mut processed: usize = 0;
    for chunk in prompt_ids.chunks(prefill_chunk) {
        let input = Array::from_slice(
            &chunk.iter().map(|&x| x as i32).collect::<Vec<_>>(),
            &[1, chunk.len() as i32],
        );
        let chunk_logits = model.forward(&input, &mut cache, mem, &perf, false, None)?;
        mlx_rs::transforms::eval(std::iter::once(&chunk_logits))?;
        logits_opt = Some(chunk_logits);
        processed += chunk.len();
        if prompt_ids.len() > prefill_chunk {
            eprintln!("  Prefilled {}/{} tokens", processed, prompt_ids.len());
        }
    }
    let logits = logits_opt.ok_or_else(|| anyhow::anyhow!("empty prompt"))?;
    let prefill_time = t0.elapsed();
    eprintln!(
        "Prefill: {:.2}s ({:.1} tok/s)",
        prefill_time.as_secs_f64(),
        prompt_ids.len() as f64 / prefill_time.as_secs_f64()
    );

    // Sample first token
    let seq_len = logits.dim(1);
    let last_idx = Array::from_slice(&[seq_len - 1], &[1]);
    let last_logits = mlx_rs::ops::indexing::take_axis(&logits, &last_idx, 1)?;
    let last_logits = mlx_rs::ops::squeeze_axes(&last_logits, &[1])?;
    let mut next_token = sample(&last_logits, params.temperature, params.top_p)?;
    mlx_rs::transforms::eval(std::iter::once(&next_token))?;

    let mut generated: Vec<u32> = vec![next_token.item::<i32>() as u32];

    // Emit first-token delta
    let mut prev_text_len = 0usize;
    let full_text = tokenizer.decode_full(&generated)?;
    if !full_text.is_empty() {
        if let StreamControl::Stop = on_event(StreamEvent::TextDelta(&full_text[prev_text_len..])) {
            let _ = on_event(StreamEvent::Done(FinishReason::Stop));
            return Ok(tp.into_inner().recorder);
        }
        prev_text_len = full_text.len();
    }

    // Check for immediate EOS after first token
    if tokenizer.is_eos(*generated.last().unwrap()) {
        generated.pop();
        let _ = on_event(StreamEvent::Done(FinishReason::Stop));
        return Ok(tp.into_inner().recorder);
    }

    perf.reset();
    mem.reset_cache_stats();
    let t_start = Instant::now();
    let mut t_interval = Instant::now();
    let mut tokens_generated = 0usize;
    let mut finish = FinishReason::Length;

    for _ in 1..params.max_tokens {
        let tok_id = *generated.last().unwrap();
        if tokenizer.is_eos(tok_id) {
            generated.pop();
            finish = FinishReason::Stop;
            break;
        }

        let input = Array::from_slice(&[tok_id as i32], &[1, 1]);
        let logits = model.forward(&input, &mut cache, mem, &perf, speculate, Some(&tp))?;
        let logits = mlx_rs::ops::squeeze_axes(&logits, &[1])?;
        next_token = sample(&logits, params.temperature, params.top_p)?;
        mlx_rs::transforms::eval(std::iter::once(&next_token))?;

        tp.borrow_mut().end_token();

        let new_tok = next_token.item::<i32>() as u32;
        generated.push(new_tok);
        tokens_generated += 1;

        let full_text = tokenizer.decode_full(&generated)?;
        if full_text.len() > prev_text_len {
            let delta = &full_text[prev_text_len..];
            let control = on_event(StreamEvent::TextDelta(delta));
            prev_text_len = full_text.len();
            if matches!(control, StreamControl::Stop) {
                finish = FinishReason::Stop;
                break;
            }
        }

        if tokens_generated % 10 == 0 {
            let elapsed = t_start.elapsed().as_secs_f64();
            let interval_elapsed = t_interval.elapsed().as_secs_f64();
            let interval_rate = 10.0 / interval_elapsed;
            eprint!(
                "\r  {} tokens, {:.1} tok/s (last 10: {:.1} tok/s)",
                tokens_generated,
                tokens_generated as f64 / elapsed,
                interval_rate,
            );
            std::io::stderr().flush().ok();
            t_interval = Instant::now();
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    eprintln!(
        "\nGeneration: {} tokens in {:.2}s ({:.1} tok/s)",
        tokens_generated, elapsed,
        tokens_generated as f64 / elapsed
    );

    let (hits, misses, rate) = mem.take_hit_stats();
    if hits + misses > 0 {
        eprintln!(
            "Warm set hit rate: {:.1}% ({}/{} expert loads)",
            rate * 100.0, hits, hits + misses
        );
    }

    let (ch, cm, cr) = mem.take_cache_stats();
    if ch + cm > 0 {
        eprintln!(
            "Expert cache hit rate: {:.1}% ({}/{} lookups, cache size {})",
            cr * 100.0, ch, ch + cm,
            mem.cache_size(),
        );
    }

    perf.report(tokens_generated);
    tp.borrow().report();

    let _ = on_event(StreamEvent::Done(finish));

    Ok(tp.into_inner().recorder)
}

/// Helper to print streaming text to stdout (used by the CLI generate command).
/// Holds a line-flushed stdout handle across invocations.
pub struct StdoutStreamer;

impl StdoutStreamer {
    pub fn new() -> Self { Self }

    pub fn as_callback(self) -> impl FnMut(StreamEvent) -> StreamControl {
        let mut stdout = std::io::stdout();
        move |event: StreamEvent| {
            match event {
                StreamEvent::TextDelta(s) => {
                    print!("{}", strip_display_specials(s));
                    stdout.flush().ok();
                }
                StreamEvent::Done(_) => {
                    println!();
                }
            }
            StreamControl::Continue
        }
    }
}

/// Remove special-token markers that leak into the streamed text when the
/// tokenizer is asked to keep them. Safe for display output; do NOT use this
/// before tool-call parsing — it strips `<|tool_call>` too.
///
/// Also drops whole `<|channel>...<channel|>` thinking blocks, which the
/// model sometimes emits and which clients shouldn't see.
pub fn strip_display_specials(s: &str) -> String {
    let mut out = strip_block(s, "<|channel>", "<channel|>");
    // Tool-response blocks that leak into the assistant's stream (shouldn't
    // happen, but defense in depth).
    out = strip_block(&out, "<|tool_response>", "<tool_response|>");

    const NOISE: &[&str] = &[
        "<bos>", "<eos>", "<pad>",
        "<|turn>", "<turn|>",
        "<|tool>", "<tool|>",
        "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>",
        "<|channel>", "<channel|>",
    ];
    for m in NOISE {
        if out.contains(m) {
            out = out.replace(m, "");
        }
    }
    out
}

fn strip_block(s: &str, open: &str, close: &str) -> String {
    if !s.contains(open) { return s.to_string(); }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    loop {
        match rest.find(open) {
            Some(i) => {
                out.push_str(&rest[..i]);
                let after = &rest[i + open.len()..];
                match after.find(close) {
                    Some(j) => { rest = &after[j + close.len()..]; }
                    None => { /* unterminated — drop remainder */ rest = ""; break; }
                }
            }
            None => { out.push_str(rest); break; }
        }
    }
    out
}

fn sample(logits: &Array, temperature: f32, top_p: f32) -> Result<Array, Exception> {
    if temperature == 0.0 {
        return mlx_rs::ops::indexing::argmax_axis(logits, -1, None);
    }

    let logits = logits / temperature;

    let logits = if top_p < 1.0 {
        let neg_logits = -&logits;
        let sorted_indices = mlx_rs::ops::argsort_axis(&neg_logits, -1)?;
        let sorted_logits = mlx_rs::ops::indexing::take_along_axis(&logits, &sorted_indices, Some(-1))?;
        let probs = mlx_rs::ops::softmax_axis(&sorted_logits, -1, None)?;
        let cumulative = mlx_rs::ops::cumsum(&probs, Some(-1), None, None)?;
        let diff = &cumulative - &probs;
        let threshold = Array::from_f32(top_p);
        let mask = diff.gt(&threshold)?;
        let neg_inf = Array::from_f32(f32::NEG_INFINITY);
        let filtered = mlx_rs::ops::r#where(&mask, &neg_inf, &sorted_logits)?;
        let inv_indices = mlx_rs::ops::argsort_axis(&sorted_indices, -1)?;
        mlx_rs::ops::indexing::take_along_axis(&filtered, &inv_indices, Some(-1))?
    } else {
        logits
    };

    let probs = mlx_rs::ops::softmax_axis(&logits, -1, None)?;
    let log_probs = mlx_rs::ops::log(&(&probs + 1e-10f32))?;
    mlx_rs::random::categorical(&log_probs, Some(-1), None::<mlx_rs::random::ShapeOrCount>, None::<&Array>)
}
