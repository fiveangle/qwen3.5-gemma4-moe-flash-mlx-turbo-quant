mod cache;
mod config;
mod engine;
mod ffi;
mod memory;
mod model;
mod perf;
mod runtime;
mod server;
mod splitter;
mod tokenizer;

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "flash-moe")]
#[command(about = "All-Rust UMA-native sparse MoE inference on Apple Silicon")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Split original model into resident weights + per-layer expert files
    Split {
        #[arg(long)]
        model_path: PathBuf,
        #[arg(long)]
        output_path: PathBuf,
        /// Expert file format (only "ecb" is supported)
        #[arg(long, default_value = "ecb")]
        format: String,
    },
    /// Run as an OpenAI-compatible HTTP server
    Serve {
        #[arg(long, default_value = "./split_gemma4")]
        model_path: PathBuf,
        #[arg(long, default_value = "./split_gemma4")]
        tokenizer_path: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 1024)]
        default_max_tokens: usize,
        /// Model ID advertised at /v1/models (default: "flash-moe")
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long)]
        warm_experts: Option<PathBuf>,
        #[arg(long, default_value = "3")]
        kv_quant_bits: Option<u8>,
        #[arg(long)]
        no_kv_quant: bool,
        #[arg(long)]
        no_speculate: bool,
        #[arg(long)]
        warm_set: bool,
    },
    /// Generate text from a prompt
    Generate {
        #[arg(long, default_value = "./split_gemma4")]
        model_path: PathBuf,
        #[arg(long, default_value = "./split_gemma4")]
        tokenizer_path: PathBuf,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long)]
        warm_experts: Option<PathBuf>,
        /// TurboQuant KV cache quantization bits (2, 3, or 4). Default: 3.
        #[arg(long, default_value = "3")]
        kv_quant_bits: Option<u8>,
        /// Disable TurboQuant KV cache quantization (use plain bf16).
        #[arg(long)]
        no_kv_quant: bool,
        /// Disable speculative prefetch for next-layer predicted experts.
        #[arg(long)]
        no_speculate: bool,
        /// Load warm set at startup (preads frequent experts into page cache).
        #[arg(long)]
        warm_set: bool,
        /// Calibrate co-occurrence predictor using N tokens, save to model dir.
        #[arg(long)]
        calibrate: Option<usize>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Split {
            model_path,
            output_path,
            format,
        } => {
            eprintln!("Splitting model: {} → {} (format: {})", model_path.display(), output_path.display(), format);
            splitter::split_model(&model_path, &output_path, &format)?;
            eprintln!("Done.");
        }

        Command::Generate {
            model_path,
            tokenizer_path,
            prompt,
            max_tokens,
            temperature,
            top_p,
            warm_experts,
            kv_quant_bits,
            no_kv_quant,
            no_speculate,
            warm_set,
            calibrate,
        } => {
            let kv_quant_bits = if no_kv_quant { None } else { kv_quant_bits };

            let mut rt = runtime::load_runtime(&runtime::LoadOptions {
                model_path: model_path.clone(),
                tokenizer_path: tokenizer_path.clone(),
                warm_experts,
                warm_set,
                kv_quant_bits,
                no_speculate: no_speculate || calibrate.is_some(),
                skip_cooccur: calibrate.is_some(),
            })?;

            // Apply chat template to the prompt
            let is_gemma4 = rt.args.model_type() == config::ModelType::Gemma4;
            let chat_prompt = rt
                .tokenizer
                .apply_chat_template(&[tokenizer::ChatMessage {
                    role: "user".to_string(),
                    content: prompt.clone(),
                }])
                .unwrap_or_else(|_| {
                    if is_gemma4 {
                        format!("<bos><|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", prompt)
                    } else {
                        format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", prompt)
                    }
                });

            let recorder = calibrate.map(|_| {
                let num_experts = rt.args.num_experts;
                eprintln!("Calibration mode: recording routing decisions");
                model::moe::CalibrationRecorder::new(rt.args.num_hidden_layers, num_experts)
            });

            let max_tokens = calibrate.unwrap_or(max_tokens);
            let input_ids = rt.tokenizer.encode(&chat_prompt)?;

            let stdout_cb = engine::StdoutStreamer::new();
            let recorder = engine::generate_stream(
                &mut rt.model,
                &rt.tokenizer,
                &input_ids,
                engine::SamplingParams { max_tokens, temperature, top_p },
                &rt.mem_mgr,
                rt.kv_quant_bits,
                rt.speculate,
                rt.cooccur,
                recorder,
                stdout_cb.as_callback(),
            )?;

            if let Some(recorder) = recorder {
                let predictor = recorder.build_predictor(12);
                predictor.save(&rt.cooccur_path)?;
                eprintln!("Saved co-occurrence predictor to {}", rt.cooccur_path.display());
            }
        }

        Command::Serve {
            model_path,
            tokenizer_path,
            host,
            port,
            default_max_tokens,
            model_id,
            warm_experts,
            kv_quant_bits,
            no_kv_quant,
            no_speculate,
            warm_set,
        } => {
            let kv_quant_bits = if no_kv_quant { None } else { kv_quant_bits };
            let rt = runtime::load_runtime(&runtime::LoadOptions {
                model_path,
                tokenizer_path,
                warm_experts,
                warm_set,
                kv_quant_bits,
                no_speculate,
                skip_cooccur: false,
            })?;

            server::run(rt, server::ServeOptions {
                host,
                port,
                default_max_tokens,
                model_id,
            })?;
        }
    }

    Ok(())
}
