use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::config::{self, ModelType, QuantizationConfig, TextModelArgs};
use crate::memory::ExpertMemoryManager;
use crate::model::{self, Model, moe::CooccurrencePredictor};
use crate::tokenizer::QwenTokenizer;

pub struct LoadOptions {
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub warm_experts: Option<PathBuf>,
    pub warm_set: bool,
    pub kv_quant_bits: Option<u8>,
    pub no_speculate: bool,
    pub skip_cooccur: bool,
}

pub struct Runtime {
    pub args: TextModelArgs,
    pub quant: Option<QuantizationConfig>,
    pub tokenizer: QwenTokenizer,
    pub mem_mgr: ExpertMemoryManager,
    pub model: Model,
    pub cooccur: Option<CooccurrencePredictor>,
    pub kv_quant_bits: Option<u8>,
    pub speculate: bool,
    pub cooccur_path: PathBuf,
    pub model_path: PathBuf,
}

pub fn load_runtime(opts: &LoadOptions) -> Result<Runtime> {
    let config_path = opts.model_path.join("config.json");
    let (args, quant) = TextModelArgs::from_config_file(&config_path)?;

    eprintln!("Loading tokenizer from {}...", opts.tokenizer_path.display());
    let tokenizer = QwenTokenizer::from_dir(&opts.tokenizer_path)?;

    let expert_dir = opts.model_path.join("experts");
    eprintln!("Mapping expert files from {}...", expert_dir.display());
    let mut mem_mgr = ExpertMemoryManager::new(&expert_dir, args.num_hidden_layers)?;

    eprintln!("Loading model from {}...", opts.model_path.display());
    let model = model::load_model(&opts.model_path, &args, quant.as_ref())?;

    let warm_path = opts.warm_experts.clone().or_else(|| {
        let auto = opts.model_path.join("warm_experts.json");
        if auto.exists() { Some(auto) } else { None }
    });

    if let Some(wp) = warm_path.filter(|_| opts.warm_set) {
        load_warm_set(&wp, &mut mem_mgr)?;
    }

    let cooccur_path = opts.model_path.join("cooccurrence.bin");
    let cooccur = if !opts.skip_cooccur && cooccur_path.exists() {
        match CooccurrencePredictor::load(&cooccur_path) {
            Ok(p) => {
                eprintln!("Loaded co-occurrence predictor from {}", cooccur_path.display());
                Some(p)
            }
            Err(e) => {
                eprintln!("Warning: failed to load co-occurrence predictor: {}", e);
                None
            }
        }
    } else {
        None
    };

    if let Some(bits) = opts.kv_quant_bits {
        eprintln!("TurboQuant KV cache: {}-bit", bits);
    }

    let speculate = if opts.no_speculate {
        false
    } else if args.model_type() == ModelType::Gemma4 {
        false
    } else {
        true
    };
    if !speculate {
        eprintln!("Speculative prediction: disabled");
    }

    eprintln!("Engine ready.\n");

    Ok(Runtime {
        args,
        quant,
        tokenizer,
        mem_mgr,
        model,
        cooccur,
        kv_quant_bits: opts.kv_quant_bits,
        speculate,
        cooccur_path,
        model_path: opts.model_path.clone(),
    })
}

fn load_warm_set(path: &Path, mem_mgr: &mut ExpertMemoryManager) -> Result<()> {
    eprintln!("Prefetching warm set from {}...", path.display());
    let warm: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let experts: Vec<(u32, u32)> = warm["experts"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("warm set JSON missing 'experts' array"))?
        .iter()
        .map(|pair| {
            let arr = pair.as_array().unwrap();
            (arr[0].as_u64().unwrap() as u32, arr[1].as_u64().unwrap() as u32)
        })
        .collect();

    let advised = mem_mgr.mlock_warm_set(&experts);
    mem_mgr.set_warm_set(&experts);
    eprintln!(
        "Warm set: {} experts, prefetched {:.1} GB",
        experts.len(),
        advised as f64 / 1e9
    );
    Ok(())
}

#[allow(dead_code)]
pub fn is_gemma4(args: &TextModelArgs) -> bool {
    args.model_type() == ModelType::Gemma4
}

// Re-export for convenience
pub use config::ModelType as _ModelType;
