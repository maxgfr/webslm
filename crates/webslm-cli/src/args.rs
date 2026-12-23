//! Command-line arguments.

use clap::{Args, Parser, Subcommand};
use serde_json::{Map, Value};
use webslm_core::WeightFormat;
use webslm_models::eviction::MIN_KV_BUDGET;
use webslm_models::{Activations, AdapterMode, KvCacheOptions, KvDtype, KvEviction, Speculative};

/// Run small language models from Hugging Face checkpoints, on the CPU or
/// the GPU.
#[derive(Debug, Parser)]
#[command(name = "webslm", version)]
pub struct Cli {
    /// CPU threads (default: the available cores, capped by the cgroup CPU
    /// quota in a container).
    #[arg(long, global = true, env = "WEBSLM_THREADS", value_name = "N")]
    pub threads: Option<usize>,

    #[command(subcommand)]
    pub command: Command,
}

/// Subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Search Hugging Face for models webslm can run.
    Search(SearchArgs),
    /// Download a model into the cache.
    Pull(PullArgs),
    /// List cached models.
    #[command(alias = "list")]
    Ls,
    /// Remove a model from the cache.
    Rm(RmArgs),
    /// Show a model's configuration, size and whether webslm supports it,
    /// and the CPU and GPU webslm can run on.
    Info(InfoArgs),
    /// Answer one prompt, streaming the text to stdout.
    Run(RunArgs),
    /// Generate an image from a prompt with a text-to-image model (a
    /// diffusers pipeline such as IDKiro/sdxs-512-dreamshaper) and write it
    /// as PNG.
    Image(ImageArgs),
    /// Chat interactively (/reset clears the history, /exit quits).
    Chat(ChatArgs),
    /// Serve models over an OpenAI-compatible HTTP API.
    Serve(ServeArgs),
    /// Measure prefill and decode speed on a fixed prompt (JSON output).
    Bench(BenchArgs),
    /// Whether a model fits this machine: memory per weight format on the
    /// CPU and the GPU, decode speed from the measured memory bandwidth,
    /// and what `--quant auto` and `--device auto` pick. Reads only
    /// config.json and the safetensors headers.
    Fit(FitArgs),
    /// Write a checkpoint whose matrices are stored in Q8_0 (an I8 values
    /// tensor and an F16 scales tensor each), which downloads at Q8_0 size
    /// and loads without being quantized again; from a repository, a
    /// directory or a GGUF file.
    Export(ExportArgs),
    /// Embed texts with an encoder (BERT, ModernBERT, model2vec), printing
    /// JSON: one vector per text, pooled and normalized as the model's
    /// sentence-transformers settings say.
    Embed(EmbedArgs),
    /// Transcribe (or translate into English) speech with a Whisper model:
    /// WAV files natively, other formats through ffmpeg. Prints the text
    /// as it is recognized, or JSON with `--json`.
    Transcribe(TranscribeArgs),
    /// Train LoRA factors or dense deltas of chosen layers of a llama-like
    /// model (Llama, SmolLM2) on token sequences, and write a PEFT adapter
    /// loadable with `--adapter`. Prints one JSON line per step.
    Train(TrainArgs),
}

/// `webslm train`.
#[derive(Debug, Args)]
pub struct TrainArgs {
    /// Repository (`org/name[@revision]`) or local directory of a
    /// llama-like model.
    pub repo: String,
    /// Training sequences: a JSONL file, one `{"ids": [..]}` or
    /// `{"text": ".."}` object per line, with optional `"weights"` (one per
    /// prediction).
    #[arg(long)]
    pub data: Option<std::path::PathBuf>,
    /// Random sequences instead of `--data`, `COUNT,LEN` (to measure step
    /// time).
    #[arg(long, value_parser = crate::train::parse_synthetic)]
    pub synthetic: Option<(usize, usize)>,
    /// Train LoRA factors of this rank (the default, rank 8).
    #[arg(long)]
    pub lora: Option<usize>,
    /// Train dense deltas of the whole matrices instead of LoRA factors.
    #[arg(long)]
    pub full: bool,
    /// LoRA alpha (default: twice the rank).
    #[arg(long)]
    pub alpha: Option<f32>,
    /// Projections to train, comma-separated: q_proj, k_proj, v_proj,
    /// o_proj, gate_proj, up_proj, down_proj, or attention, mlp, all.
    #[arg(long, default_value = "all")]
    pub targets: String,
    /// Layers to train: indices and ranges, `4-7` or `0,2,5-6` (default:
    /// all).
    #[arg(long)]
    pub layers: Option<String>,
    /// Optimizer steps.
    #[arg(long, default_value_t = 100)]
    pub steps: usize,
    /// Sequences per step.
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Rows (tokens) per micro-batch: gradients accumulate over the
    /// micro-batches of a step (default: about 4096).
    #[arg(long)]
    pub micro_batch: Option<usize>,
    /// Truncate `--data` sequences to this many tokens.
    #[arg(long)]
    pub max_len: Option<usize>,
    /// Peak learning rate (AdamW).
    #[arg(long, default_value_t = 5e-4)]
    pub lr: f32,
    /// Linear warmup steps.
    #[arg(long, default_value_t = 0)]
    pub warmup: usize,
    /// Learning-rate schedule after warmup: cosine, linear or constant.
    #[arg(long, default_value = "cosine", value_parser = crate::train::parse_schedule)]
    pub schedule: webslm_models::train::Schedule,
    /// Decoupled weight decay (AdamW).
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f32,
    /// Bound on the norm of each trained matrix relative to the base
    /// matrix: after each step, a delta whose `‖W + Δ‖ / ‖W‖` exceeds
    /// `1 + ratio` is scaled back.
    #[arg(long)]
    pub norm_ratio: Option<f32>,
    /// Weight of the cross-entropy term.
    #[arg(long, default_value_t = 1.0)]
    pub ce: f32,
    /// Weight of a KL(base ‖ trained) term that keeps the model close to
    /// the base model.
    #[arg(long, default_value_t = 0.0)]
    pub kl: f32,
    /// Seed of the LoRA initialization and of the sampling.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Output directory of the adapter (adapter_config.json and
    /// adapter_model.safetensors).
    #[arg(long)]
    pub out: Option<std::path::PathBuf>,
    /// Where training runs: auto (the GPU when there is one), gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
}

/// `webslm transcribe`.
#[derive(Debug, Args)]
pub struct TranscribeArgs {
    /// Repository (`org/name[@revision]`) or local directory of a speech
    /// recognition model (Whisper).
    pub repo: String,
    /// The audio file: WAV, or any format ffmpeg reads.
    pub file: std::path::PathBuf,
    /// The spoken language, e.g. en, fr, or english (default: detected).
    #[arg(long)]
    pub language: Option<String>,
    /// transcribe, or translate (into English).
    #[arg(long, default_value = "transcribe", value_parser = parse_task)]
    pub task: webslm_models::Task,
    /// Print `{ text, language, duration, segments }` as JSON instead of
    /// streaming the text.
    #[arg(long)]
    pub json: bool,
    /// Weight format: auto (f32 for speech models), q8, q4, f32, f16 or
    /// bf16.
    #[arg(long, alias = "format", default_value = "auto", value_parser = parse_quant)]
    pub quant: Quant,
    /// Where the model runs: auto (the CPU for models up to 100M
    /// parameters), gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
}

/// `webslm embed`.
#[derive(Debug, Args)]
pub struct EmbedArgs {
    /// Repository (`org/name[@revision]`) or local directory of an encoder.
    pub repo: String,
    /// Texts to embed (default: the lines of stdin).
    pub texts: Vec<String>,
    /// Pooling: cls, mean, max, mean_sqrt_len_tokens, weightedmean or
    /// lasttoken (default: the model's).
    #[arg(long, value_parser = parse_pooling)]
    pub pooling: Option<webslm_models::Pooling>,
    /// L2-normalize the vectors: true or false (default: the model's).
    #[arg(long)]
    pub normalize: Option<bool>,
    /// Weight format: auto (f32 for encoders), q8, q4, f32, f16 or bf16.
    #[arg(long, alias = "format", default_value = "auto", value_parser = parse_quant)]
    pub quant: Quant,
    /// Where the model runs: auto (the CPU for models up to 100M
    /// parameters), gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
}

/// Weight format (or `auto`) and device (`--device auto|gpu|cpu`), shared
/// with the Node addon.
pub use webslm_native::{Device, Quant};

/// `webslm search`.
#[derive(Debug, Args)]
pub struct SearchArgs {
    /// Words to look for in model names.
    pub query: String,
    /// Largest parameter count, e.g. 500M or 2B.
    #[arg(long, default_value = "2B", value_parser = parse_count)]
    pub max_params: u64,
    /// Number of results.
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    /// Also list models webslm cannot run, with the reason.
    #[arg(long)]
    pub all: bool,
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

/// `webslm pull`.
#[derive(Debug, Args)]
pub struct PullArgs {
    /// Repository, `org/name` or `org/name@revision`.
    pub repo: String,
    /// Weight format the model will run in (or auto: q8, or q4 when q8
    /// does not fit in memory): used for the memory estimate and, when
    /// given, converted and cached now so that the first run loads
    /// without converting.
    #[arg(long, value_parser = parse_quant)]
    pub quant: Option<Quant>,
    /// Download this GGUF file of the repository as the weights (also
    /// written `org/name/file.gguf`).
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
}

/// `webslm rm`.
#[derive(Debug, Args)]
pub struct RmArgs {
    /// Repository, `org/name`.
    #[arg(required_unless_present = "prefix_cache")]
    pub repo: Option<String>,
    /// Empty the prefix KV cache directory instead (`--prefix-cache-dir`,
    /// default `<cache>/prefix-kv`).
    #[arg(long)]
    pub prefix_cache: bool,
    /// The prefix KV cache directory to empty.
    #[arg(long, value_name = "DIR", env = "WEBSLM_PREFIX_CACHE_DIR")]
    pub prefix_cache_dir: Option<std::path::PathBuf>,
}

/// Where the prefix KV cache keeps the model states of prompt prefixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PrefixCacheMode {
    /// No prefix cache.
    Off,
    /// In this process's memory (shared by its requests).
    Memory,
    /// In a directory shared by every webslm process (and in memory in
    /// front of it for `serve`).
    Disk,
}

/// The persistent prefix KV cache (`run`, `chat`, `serve`).
#[derive(Debug, Clone, Args)]
pub struct PrefixCacheArgs {
    /// Prefix KV cache: off, memory or disk (`--prefix-cache` alone:
    /// disk). Prompts starting like an earlier one load its computed state
    /// instead of prefilling it again. Default: off for run and chat,
    /// memory for serve.
    #[arg(
        long,
        value_enum,
        value_name = "MODE",
        num_args = 0..=1,
        default_missing_value = "disk",
        env = "WEBSLM_PREFIX_CACHE"
    )]
    pub prefix_cache: Option<PrefixCacheMode>,
    /// Size limit of the prefix cache in memory (K, M, G suffixes). It
    /// counts toward the memory of the process, next to the model.
    #[arg(
        long,
        value_name = "SIZE",
        default_value = "256M",
        value_parser = parse_count,
        env = "WEBSLM_PREFIX_CACHE_SIZE"
    )]
    pub prefix_cache_size: u64,
    /// Size limit of the prefix cache directory (K, M, G suffixes).
    #[arg(
        long,
        value_name = "SIZE",
        default_value = "4G",
        value_parser = parse_count,
        env = "WEBSLM_PREFIX_CACHE_DISK_SIZE"
    )]
    pub prefix_cache_disk_size: u64,
    /// The prefix cache directory (default: `<cache>/prefix-kv`).
    #[arg(long, value_name = "DIR", env = "WEBSLM_PREFIX_CACHE_DIR")]
    pub prefix_cache_dir: Option<std::path::PathBuf>,
}

/// `webslm info`.
#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local directory or GGUF file; without one,
    /// only the devices are shown.
    pub repo: Option<String>,
    /// Weight format for the memory estimate and the device choice.
    #[arg(long, default_value = "q8", value_parser = parse_format)]
    pub quant: WeightFormat,
    /// The GGUF file of the repository or directory (also written
    /// `org/name/file.gguf`).
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
}

/// Loading and sampling options shared by `run` and `chat`.
#[derive(Debug, Clone, Args)]
pub struct GenerationArgs {
    /// The GGUF file of the repository or directory to run (also written
    /// `org/name/file.gguf`; a repository holding only GGUF files runs its
    /// Q8_0 file, else Q4_K_M, Q4_0...).
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
    /// System message.
    #[arg(long)]
    pub system: Option<String>,
    /// Largest number of generated tokens.
    #[arg(long, default_value_t = 1024)]
    pub max_tokens: usize,
    /// Sampling temperature; 0 is greedy, without the recommended settings
    /// (default: the model card's recommendation for the models webslm lists,
    /// else the checkpoint's generation_config.json, else greedy).
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Keep only the k most likely tokens (0 disables).
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Nucleus sampling threshold (1 disables).
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Drop tokens less likely than this fraction of the best one.
    #[arg(long)]
    pub min_p: Option<f32>,
    /// Penalize tokens already in the context (1 disables).
    #[arg(long)]
    pub repetition_penalty: Option<f32>,
    /// Penalize tokens already generated, once each (OpenAI presence
    /// penalty; 0 disables).
    #[arg(long, allow_negative_numbers = true)]
    pub presence_penalty: Option<f32>,
    /// Penalize tokens already generated, by how often they were (OpenAI
    /// frequency penalty; 0 disables).
    #[arg(long, allow_negative_numbers = true)]
    pub frequency_penalty: Option<f32>,
    /// Random seed, for reproducible sampling.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Stop when this text appears (not printed); repeatable.
    #[arg(long, value_name = "TEXT")]
    pub stop: Vec<String>,
    /// Close the reasoning block of thinking models (`<think>`) after N
    /// tokens and go on with the answer.
    #[arg(long, value_name = "N")]
    pub thinking_budget: Option<usize>,
    /// Answer with a JSON object (constrained decoding).
    #[arg(long, conflicts_with = "json_schema")]
    pub json: bool,
    /// Answer with JSON following the JSON schema in FILE (a supported
    /// subset: types, properties, required, items, enum, const).
    #[arg(long, value_name = "FILE")]
    pub json_schema: Option<std::path::PathBuf>,
    /// Stop when the answer starts repeating itself.
    #[arg(long)]
    pub loop_detection: bool,
    /// When the context is full, drop the oldest tokens (keeping the system
    /// prompt) instead of stopping.
    #[arg(long)]
    pub context_shift: bool,
    /// Speculative decoding: off, auto (as many drafted tokens per pass as
    /// pay off on this device, none when nothing does), the number of
    /// tokens to draft per pass (1-15), mtp (drafts of the checkpoint's
    /// multi-token prediction head, Qwen3.5) or mtp:N. auto and mtp load
    /// the head when the checkpoint has one (about 57 MB on Qwen3.5-0.8B);
    /// auto drafts with it where the n-gram drafts do not pay. The output
    /// is the same.
    #[arg(long, value_name = "off|auto|N|mtp|mtp:N", default_value = "off", value_parser = parse_speculative)]
    pub speculative: Speculative,
    /// Weight format: auto (q8, or q4 when q8 does not fit in memory), q8,
    /// q4, f32, f16 or bf16.
    #[arg(long, alias = "format", default_value = "auto", value_parser = parse_quant)]
    pub quant: Quant,
    /// Activations against quantized weights: quantized (fast, integer dot
    /// products on the CPU) or f32 (weights dequantized in f32: the
    /// precision of f32 weights for checkpoints holding exact Q8_0 values).
    #[arg(long, default_value = "quantized", value_parser = parse_activations)]
    pub activations: Activations,
    /// Disable the thinking phase of reasoning models (enable_thinking=false).
    #[arg(long)]
    pub no_think: bool,
    /// Extra chat template variable, `key=json`, e.g. enable_thinking=false.
    #[arg(long = "template-arg", value_name = "KEY=JSON", value_parser = parse_template_arg)]
    pub template_args: Vec<(String, Value)>,
    /// Context length in tokens (default: 4096, capped by the model).
    #[arg(long, value_name = "N")]
    pub ctx: Option<usize>,
    /// Where the model runs: auto, gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
    /// Image sent with the (first) message, for vision-language models
    /// (PNG, JPEG, WebP or GIF); repeatable.
    #[arg(long, value_name = "FILE")]
    pub image: Vec<std::path::PathBuf>,
    /// Video sent with the (first) message, for vision-language models
    /// that take videos; sampled with ffmpeg (needs ffmpeg and ffprobe).
    #[arg(long, value_name = "FILE")]
    pub video: Option<std::path::PathBuf>,
    /// Video frames sampled per second (the model's processor may keep
    /// fewer).
    #[arg(long, value_name = "FPS", default_value_t = crate::media::DEFAULT_VIDEO_FPS)]
    pub video_fps: f64,
    /// Most frames sampled from the video.
    #[arg(long, value_name = "N", default_value_t = crate::media::DEFAULT_MAX_FRAMES)]
    pub max_frames: usize,
    #[command(flatten)]
    pub kv: KvArgs,
    #[command(flatten)]
    pub prefix: PrefixCacheArgs,
}

/// How full-attention layers keep their KV caches (`run`, `chat`, `serve`,
/// `bench`, `fit`).
#[derive(Debug, Clone, Args)]
pub struct KvArgs {
    /// KV cache storage: f32; int8 (keys quantized per channel, values per
    /// token, the most recent positions kept in f32; about 3 times smaller
    /// at 4096 positions); or int4 (4-bit codes, keys per channel, values
    /// per token after a Hadamard rotation, the most recent positions kept
    /// in f32; about 6 times smaller at 4096 positions).
    #[arg(long, default_value = "f32", value_parser = parse_kv_dtype, env = "WEBSLM_KV_CACHE")]
    pub kv_cache: KvDtype,
    /// Most recent positions an int8 or int4 KV cache keeps in f32 (rounded
    /// up to a multiple of 32).
    #[arg(long, value_name = "N", default_value_t = KvCacheOptions::default().residual)]
    pub kv_residual: usize,
    /// Most positions a full-attention layer keeps (at least 16): past it,
    /// the cache drops positions instead of growing, keeping the first
    /// ones, the most recent quarter and the most distinct keys (KeyDiff).
    /// Off by default.
    #[arg(long, value_name = "N", value_parser = parse_kv_budget, env = "WEBSLM_KV_BUDGET")]
    pub kv_budget: Option<usize>,
}

impl KvArgs {
    /// The KV cache layout asked for.
    pub fn kv_cache(&self) -> KvCacheOptions {
        KvCacheOptions {
            dtype: self.kv_cache,
            residual: self.kv_residual,
        }
    }

    /// The eviction policy asked for, if any.
    pub fn kv_eviction(&self) -> Option<KvEviction> {
        self.kv_budget.map(KvEviction::new)
    }
}

impl PrefixCacheArgs {
    /// The store asked for (`default` when `--prefix-cache` is not
    /// given), `None` when off. `serve` keeps memory in front of a
    /// directory; one-shot commands read the directory directly.
    pub fn store(
        &self,
        default: PrefixCacheMode,
        long_lived: bool,
    ) -> Result<Option<webslm_native::prefix::StoreSpec>, String> {
        use webslm_native::prefix::StoreSpec;
        let dir = || {
            self.prefix_cache_dir
                .clone()
                .or_else(webslm_native::prefix::default_dir)
                .ok_or_else(|| "cannot find the cache directory; set --prefix-cache-dir".to_owned())
        };
        Ok(match self.prefix_cache.unwrap_or(default) {
            PrefixCacheMode::Off => None,
            PrefixCacheMode::Memory => Some(StoreSpec::Memory(self.prefix_cache_size)),
            PrefixCacheMode::Disk if long_lived => Some(StoreSpec::Tiered {
                memory_bytes: self.prefix_cache_size,
                dir: dir()?,
                disk_bytes: self.prefix_cache_disk_size,
            }),
            PrefixCacheMode::Disk => Some(StoreSpec::Disk {
                dir: dir()?,
                max_bytes: self.prefix_cache_disk_size,
            }),
        })
    }
}

impl GenerationArgs {
    /// Template variables from `--no-think` and `--template-arg`.
    pub fn template_kwargs(&self) -> Map<String, Value> {
        let mut kwargs = Map::new();
        if self.no_think {
            kwargs.insert("enable_thinking".to_owned(), Value::Bool(false));
        }
        for (key, value) in &self.template_args {
            kwargs.insert(key.clone(), value.clone());
        }
        kwargs
    }
}

/// A LoRA adapter applied to the model at load (`run`, `chat`, `bench`).
#[derive(Debug, Clone, Args)]
pub struct AdapterArgs {
    /// PEFT LoRA adapter to apply to the model: a repository
    /// (`org/name[@revision]`) or a local directory holding
    /// adapter_config.json and adapter_model.safetensors.
    #[arg(long, value_name = "REPO|DIR")]
    pub adapter: Option<String>,
    /// Multiplies the adapter's effect (1 applies it as trained, 0 leaves
    /// the base model unchanged).
    #[arg(
        long,
        default_value_t = 1.0,
        value_name = "SCALE",
        requires = "adapter",
        allow_negative_numbers = true
    )]
    pub adapter_scale: f32,
    /// How the adapter runs: unmerged (its delta added in f32 beside the
    /// weights: the weight format and the adapter each keep their
    /// precision) or merged into the weights (no decode cost, but rounded
    /// to the weight format again).
    #[arg(
        long,
        default_value = "unmerged",
        value_parser = parse_adapter_mode,
        requires = "adapter"
    )]
    pub adapter_mode: AdapterMode,
}

/// `webslm run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local directory or GGUF file.
    pub repo: String,
    /// The user message (or the text to continue with --raw).
    pub prompt: String,
    /// Continue the prompt as plain text, without the chat template.
    #[arg(long)]
    pub raw: bool,
    #[command(flatten)]
    pub generation: GenerationArgs,
    #[command(flatten)]
    pub adapter: AdapterArgs,
}

/// `webslm chat`.
#[derive(Debug, Args)]
pub struct ChatArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local directory or GGUF file.
    pub repo: String,
    #[command(flatten)]
    pub generation: GenerationArgs,
    #[command(flatten)]
    pub adapter: AdapterArgs,
}

/// `webslm serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Repositories (`org/name[@revision]`) or local directories to serve
    /// (or a comma-separated list in WEBSLM_MODELS).
    #[arg(required = true, env = "WEBSLM_MODELS", value_delimiter = ',')]
    pub repos: Vec<String>,
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1", env = "WEBSLM_HOST")]
    pub host: String,
    /// Port to listen on (0 picks a free one).
    #[arg(long, default_value_t = 8080, env = "WEBSLM_PORT")]
    pub port: u16,
    /// Require `Authorization: Bearer <KEY>` on /v1 routes.
    #[arg(long, env = "WEBSLM_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Weight format: auto (q8, or q4 when q8 does not fit in memory,
    /// decided per model), q8, q4, f32, f16 or bf16.
    #[arg(long, default_value = "auto", value_parser = parse_quant)]
    pub quant: Quant,
    /// Activations against quantized weights: quantized or f32.
    #[arg(long, default_value = "quantized", value_parser = parse_activations)]
    pub activations: Activations,
    /// Where each model runs: auto (decided per model), gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
    /// Generations run at once per model, interleaved token by token; more
    /// requests wait in a FIFO queue.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=256))]
    pub max_concurrent: u32,
    /// Context length in tokens (default: 4096, capped by the model).
    #[arg(long, value_name = "N")]
    pub ctx: Option<usize>,
    /// Allow cross-origin requests from any origin (browser clients).
    #[arg(long)]
    pub cors: bool,
    /// Speculative decoding of requests that do not set `speculative`: off,
    /// auto, a number of drafted tokens per pass, mtp or mtp:N (see `run
    /// --help`). With auto or mtp the checkpoint's multi-token prediction
    /// head is loaded (when it has one), so requests may ask for mtp too.
    #[arg(long, value_name = "off|auto|N|mtp|mtp:N", default_value = "off", env = "WEBSLM_SPECULATIVE", value_parser = parse_speculative)]
    pub speculative: Speculative,
    /// Fetch the http(s) URLs of image_url and video_url parts (public
    /// addresses only). Without it, only data: URLs are taken.
    #[arg(long, env = "WEBSLM_ALLOW_MEDIA_URLS", value_parser = clap::builder::FalseyValueParser::new())]
    pub allow_media_urls: bool,
    #[command(flatten)]
    pub kv: KvArgs,
    #[command(flatten)]
    pub prefix: PrefixCacheArgs,
    /// PEFT LoRA adapter applied to every served model: a repository
    /// (`org/name[@revision]`) or a local directory.
    #[arg(long, env = "WEBSLM_ADAPTER", value_name = "REPO|DIR")]
    pub adapter: Option<String>,
    /// Multiplies the adapter's effect (1 applies it as trained).
    #[arg(
        long,
        default_value_t = 1.0,
        env = "WEBSLM_ADAPTER_SCALE",
        value_name = "SCALE",
        requires = "adapter",
        allow_negative_numbers = true
    )]
    pub adapter_scale: f32,
    /// How the adapter runs: unmerged or merged (see `run --help`).
    #[arg(
        long,
        default_value = "unmerged",
        env = "WEBSLM_ADAPTER_MODE",
        value_parser = parse_adapter_mode,
        requires = "adapter"
    )]
    pub adapter_mode: AdapterMode,
}

/// `webslm bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local directory or GGUF file.
    pub repo: String,
    /// Weight format: q8, q4, f32, f16, bf16 or auto.
    #[arg(long, default_value = "q8", value_parser = parse_quant)]
    pub quant: Quant,
    /// Activations against quantized weights: quantized or f32.
    #[arg(long, default_value = "quantized", value_parser = parse_activations)]
    pub activations: Activations,
    /// Tokens of the fixed prompt to prefill.
    #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(u32).range(1..))]
    pub prompt_tokens: u32,
    /// Tokens to decode greedily after it.
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..))]
    pub tokens: u32,
    /// Runs; the best is reported.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    pub runs: u32,
    /// Where the model runs: auto, gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    pub device: Device,
    /// Name reported as `model` (default: the repository, or the
    /// directory name).
    #[arg(long)]
    pub label: Option<String>,
    /// The GGUF file of the repository or directory to run (also written
    /// `org/name/file.gguf`).
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
    #[command(flatten)]
    pub adapter: AdapterArgs,
    #[command(flatten)]
    pub kv: KvArgs,
}

/// `webslm fit`.
#[derive(Debug, Args)]
pub struct FitArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local directory or GGUF file. Nothing is
    /// downloaded: only config.json and the safetensors headers are read.
    pub repo: String,
    /// Context length the KV cache is sized for (default: 4096, capped by
    /// the model).
    #[arg(long, alias = "ctx", value_name = "N")]
    pub context: Option<usize>,
    /// Skip the memory bandwidth measurement (about a second), and with it
    /// the decode speed estimates.
    #[arg(long)]
    pub no_measure: bool,
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
    /// The GGUF file of the repository or directory to estimate (also
    /// written `org/name/file.gguf`).
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
    #[command(flatten)]
    pub kv: KvArgs,
}

/// `webslm image`.
#[derive(Debug, Args)]
pub struct ImageArgs {
    /// Repository (`org/name[@revision]`) or local directory of a
    /// diffusers text-to-image pipeline (`model_index.json`).
    pub repo: String,
    /// What the image shows.
    pub prompt: String,
    /// Output PNG file.
    #[arg(short, long, value_name = "FILE.png", default_value = "image.png")]
    pub output: std::path::PathBuf,
    /// Denoising steps (default: the model's, 1 for SDXS, 2 for
    /// Sana-Sprint).
    #[arg(long)]
    pub steps: Option<usize>,
    /// Seed of the initial noise (default: random, printed).
    #[arg(long)]
    pub seed: Option<u64>,
    /// Image size, `WIDTHxHEIGHT` or one number for a square (default: the
    /// model's, 512 for SDXS, 1024 for Sana-Sprint).
    #[arg(long, value_parser = parse_size)]
    pub size: Option<(usize, usize)>,
    /// Guidance scale (default: the model's; 0 or 1 turns classifier-free
    /// guidance off, for distilled UNets; Sana-Sprint reads it as an input,
    /// 4.5 by default).
    #[arg(long)]
    pub guidance: Option<f32>,
    /// What the image should not show (with --guidance above 1).
    #[arg(long, default_value = "")]
    pub negative_prompt: String,
    /// A standalone autoencoder replacing the pipeline's decoder, e.g.
    /// madebyollin/taesd (repository or local directory).
    #[arg(long, value_name = "REPO")]
    pub decoder: Option<String>,
    /// Where the model runs: auto (the GPU when there is one), gpu or cpu.
    #[arg(long, value_enum, default_value_t = Device::Auto, env = "WEBSLM_DEVICE")]
    pub device: Device,
    /// Storage format of the weights.
    #[arg(long, default_value = "f16", value_parser = parse_format)]
    pub quant: WeightFormat,
    /// Storage format of the text encoder's weights (default: --quant).
    /// Sana-Sprint's Gemma 2 encoder takes 5.2 GB in f16, 2.8 GB in q8 and
    /// 1.5 GB in q4.
    #[arg(long, value_parser = parse_format)]
    pub text_quant: Option<WeightFormat>,
}

/// `WIDTHxHEIGHT`, or `N` for `NxN`.
fn parse_size(s: &str) -> Result<(usize, usize), String> {
    let number = |v: &str| {
        v.trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("`{s}` is not a size (e.g. 512 or 768x512)"))
    };
    match s.split_once(['x', 'X', '*']) {
        Some((w, h)) => Ok((number(w)?, number(h)?)),
        None => number(s).map(|n| (n, n)),
    }
}

/// `webslm export`.
#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Repository (`org/name[@revision]`, or `org/name/file.gguf`), local
    /// directory or GGUF file.
    pub repo: String,
    /// Format of the exported matrices (q8 only).
    #[arg(long, default_value = "q8", value_parser = parse_format)]
    pub quant: WeightFormat,
    /// Output directory (model.safetensors, config.json, tokenizer files,
    /// README.md): a new one, or that of an earlier export.
    #[arg(short, long, value_name = "DIR")]
    pub output: std::path::PathBuf,
    /// The GGUF file of the repository or directory to export.
    #[arg(long, value_name = "FILE.gguf")]
    pub file: Option<String>,
}

fn parse_quant(s: &str) -> Result<Quant, String> {
    s.parse()
}

fn parse_pooling(s: &str) -> Result<webslm_models::Pooling, String> {
    s.parse()
}

fn parse_task(s: &str) -> Result<webslm_models::Task, String> {
    s.parse()
}

fn parse_format(s: &str) -> Result<WeightFormat, String> {
    s.parse().map_err(|e| format!("{e}"))
}

fn parse_speculative(s: &str) -> Result<Speculative, String> {
    s.parse()
}

fn parse_activations(s: &str) -> Result<Activations, String> {
    s.parse()
}

fn parse_adapter_mode(s: &str) -> Result<AdapterMode, String> {
    s.parse()
}

fn parse_kv_dtype(s: &str) -> Result<KvDtype, String> {
    s.parse()
}

fn parse_kv_budget(s: &str) -> Result<usize, String> {
    let budget: usize = s.parse().map_err(|e| format!("{e}"))?;
    KvEviction::new(budget)
        .validate()
        .map(|()| budget)
        .map_err(|_| format!("a KV budget of at least {MIN_KV_BUDGET} positions"))
}

fn parse_count(s: &str) -> Result<u64, String> {
    webslm_core::hub::parse_count(s).map_err(|e| format!("{e}"))
}

fn parse_template_arg(s: &str) -> Result<(String, Value), String> {
    let (key, json) = s
        .split_once('=')
        .ok_or_else(|| format!("expected key=value, got `{s}`"))?;
    let value = serde_json::from_str(json).unwrap_or_else(|_| Value::String(json.to_owned()));
    Ok((key.to_owned(), value))
}

/// Rewrites the development syntax of earlier versions,
/// `webslm --model <dir> --prompt <text> [options]`, into
/// `webslm run <dir> <text> [options]`.
pub fn legacy_to_run(argv: Vec<String>) -> Vec<String> {
    if !argv.iter().skip(1).any(|a| a == "--model") {
        return argv;
    }
    let mut out = vec![argv[0].clone(), "run".to_owned()];
    let mut model = None;
    let mut prompt = None;
    let mut rest = Vec::new();
    let mut it = argv.into_iter().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = it.next(),
            "--prompt" => prompt = it.next(),
            _ => rest.push(arg),
        }
    }
    out.extend(model);
    out.extend(prompt);
    out.extend(rest);
    out
}

/// Parses the arguments (exits with usage on error, like clap does).
pub fn parse(argv: Vec<String>) -> Cli {
    Cli::parse_from(argv)
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    fn argv(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_image() {
        let cli = Cli::try_parse_from(argv(&[
            "webslm",
            "image",
            "IDKiro/sdxs-512-dreamshaper",
            "a fox",
            "-o",
            "fox.png",
            "--seed",
            "42",
            "--size",
            "768x512",
            "--device",
            "cpu",
        ]))
        .unwrap();
        let Command::Image(args) = cli.command else {
            panic!("not image");
        };
        assert_eq!(args.size, Some((768, 512)));
        assert_eq!(args.seed, Some(42));
        assert_eq!((args.steps, args.guidance), (None, None));
        assert_eq!(args.quant, WeightFormat::F16);
        assert_eq!(args.text_quant, None);
        assert_eq!(args.output, std::path::PathBuf::from("fox.png"));
        assert_eq!(parse_size("256"), Ok((256, 256)));
        assert!(parse_size("0x5").is_err());
        assert!(parse_size("big").is_err());
    }

    #[test]
    fn parses_run() {
        let cli = Cli::try_parse_from(argv(&[
            "webslm",
            "run",
            "Qwen/Qwen3-0.6B",
            "hi",
            "--quant",
            "q4",
            "--max-tokens",
            "8",
            "--temperature",
            "0.7",
            "--no-think",
            "--template-arg",
            "foo=1",
            "--threads",
            "2",
        ]))
        .unwrap();
        assert_eq!(cli.threads, Some(2));
        let Command::Run(run) = cli.command else {
            panic!("not run")
        };
        assert_eq!(run.repo, "Qwen/Qwen3-0.6B");
        assert_eq!(run.generation.quant, Quant::Format(WeightFormat::Q4));
        assert_eq!(run.generation.max_tokens, 8);
        assert_eq!(run.generation.temperature, Some(0.7));
        let kwargs = run.generation.template_kwargs();
        assert_eq!(kwargs["enable_thinking"], Value::Bool(false));
        assert_eq!(kwargs["foo"], Value::from(1));
    }

    #[test]
    fn parses_devices_bench_and_info() {
        let cli =
            Cli::try_parse_from(argv(&["webslm", "run", "a/b", "hi", "--device", "gpu"])).unwrap();
        let Command::Run(run) = cli.command else {
            panic!("not run")
        };
        assert_eq!(run.generation.device, Device::Gpu);
        assert!(
            Cli::try_parse_from(argv(&["webslm", "run", "a/b", "hi", "--device", "tpu"])).is_err()
        );

        let cli = Cli::try_parse_from(argv(&[
            "webslm",
            "bench",
            "a/b",
            "--quant",
            "q4",
            "--prompt-tokens",
            "32",
            "--tokens",
            "8",
            "--threads",
            "1",
        ]))
        .unwrap();
        assert_eq!(cli.threads, Some(1));
        let Command::Bench(bench) = cli.command else {
            panic!("not bench")
        };
        assert_eq!(bench.quant, Quant::Format(WeightFormat::Q4));
        assert_eq!((bench.prompt_tokens, bench.tokens, bench.runs), (32, 8, 3));
        assert_eq!(bench.device, Device::Cpu);

        let cli = Cli::try_parse_from(argv(&["webslm", "info"])).unwrap();
        let Command::Info(info) = cli.command else {
            panic!("not info")
        };
        assert!(info.repo.is_none());
        let cli = Cli::try_parse_from(argv(&["webslm", "pull", "a/b"])).unwrap();
        let Command::Pull(pull) = cli.command else {
            panic!("not pull")
        };
        assert_eq!(pull.quant, None);

        let cli = Cli::try_parse_from(argv(&["webslm", "pull", "a/b", "--quant", "auto"])).unwrap();
        let Command::Pull(pull) = cli.command else {
            panic!("not pull")
        };
        assert_eq!(pull.quant, Some(Quant::Auto));
    }

    #[test]
    fn quant_defaults_to_auto_except_for_bench() {
        let Command::Run(run) = Cli::try_parse_from(argv(&["webslm", "run", "a/b", "hi"]))
            .unwrap()
            .command
        else {
            panic!("not run")
        };
        assert_eq!(run.generation.quant, Quant::Auto);
        let Command::Bench(bench) = Cli::try_parse_from(argv(&["webslm", "bench", "a/b"]))
            .unwrap()
            .command
        else {
            panic!("not bench")
        };
        assert_eq!(bench.quant, Quant::Format(WeightFormat::Q8_0));
        assert_eq!("AUTO".parse::<Quant>(), Ok(Quant::Auto));
        assert_eq!(Quant::Format(WeightFormat::Q4).to_string(), "q4_0_16");
        assert!("q3".parse::<Quant>().unwrap_err().contains("or auto"));

        let Command::Fit(fit) = Cli::try_parse_from(argv(&[
            "webslm",
            "fit",
            "a/b",
            "--context",
            "8192",
            "--json",
        ]))
        .unwrap()
        .command
        else {
            panic!("not fit")
        };
        assert_eq!(
            (fit.repo.as_str(), fit.context, fit.json),
            ("a/b", Some(8192), true)
        );
        assert!(!fit.no_measure);
    }

    #[test]
    fn parses_activations() {
        let parse = |extra: &[&str]| {
            let mut list = vec!["webslm", "run", "dir", "hi"];
            list.extend_from_slice(extra);
            Cli::try_parse_from(argv(&list))
        };
        let Command::Run(run) = parse(&[]).unwrap().command else {
            panic!("not run")
        };
        assert_eq!(run.generation.activations, Activations::Quantized);
        let Command::Run(run) = parse(&["--activations", "f32"]).unwrap().command else {
            panic!("not run")
        };
        assert_eq!(run.generation.activations, Activations::F32);
        assert!(parse(&["--activations", "f16"]).is_err());
        let cli =
            Cli::try_parse_from(argv(&["webslm", "bench", "dir", "--activations", "f32"])).unwrap();
        let Command::Bench(bench) = cli.command else {
            panic!("not bench")
        };
        assert_eq!(bench.activations, Activations::F32);
        let cli =
            Cli::try_parse_from(argv(&["webslm", "serve", "dir", "--activations", "f32"])).unwrap();
        let Command::Serve(serve) = cli.command else {
            panic!("not serve")
        };
        assert_eq!(serve.activations, Activations::F32);
    }

    #[test]
    fn parses_adapter_modes() {
        let parse = |extra: &[&str]| {
            let mut list = vec!["webslm", "run", "dir", "hi"];
            list.extend_from_slice(extra);
            Cli::try_parse_from(argv(&list))
        };
        let Command::Run(run) = parse(&["--adapter", "dir"]).unwrap().command else {
            panic!("not run")
        };
        assert_eq!(run.adapter.adapter_mode, AdapterMode::Unmerged);
        let Command::Run(run) = parse(&["--adapter", "dir", "--adapter-mode", "merged"])
            .unwrap()
            .command
        else {
            panic!("not run")
        };
        assert_eq!(run.adapter.adapter_mode, AdapterMode::Merged);
        // Only with an adapter, and only the three modes.
        assert!(parse(&["--adapter-mode", "merged"]).is_err());
        assert!(parse(&["--adapter", "dir", "--adapter-mode", "fused"]).is_err());
        let bench = Cli::try_parse_from(argv(&[
            "webslm",
            "bench",
            "dir",
            "--adapter",
            "lora",
            "--adapter-mode",
            "merged",
        ]))
        .unwrap();
        let Command::Bench(bench) = bench.command else {
            panic!("not bench")
        };
        assert_eq!(bench.adapter.adapter_mode, AdapterMode::Merged);
        let serve = Cli::try_parse_from(argv(&[
            "webslm",
            "serve",
            "dir",
            "--adapter",
            "lora",
            "--adapter-mode",
            "unmerged",
        ]))
        .unwrap();
        let Command::Serve(serve) = serve.command else {
            panic!("not serve")
        };
        assert_eq!(serve.adapter_mode, AdapterMode::Unmerged);
    }

    #[test]
    fn keeps_the_legacy_syntax() {
        let rewritten = legacy_to_run(argv(&[
            "webslm-cli",
            "--model",
            "dir",
            "--prompt",
            "hi",
            "--format",
            "f32",
            "--raw",
        ]));
        assert_eq!(
            rewritten,
            argv(&["webslm-cli", "run", "dir", "hi", "--format", "f32", "--raw"])
        );
        let cli = Cli::try_parse_from(rewritten).unwrap();
        let Command::Run(run) = cli.command else {
            panic!("not run")
        };
        assert!(run.raw);
        assert_eq!(run.generation.quant, Quant::Format(WeightFormat::F32));
        // Untouched otherwise.
        assert_eq!(
            legacy_to_run(argv(&["webslm", "ls"])),
            argv(&["webslm", "ls"])
        );
    }

    #[test]
    fn parses_search_and_serve() {
        let cli = Cli::try_parse_from(argv(&[
            "webslm",
            "search",
            "qwen",
            "--max-params",
            "500M",
            "--all",
        ]))
        .unwrap();
        let Command::Search(search) = cli.command else {
            panic!("not search")
        };
        assert_eq!(search.max_params, 500_000_000);
        assert!(search.all);

        let cli = Cli::try_parse_from(argv(&[
            "webslm",
            "serve",
            "a/b",
            "c/d",
            "--port",
            "0",
            "--max-concurrent",
            "2",
            "--cors",
        ]))
        .unwrap();
        let Command::Serve(serve) = cli.command else {
            panic!("not serve")
        };
        assert_eq!(serve.repos, ["a/b", "c/d"]);
        assert_eq!(serve.device, Device::Auto);
        assert_eq!(serve.port, 0);
        assert_eq!(serve.max_concurrent, 2);
        assert!(serve.cors);
        assert!(Cli::try_parse_from(argv(&["webslm", "serve"])).is_err());
        assert!(
            Cli::try_parse_from(argv(&["webslm", "serve", "a/b", "--max-concurrent", "0"]))
                .is_err()
        );
    }

    #[test]
    fn serve_keeps_a_small_prefix_cache_in_memory_by_default() {
        use webslm_native::prefix::StoreSpec;
        let parse = |extra: &[&str]| {
            let mut list = vec!["webslm", "serve", "a/b"];
            list.extend_from_slice(extra);
            let Command::Serve(serve) = Cli::try_parse_from(argv(&list)).unwrap().command else {
                panic!("not serve")
            };
            serve.prefix.store(PrefixCacheMode::Memory, true).unwrap()
        };
        assert!(matches!(parse(&[]), Some(StoreSpec::Memory(256_000_000))));
        assert!(matches!(
            parse(&["--prefix-cache-size", "2G"]),
            Some(StoreSpec::Memory(2_000_000_000))
        ));
        assert!(parse(&["--prefix-cache", "off"]).is_none());
        let Some(StoreSpec::Tiered {
            memory_bytes,
            disk_bytes,
            ..
        }) = parse(&["--prefix-cache", "disk", "--prefix-cache-dir", "/tmp/kv"])
        else {
            panic!("not tiered")
        };
        assert_eq!((memory_bytes, disk_bytes), (256_000_000, 4_000_000_000));
    }
}
