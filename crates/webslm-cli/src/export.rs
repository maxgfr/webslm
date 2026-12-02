//! `webslm export`: writes a checkpoint whose matrices are stored in
//! `Q8_0` (see `webslm_core::prequant`), so that it downloads at `Q8_0`
//! size and loads without being quantized again.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::hub::format_bytes;
use webslm_core::prequant::{self, Q8Writer};
use webslm_core::quant::WeightData;
use webslm_core::source::read_optional;
use webslm_core::{Dtype, LocalDirSource, WeightFormat, WeightSource};

use crate::CliResult;
use crate::args::ExportArgs;
use crate::model::{locate_file, open_source};

/// Files copied next to the weights when the source has them (for a GGUF
/// file, `config.json`, `tokenizer.json` and `tokenizer_config.json` are
/// those its metadata implies).
const SIDE_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
];

/// What [`export`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportReport {
    /// Matrices stored in `Q8_0`.
    pub quantized: usize,
    /// Other tensors, kept as stored.
    pub kept: usize,
    /// Size of `model.safetensors`.
    pub bytes: u64,
    /// Size of the source's tensors as stored.
    pub source_bytes: u64,
    /// Values in the checkpoint.
    pub parameters: u64,
}

/// Exports the checkpoint of `source` to `out` in the `Q8_0` layout.
pub fn export<S: WeightSource>(source: S, out: &Path, base: &str) -> CliResult<ExportReport> {
    let checkpoint = pollster::block_on(Checkpoint::open(&source))?;
    let mut names: Vec<&str> = checkpoint.tensor_names().collect();
    names.sort_unstable();
    let mut writer = Q8Writer::new();
    let mut quantized = 0;
    for name in &names {
        let info = checkpoint.require(name)?;
        if prequant::is_quantized_matrix(name, &info.shape) {
            writer.q8_0(name, info.shape[0], info.shape[1..].iter().product());
            quantized += 1;
        } else if info.dtype.is_block_quantized() {
            writer.plain(name, Dtype::F32, &info.shape);
        } else {
            writer.plain(name, info.dtype, &info.shape);
        }
    }
    fs::create_dir_all(out)?;
    let path = out.join("model.safetensors");
    let partial = out.join("model.safetensors.partial");
    let mut file = BufWriter::new(File::create(&partial)?);
    file.write_all(&writer.header())?;
    for name in &names {
        let info = checkpoint.require(name)?;
        if prequant::is_quantized_matrix(name, &info.shape) {
            let weight = pollster::block_on(checkpoint.read_weight(name, WeightFormat::Q8_0))?;
            let WeightData::Q8_0(blocks) = &weight.data else {
                return Err(format!("{name} did not convert to Q8_0").into());
            };
            let (values, scales) = prequant::split_q8_0(blocks);
            file.write_all(&values)?;
            file.write_all(&scales)?;
        } else if info.dtype.is_block_quantized() {
            let values = pollster::block_on(checkpoint.read_f32(name))?;
            for v in values {
                file.write_all(&v.to_le_bytes())?;
            }
        } else {
            file.write_all(&pollster::block_on(checkpoint.read_bytes(name))?)?;
        }
    }
    file.flush()?;
    drop(file);
    fs::rename(&partial, &path)?;
    for side in SIDE_FILES {
        if let Some(bytes) = pollster::block_on(read_optional(&source, side))? {
            fs::write(out.join(side), bytes)?;
        }
    }
    fs::write(out.join("README.md"), readme(base))?;
    let bytes = fs::metadata(&path)?.len();
    if bytes != writer.file_len() {
        return Err(format!("wrote {bytes} bytes, planned {}", writer.file_len()).into());
    }
    // The export reads back as a Q8_0 checkpoint.
    let written = pollster::block_on(Checkpoint::open(LocalDirSource::new(out)))?;
    if quantized > 0 && written.prequantized_format() != Some(WeightFormat::Q8_0) {
        return Err("the exported checkpoint does not read as Q8_0".into());
    }
    Ok(ExportReport {
        quantized,
        kept: names.len() - quantized,
        bytes,
        source_bytes: checkpoint.stored_bytes(),
        parameters: checkpoint.num_parameters(),
    })
}

fn readme(base: &str) -> String {
    format!(
        "---\ntags:\n- webslm\n- q8_0\nbase_model: {base}\n---\n\n\
         # {base} in Q8_0\n\n\
         The weights of `{base}` with every weight matrix stored in Q8_0 (written by \
         `webslm export --quant q8`): for each matrix `W`, an `I8` tensor `W` of values and an \
         `F16` tensor `W_scale` of one scale per 32 values (each block of 32 values is its `I8` \
         values times its scale); the `__metadata__` key `webslm.quant` is `q8_0`. Norms, biases and other tensors keep their \
         original dtype.\n\n\
         webslm loads it in Q8_0 without quantizing again (`webslm run <this repo>`, or \
         `loadModel({{ hub: \"<this repo>\" }})` in the npm package), downloading about a \
         quarter of the f32 weights.\n"
    )
}

/// `webslm export`.
pub fn run(args: ExportArgs) -> CliResult {
    if args.quant != WeightFormat::Q8_0 {
        return Err(format!(
            "--quant {}: webslm exports q8 (Q8_0) checkpoints only",
            args.quant
        )
        .into());
    }
    let located = locate_file(&args.repo, args.file.as_deref())?;
    let source = open_source(&located.dir)?;
    eprintln!("exporting {} to {}", located.id, args.output.display());
    let report = export(source, &args.output, &located.id)?;
    println!(
        "{}: {} matrices in Q8_0, {} other tensors kept; {} ({} as stored before, {} in f32)",
        args.output.join("model.safetensors").display(),
        report.quantized,
        report.kept,
        format_bytes(report.bytes),
        format_bytes(report.source_bytes),
        format_bytes(report.parameters * 4)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_core::FilesSource;

    fn safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let json = serde_json::to_vec(&header).unwrap();
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json);
        file.extend(data);
        file
    }

    #[test]
    fn exports_matrices_in_q8_0_and_reads_them_back() {
        let w: Vec<f32> = (0..4 * 64)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 5.0)
            .collect();
        let norm = [1.0f32, 0.5];
        let mut source = FilesSource::new();
        source.insert(
            "model.safetensors",
            safetensors(&[
                ("model.layers.0.mlp.up_proj.weight", &[4, 64], &w),
                ("model.norm.weight", &[2], &norm),
            ]),
        );
        source.insert("config.json", b"{\"model_type\": \"llama\"}".to_vec());
        let out = std::env::temp_dir().join(format!("webslm-export-{}", std::process::id()));
        let report = export(&source, &out, "org/model").unwrap();
        assert_eq!((report.quantized, report.kept), (1, 1));
        assert_eq!(report.source_bytes, (4 * 64 + 2) * 4);
        assert!(out.join("config.json").is_file() && out.join("README.md").is_file());

        let original = pollster::block_on(Checkpoint::open(&source)).unwrap();
        let exported = pollster::block_on(Checkpoint::open(LocalDirSource::new(&out))).unwrap();
        let name = "model.layers.0.mlp.up_proj.weight";
        assert_eq!(exported.tensor(name).unwrap().dtype, Dtype::Q8_0);
        // The same blocks as quantizing the original at load.
        assert_eq!(
            pollster::block_on(exported.read_weight(name, WeightFormat::Q8_0)).unwrap(),
            pollster::block_on(original.read_weight(name, WeightFormat::Q8_0)).unwrap()
        );
        assert_eq!(
            pollster::block_on(exported.read_f32("model.norm.weight")).unwrap(),
            norm
        );
        let _ = fs::remove_dir_all(&out);
    }
}
