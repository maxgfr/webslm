//! `webslm export`: writes a checkpoint whose matrices are stored in
//! `Q8_0` (see `webslm_core::prequant`), so that it downloads at `Q8_0`
//! size and loads without being quantized again.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use webslm_core::checkpoint::Checkpoint;
use webslm_core::hub::{METADATA_FILES, format_bytes};
use webslm_core::prequant::{self, Q8Writer};
use webslm_core::quant::WeightData;
use webslm_core::source::read_optional;
use webslm_core::{Dtype, LocalDirSource, WeightFormat, WeightSource};

use crate::CliResult;
use crate::args::ExportArgs;
use crate::model::{locate_file, open_source};

/// The weights of an export.
const WEIGHTS: &str = "model.safetensors";

/// The description written next to them.
const README: &str = "README.md";

/// Files copied next to the weights when the source has them (for a GGUF
/// file, `config.json`, `tokenizer.json` and `tokenizer_config.json` are
/// those its metadata implies): all a model reads, the image processors'
/// settings and the pooling of an encoder included.
const SIDE_FILES: &[&str] = METADATA_FILES;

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

/// Refuses to export the checkpoint at `source` (a directory or a GGUF file)
/// to `out` when that would replace one of its own files, under whatever
/// path or link.
fn check_not_source(source: &Path, out: &Path) -> CliResult {
    let mut files: Vec<PathBuf> = if source.is_dir() {
        fs::read_dir(source)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<_>>()?
    } else {
        Vec::new()
    };
    files.push(source.to_owned());
    let written = [WEIGHTS, README].iter().chain(SIDE_FILES);
    // Paths that do not exist yet cannot be the source.
    let targets: Vec<PathBuf> = written
        .map(|name| out.join(name))
        .filter_map(|path| fs::canonicalize(path).ok())
        .collect();
    let out_dir = fs::canonicalize(out).ok();
    for file in files {
        let real = fs::canonicalize(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        // `out` may be a directory inside the source, not the source.
        if targets.contains(&real) || (file == source && out_dir.as_ref() == Some(&real)) {
            return Err(format!(
                "exporting to {} would overwrite the source, {}: choose another directory",
                out.display(),
                source.display()
            )
            .into());
        }
    }
    Ok(())
}

/// Refuses to write over files that an earlier export did not write.
fn check_output(out: &Path) -> CliResult {
    let index = "model.safetensors.index.json";
    let Some(found) = [WEIGHTS, index]
        .into_iter()
        .chain(SIDE_FILES.iter().copied())
        .find(|name| fs::symlink_metadata(out.join(name)).is_ok())
    else {
        return Ok(());
    };
    // An export always has its weights: next to a GGUF file, which reads as
    // Q8_0 too, the other files are someone else's.
    let exported = fs::symlink_metadata(out.join(WEIGHTS)).is_ok()
        && fs::symlink_metadata(out.join(index)).is_err()
        && pollster::block_on(Checkpoint::open(LocalDirSource::new(out)))
            .is_ok_and(|c| c.prequantized_format() == Some(WeightFormat::Q8_0));
    if exported {
        return Ok(());
    }
    Err(format!(
        "{} already holds {found}, which webslm export did not write: choose another directory",
        out.display()
    )
    .into())
}

/// The model the `README.md` of an export says it comes from.
fn base_of(readme: &str) -> Option<&str> {
    readme
        .lines()
        .find_map(|line| line.strip_prefix("base_model: "))
}

/// Refuses to leave the files of another model, `extra`, next to the weights
/// of `base`: its `chat_template.jinja`, say, would be read as the new one's.
/// Beside an earlier export of the same model they are kept, and named.
fn check_leftovers(out: &Path, extra: &[&str], base: &str) -> CliResult {
    if extra.is_empty() {
        return Ok(());
    }
    let extra = extra.join(", ");
    let same = fs::read_to_string(out.join(README)).is_ok_and(|text| base_of(&text) == Some(base));
    if same {
        eprintln!(
            "kept {extra} of {}, which {base} does not have",
            out.display()
        );
        return Ok(());
    }
    Err(format!(
        "{} holds an export with files that {base} does not have, and that would be read with it: \
         {extra}. Remove them or choose another directory",
        out.display()
    )
    .into())
}

/// Whether the `README.md` of `out` may be written: there is none, or it is
/// the one an earlier export wrote.
fn owns_readme(out: &Path) -> bool {
    let path = out.join(README);
    if fs::symlink_metadata(&path).is_err() {
        return true;
    }
    fs::read_to_string(&path)
        .is_ok_and(|text| base_of(&text).is_some_and(|base| text == readme(base)))
}

/// Removes the partial copies of `name` that killed exports left in `out`: a
/// running one holds the lock of its own.
fn remove_abandoned(out: &Path, name: &str) {
    for entry in fs::read_dir(out).into_iter().flatten().flatten() {
        let file_name = entry.file_name();
        let abandoned = file_name
            .to_str()
            .and_then(|n| {
                n.strip_prefix(name)?
                    .strip_prefix('.')?
                    .strip_suffix(".partial")
            })
            .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
            && entry.file_type().is_ok_and(|t| t.is_file())
            && File::open(entry.path()).is_ok_and(|f| f.try_lock().is_ok());
        if abandoned {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Writes `out/name` through a new file renamed into place: an interrupted
/// export leaves no half-written file, and a link is replaced, not followed.
fn write_file(
    out: &Path,
    name: &str,
    write: impl FnOnce(&mut BufWriter<File>) -> CliResult,
) -> CliResult {
    remove_abandoned(out, name);
    let partial = out.join(format!("{name}.{}.partial", std::process::id()));
    let created = File::create_new(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    // Without locks (some network drives) partial copies are never removed.
    let _ = created.try_lock();
    let mut file = BufWriter::new(created);
    let written = write(&mut file)
        .and_then(|()| Ok(file.flush()?))
        .and_then(|()| Ok(fs::rename(&partial, out.join(name))?));
    if written.is_err() {
        let _ = fs::remove_file(&partial);
    }
    written
}

/// Exports the checkpoint of `source` to `out` in the `Q8_0` layout. Files
/// already in `out` are replaced only when an earlier export wrote them.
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
    check_output(out)?;
    let mut sides = Vec::new();
    let mut extra = Vec::new();
    for side in SIDE_FILES {
        match pollster::block_on(read_optional(&source, side))? {
            Some(bytes) => sides.push((*side, bytes)),
            None if fs::symlink_metadata(out.join(side)).is_ok() => extra.push(*side),
            None => {}
        }
    }
    check_leftovers(out, &extra, base)?;
    fs::create_dir_all(out)?;
    let path = out.join(WEIGHTS);
    write_file(out, WEIGHTS, |file| {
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
        Ok(())
    })?;
    for (side, bytes) in sides {
        // `1_Pooling/config.json` has a directory of its own.
        let (dir, name) = match side.rsplit_once('/') {
            Some((dir, name)) => (out.join(dir), name),
            None => (out.to_owned(), side),
        };
        fs::create_dir_all(&dir)?;
        write_file(&dir, name, |file| Ok(file.write_all(&bytes)?))?;
    }
    if owns_readme(out) {
        write_file(out, README, |file| {
            Ok(file.write_all(readme(base).as_bytes())?)
        })?;
    } else {
        eprintln!("kept the README.md of {}", out.display());
    }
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
    check_not_source(&located.dir, &args.output)?;
    let source = open_source(&located.dir)?;
    eprintln!("exporting {} to {}", located.id, args.output.display());
    let report = export(source, &args.output, &located.id)?;
    println!(
        "{}: {} matrices in Q8_0, {} other tensors kept; {} ({} as stored before, {} in f32)",
        args.output.join(WEIGHTS).display(),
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

    /// A checkpoint of one 4x64 matrix.
    fn one_matrix() -> Vec<u8> {
        let w: Vec<f32> = (0..4 * 64).map(|i| i as f32).collect();
        safetensors(&[("model.layers.0.mlp.up_proj.weight", &[4, 64], &w)])
    }

    /// A GGUF file of one 1x32 matrix in Q8_0.
    fn gguf_q8_0() -> Vec<u8> {
        let name = b"output.weight";
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(1u64.to_le_bytes()); // tensors
        file.extend(1u64.to_le_bytes()); // metadata
        let mut string = |text: &[u8], kind: &[u8]| {
            file.extend((text.len() as u64).to_le_bytes());
            file.extend(text);
            file.extend(kind);
        };
        string(b"general.architecture", &8u32.to_le_bytes()); // a string
        string(b"test", &[]);
        string(name, &[]);
        file.extend(2u32.to_le_bytes()); // dimensions
        file.extend(32u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(8u32.to_le_bytes()); // Q8_0
        file.extend(0u64.to_le_bytes()); // offset
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend([0; 34]);
        file
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("webslm-export-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run_export(source: &Path, output: &Path) -> CliResult {
        run(ExportArgs {
            repo: source.display().to_string(),
            quant: WeightFormat::Q8_0,
            output: output.to_owned(),
            file: None,
        })
    }

    /// Every file under `dir` with its contents.
    fn contents(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut files: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .map(|p| (p.clone(), fs::read(p).unwrap()))
            .collect();
        files.sort();
        files
    }

    #[test]
    fn an_export_never_overwrites_its_source() {
        let root = temp_dir("source");
        let source = root.join("model");
        fs::create_dir_all(source.join("sub")).unwrap();
        fs::write(source.join("model.safetensors"), one_matrix()).unwrap();
        fs::write(source.join("config.json"), "{\"model_type\": \"llama\"}").unwrap();
        fs::write(source.join("README.md"), "mine").unwrap();
        let before = contents(&source);
        let mut same = vec![
            source.clone(),
            source.join("."),
            source.join("sub").join(".."),
        ];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&source, root.join("link")).unwrap();
            same.push(root.join("link"));
        }
        // Where file names ignore case.
        if root.join("MODEL").exists() {
            same.push(root.join("MODEL"));
        }
        for output in same {
            let result = run_export(&source, &output);
            assert_eq!(contents(&source), before, "{}", output.display());
            let message = result.unwrap_err().to_string();
            assert!(message.contains("overwrite the source"), "{message}");
        }
        // An export is not exported onto itself either.
        let out = root.join("out");
        run_export(&source, &out).unwrap();
        let before = contents(&out);
        assert!(run_export(&out, &out).is_err());
        assert_eq!(contents(&out), before);
        // A directory inside the source is not the source, and can be used again.
        for _ in 0..2 {
            run_export(&source, &source.join("q8")).unwrap();
        }
        // Weights that are a link into the output directory.
        #[cfg(unix)]
        {
            let linked = root.join("linked");
            fs::create_dir_all(&linked).unwrap();
            std::os::unix::fs::symlink(
                out.join("model.safetensors"),
                linked.join("model.safetensors"),
            )
            .unwrap();
            fs::write(linked.join("config.json"), "{\"other\": 1}").unwrap();
            assert!(run_export(&linked, &out).is_err());
            assert_eq!(contents(&out), before);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_export_replaces_only_an_earlier_export() {
        let root = temp_dir("output");
        let source = root.join("model");
        fs::create_dir_all(&source).unwrap();
        fs::write(source.join("model.safetensors"), one_matrix()).unwrap();
        fs::write(source.join("config.json"), "{\"model_type\": \"llama\"}").unwrap();
        // Files of someone else.
        for name in [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "model.safetensors.index.json",
        ] {
            let out = root.join(format!("other-{name}"));
            fs::create_dir_all(&out).unwrap();
            fs::write(out.join(name), "mine").unwrap();
            let result = run_export(&source, &out);
            assert_eq!(contents(&out), [(out.join(name), b"mine".to_vec())]);
            let message = result.unwrap_err().to_string();
            assert!(message.contains(name), "{message}");
        }
        // Unrelated files stay, a README.md too; an export runs again.
        let out = root.join("out");
        fs::create_dir_all(&out).unwrap();
        for name in ["README.md", "notes.txt", "model.safetensors.partial"] {
            fs::write(out.join(name), "mine").unwrap();
        }
        for _ in 0..2 {
            run_export(&source, &out).unwrap();
            for name in ["README.md", "notes.txt", "model.safetensors.partial"] {
                assert_eq!(fs::read(out.join(name)).unwrap(), b"mine", "{name}");
            }
        }
        assert_eq!(contents(&out).len(), 5);
        // The files next to someone's Q8_0 GGUF file are not an export's.
        let gguf = root.join("gguf");
        fs::create_dir_all(&gguf).unwrap();
        fs::write(gguf.join("m-Q8_0.gguf"), gguf_q8_0()).unwrap();
        let opened = pollster::block_on(Checkpoint::open(LocalDirSource::new(&gguf))).unwrap();
        assert_eq!(opened.prequantized_format(), Some(WeightFormat::Q8_0));
        fs::write(gguf.join("config.json"), "mine").unwrap();
        for source in [&source, &gguf.join("m-Q8_0.gguf")] {
            let message = run_export(source, &gguf).unwrap_err().to_string();
            assert!(message.contains("config.json"), "{message}");
            assert_eq!(fs::read(gguf.join("config.json")).unwrap(), b"mine");
            assert_eq!(contents(&gguf).len(), 2);
        }
        // What a killed export left goes, not what a running one writes.
        let left = out.join("model.safetensors.1.partial");
        let running = out.join("model.safetensors.2.partial");
        fs::write(&left, "x").unwrap();
        let held = File::create(&running).unwrap();
        held.lock().unwrap();
        run_export(&source, &out).unwrap();
        assert!(!left.exists() && running.exists());
        drop(held);
        fs::remove_file(&running).unwrap();
        // The README.md of an earlier export is its own.
        fs::write(out.join("README.md"), readme("org/older")).unwrap();
        run_export(&source, &out).unwrap();
        let text = fs::read_to_string(out.join("README.md")).unwrap();
        assert!(text.contains("base_model: model"), "{text}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn files_of_another_model_do_not_stay_next_to_an_export() {
        let root = temp_dir("leftovers");
        for (model, template) in [("first", true), ("second", false)] {
            let source = root.join(model);
            fs::create_dir_all(&source).unwrap();
            fs::write(source.join("model.safetensors"), one_matrix()).unwrap();
            fs::write(source.join("config.json"), "{\"model_type\": \"llama\"}").unwrap();
            if template {
                fs::write(source.join("chat_template.jinja"), model).unwrap();
            }
        }
        let out = root.join("out");
        run_export(&root.join("first"), &out).unwrap();
        let before = contents(&out);
        // Refused before anything is written, and nothing is deleted.
        let message = run_export(&root.join("second"), &out)
            .unwrap_err()
            .to_string();
        assert!(message.contains("chat_template.jinja"), "{message}");
        assert_eq!(contents(&out), before);
        // The same model again: a file added to its export stays.
        fs::remove_file(root.join("first").join("chat_template.jinja")).unwrap();
        run_export(&root.join("first"), &out).unwrap();
        assert_eq!(contents(&out), before);
        fs::remove_file(out.join("chat_template.jinja")).unwrap();
        run_export(&root.join("second"), &out).unwrap();
        let _ = fs::remove_dir_all(&root);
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
        // What an encoder and a vision-language model read besides.
        let settings = [
            "modules.json",
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "preprocessor_config.json",
        ];
        for name in settings {
            source.insert(name, name.as_bytes().to_vec());
        }
        let out = std::env::temp_dir().join(format!("webslm-export-{}", std::process::id()));
        let report = export(&source, &out, "org/model").unwrap();
        assert_eq!((report.quantized, report.kept), (1, 1));
        assert_eq!(report.source_bytes, (4 * 64 + 2) * 4);
        assert!(out.join("config.json").is_file() && out.join("README.md").is_file());
        for name in settings {
            assert_eq!(fs::read(out.join(name)).ok(), Some(name.into()), "{name}");
        }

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
