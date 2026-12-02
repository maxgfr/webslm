# A custom architecture on webslm

A Rust crate that runs [maxgfr/neoteny](https://github.com/maxgfr/neoteny)'s
Poucet on webslm's public API, from Poucet's own GGUF file
(`general.architecture = "poucet"`), without changing webslm:

- **The backbone** is a llama decoder under Poucet's tensor names
  (`tok_emb.weight`, `blk.{i}.attn.q.weight`, `out_norm.weight`...).
  `PoucetFamily` describes them in a `DecoderLayout` and `register()` adds
  the family to webslm, so `LanguageModel::load` on a `GgufSource` runs the
  file like any checkpoint: its Q8_0 blocks kept as they are, CPU or GPU,
  generation, sessions. The hyperparameters come from the file's
  llama.cpp-style keys (`poucet.embedding_length`, `poucet.block_count`...).
- **The port** (the read-out of Poucet's memory) is not a decoder block:
  `Port` builds it from webslm's public blocks (`RmsNorm`, `Linear`, loaded
  through a `Loader`) and computes it on the backend from the hidden state
  of the reader blocks (`ForwardOptions::hidden_states`).

```rust
let poucet = Poucet::load(LocalDirSource::new(dir), "poucet-30-demo.q8_0.gguf", CpuBackend, &options).await?;
let mut state = poucet.new_state()?;
let out = poucet.forward(&mut state, &ids).await?; // logits, hidden states, ρ, addresses, queries
```

## Tests

`tests/poucet.rs` runs the published `maxgfr/poucet-demo` model (commit
`fbc1c5b4663844970923a83eccb2e2b7b69a8181`) from
`fixtures/cache/maxgfr__poucet-demo/` and is skipped without it:

```sh
dir=fixtures/cache/maxgfr__poucet-demo; mkdir -p $dir
for f in config.json tokenizer.json model.safetensors poucet-30-demo.q8_0.gguf; do
  curl -fL -o $dir/$f https://huggingface.co/maxgfr/poucet-demo/resolve/fbc1c5b4663844970923a83eccb2e2b7b69a8181/$f
done
cargo test -p webslm-example-custom-architecture -- --nocapture
```

- Against neoteny's own engine (`crates/poucet-engine` at commit
  `d48809b7694312d5d08d2b95c4ab88d9cc69c611`, f32 on the file's weights;
  its outputs are in `tests/fixtures/poucet_reference.json`): the same
  token ids, the same argmax at every position, last-position logits
  within 8e-6, the reader hidden state within 1e-6, the port's ρ, addresses
  and queries within 2e-6 (Q8_0 weights, f32 activations).
- Against the f32 export of the same model in the repository
  (`model.safetensors`, a plain llama checkpoint): the 57 matrices of the
  GGUF file are the Q8_0 blocks webslm makes from it, so both load as the
  same model, with the same logits bit for bit; the GGUF file reads 33.4 MB
  where the export reads 120.1 MB.
