# A synthetic custom architecture

This example shows two ways to extend webslm without modifying its crates:

- Register a decoder through `ModelFamily` and `DecoderLayout`. The loader
  discovers the family through the GGUF architecture, retains custom tensor
  names, and provides ordinary language-model decoding and KV-cache reuse.
- Load a separate head with `Checkpoint`, `Loader`, `Linear`, `LayerNorm`
  and `RmsNorm`. Capture decoder residual states using
  `ForwardOptions::hidden_states` and pass them to the head. It uses the
  backend's RoPE, bidirectional attention and GELU before a pooled read-out.

The tests generate a small, deterministic GGUF checkpoint in memory and run:

```sh
cargo test -p webslm-example-custom-architecture
```

No external model, network, or cached fixture is needed. The tests cover
registration, GGUF metadata and tokenizer, hidden states and logits, incremental
decoding, Q8_0 loading versus quantization at load time, and the custom head's
numerics against an independent reference. The same reference runs on the GPU
when an adapter is present; WASI runs the CPU cases.

This replaces the research-specific Poucet and skycmd examples, whose model
formats belong to [neoteny](https://github.com/maxgfr/neoteny) and
[skycmd](https://github.com/maxgfr/skycmd). Their format-specific weights and
benchmarks are not required to test the generic public API.
