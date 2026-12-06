#!/usr/bin/env python3
"""Reference System One outputs from a local llama.cpp llama-server.

For exact comparisons, expand the pinned BF16 GGUF to F32 without changing
weight values, including the one-dimensional scorer (llama-quantize leaves
that vector in BF16). With llama.cpp's gguf-py on PYTHONPATH:
  uv run --with numpy --with tqdm --with pyyaml --with sentencepiece python scripts/fixtures/make_decision_gguf_fixtures.py \
    laya --expand-f32 INPUT OUTPUT
Oscar is converted directly with llama.cpp's convert_hf_to_gguf.py --outtype f32.
Run llama-server build b13026 with --embedding, a context and batch of at
least 512, --device none -ngl 0 -fa off --no-op-offload. For the separate
Q8_0 fixtures run the published Q8_0 files with Metal (-ngl 99, its default
flash attention) and pass --q8. Then run:
  python3 scripts/fixtures/make_decision_gguf_fixtures.py laya http://127.0.0.1:8080
The small output fixture contains no model weights.
"""
import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "oscar": ("mgoeckel/oscar-1-17m", "a443c18107534cb3148941de601e15a89a2c6da3", "oscar-1-17m-f32.gguf"),
    "laya": ("ggml-org/Laya-GGUF", "83d83a173ecc9a04c5360f3a051e82d498c19b69", "Laya-BF16.gguf"),
    "julia": ("ggml-org/Julia-1-GGUF", "28ada03933a77bd332c197dc86fc2cb24e43b8f9", "Julia-1-BF16.gguf"),
}
STATE = "A parcel arrived damaged. The customer wants a replacement before Friday."
QUESTIONS = [
    dict(type="choice", question="What is the requested remedy?", options=["refund", "replacement"]),
    dict(type="choice", question="What is the requested remedy?", options=["refund", "replacement", "tracking", "cancel"]),
    dict(type="choice", question="Which team should handle this?", options=["billing", "delivery", "sales", "support", "legal", "returns", "fraud"]),
    dict(type="choice", question="Which topic is this?", options=["billing", "delivery", "sales", "support", "legal", "returns", "fraud", "security", "accounts", "technical", "other"]),
    dict(type="score", question="How urgent is the request?", options=["low", "medium", "high"]),
    dict(type="noul", question="Is the parcel damaged?"),
]

def expand_f32(source, output):
    """Stream exactly expanded BF16/F32 tensors into a reference GGUF."""
    import gguf
    import numpy as np
    reader = gguf.GGUFReader(source, "r")
    architecture = reader.get_field("general.architecture").contents()
    writer = gguf.GGUFWriter(output, architecture, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        value = 0 if field.name == "general.file_type" else field.contents()
        if value is not None:
            writer.add_key_value(field.name, value, kind,
                sub_type=field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
    def expanded(tensor):
        if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
            return tensor.data
        if tensor.tensor_type != gguf.GGMLQuantizationType.BF16:
            raise ValueError(f"unexpected reference dtype {tensor.tensor_type}")
        return np.ascontiguousarray(gguf.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
    for tensor in reader.tensors:
        shape = tuple(int(d) for d in reversed(tensor.shape))
        writer.add_tensor_info(tensor.name, shape, np.dtype("float32"), int(tensor.n_elements) * 4,
                               gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in reader.tensors:
        writer.write_tensor_data(expanded(tensor), tensor_endianess=reader.endianess)
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("url", nargs="?")
    parser.add_argument("--expand-f32", nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--q8", action="store_true", help="use the Q8_0 checkpoint instead of BF16")
    args = parser.parse_args()
    if args.expand_f32:
        expand_f32(*args.expand_f32)
        return
    if not args.url:
        parser.error("url or --expand-f32 is required")
    repo, revision, file = MODELS[args.model]
    if args.q8:
        file = file.replace("BF16", "Q8_0")
    questions = {}
    for i, q in enumerate(QUESTIONS):
        wire = dict(type=q["type"], instructions=q["question"])
        if q["type"] == "choice":
            wire["criteria"] = dict.fromkeys(q["options"])
        elif q["type"] == "score":
            wire["criteria"] = q["options"]
        questions[str(i)] = wire
    body = json.dumps(dict(state=STATE, questions=questions)).encode()
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/systemone", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        answers = json.load(response)["answers"]
    probabilities = []
    for i, q in enumerate(QUESTIONS):
        answer = answers[str(i)]
        if q["type"] == "noul":
            probabilities.append([1 - answer["noul"], answer["noul"]])
        else:
            keys = q["options"] if q["type"] == "choice" else map(str, range(len(q["options"])))
            probabilities.append([answer["probabilities"][key] for key in keys])
    reference = "llama.cpp b13026 (4f96610ea), "
    reference += "Metal, native Q8_0 kernels" if args.q8 else "CPU, F32 weights/activations, no offloading or flash attention"
    data = dict(repo=repo, revision=revision, file=file, reference=reference, state=STATE,
                questions=QUESTIONS, probabilities=probabilities)
    (ROOT / "fixtures/golden" / f"decision_{args.model}_gguf{'_q8' if args.q8 else ''}.json").write_text(json.dumps(data, indent=2) + "\n")

if __name__ == "__main__":
    main()
