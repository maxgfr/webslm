#!/usr/bin/env python3
"""Markdown table of `webslm bench` results next to `llama-bench` ones.

Used by `.github/workflows/bench.yml`; standard library only.

    report.py --runner "x86_64, 4 vCPU" --webslm webslm.jsonl --llama llama.jsonl [--out bench.md]

`webslm.jsonl` holds one `webslm bench` JSON line per run, whose `model` is
the label of the checkpoint (its directory name). `llama.jsonl` holds the
`llama-bench -o jsonl` lines of GGUF files named `<label>-<TYPE>.gguf`.
Each webslm format is compared with the closest llama.cpp type: q8_0 with
Q8_0, and the 4-bit formats (q4_0, and webslm's default q4, `q4_0_16`)
with Q4_0.
"""

import argparse
import json
import os
import sys

# webslm format -> llama.cpp type it is compared with.
LLAMA_TYPE = {"q8_0": "Q8_0", "q4_0": "Q4_0", "q4_0_16": "Q4_0"}
# Row order of the formats.
ORDER = ["q8_0", "q4_0_16", "q4_0"]


def read_jsonl(path):
    rows = []
    if path is None or not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"skipping a malformed line of {path}: {line[:80]}", file=sys.stderr)
    return rows


def llama_index(rows):
    """(label, type, threads) -> {"pp": tok/s, "tg": tok/s}."""
    index = {}
    for row in rows:
        name = os.path.basename(row.get("model_filename", ""))
        if not name.endswith(".gguf") or "-" not in name:
            continue
        label, kind = name[: -len(".gguf")].rsplit("-", 1)
        key = (label, kind.upper(), int(row.get("n_threads", 0)))
        entry = index.setdefault(key, {})
        speed = float(row.get("avg_ts", 0.0))
        if int(row.get("n_gen", 0)) > 0:
            entry["tg"] = speed
        elif int(row.get("n_prompt", 0)) > 0:
            entry["pp"] = speed
    return index


def fmt(value):
    return "-" if value is None else f"{value:,.1f}"


def ratio(ours, theirs):
    if ours is None or not theirs:
        return "-"
    return f"{ours / theirs:.2f}x"


def table(runner, webslm_rows, llama_rows):
    llama = llama_index(llama_rows)
    order = {q: i for i, q in enumerate(ORDER)}
    webslm_rows = sorted(
        webslm_rows,
        key=lambda r: (r.get("model", ""), order.get(r.get("quant"), 99), r.get("threads", 0)),
    )
    lines = [
        f"### {runner}",
        "",
        "| Model | webslm format | Threads | webslm prefill | webslm decode | llama.cpp type | llama.cpp prefill | llama.cpp decode | prefill ratio | decode ratio |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in webslm_rows:
        label, quant, threads = row.get("model", "?"), row.get("quant", "?"), int(row.get("threads", 0))
        kind = LLAMA_TYPE.get(quant)
        theirs = llama.get((label, kind, threads), {}) if kind else {}
        pp, tg = row.get("prefill_tok_s"), row.get("decode_tok_s")
        lines.append(
            f"| {label} | {quant} | {threads} | {fmt(pp)} | {fmt(tg)} | {kind or '-'} | "
            f"{fmt(theirs.get('pp'))} | {fmt(theirs.get('tg'))} | {ratio(pp, theirs.get('pp'))} | "
            f"{ratio(tg, theirs.get('tg'))} |"
        )
    if not webslm_rows:
        lines.append("| (no webslm results) | | | | | | | | | |")
    prompt = next((r.get("prompt_tokens") for r in webslm_rows), "?")
    decode = next((r.get("decode_tokens") for r in webslm_rows), "?")
    lines += [
        "",
        f"Tokens per second: prefill of a {prompt}-token prompt, then {decode} decoded tokens "
        "(best of 3 runs for webslm, mean of 3 for llama-bench). Ratios above 1 mean webslm is faster.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, help="heading, e.g. 'x86_64, 4 vCPU'")
    parser.add_argument("--webslm", required=True)
    parser.add_argument("--llama")
    parser.add_argument("--out")
    args = parser.parse_args()
    text = table(args.runner, read_jsonl(args.webslm), read_jsonl(args.llama))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
