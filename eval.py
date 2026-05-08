from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from snapkv import CudaTimer, FlopEstimator, SnapKVCompressor, SnapKVConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Pythia-70M baseline and SnapKV.")
    parser.add_argument("--model-path", type=Path, default=Path("pythia-70m"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--prefill-tokens", type=int, default=1536)
    parser.add_argument("--num-sequences", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--wikitext-split", default="test")
    parser.add_argument("--snapkv-capacity", type=int, default=256)
    parser.add_argument("--snapkv-window", type=int, default=64)
    parser.add_argument("--snapkv-kernel", type=int, default=7)
    parser.add_argument("--snapkv-pooling", choices=["avgpool", "maxpool", "none"], default="avgpool")
    parser.add_argument(
        "--snapkv-score",
        choices=["recent", "keynorm", "attention"],
        default="recent",
        help=(
            "recent is fastest, keynorm is a cheap importance approximation, "
            "attention is closest to original SnapKV scoring but has higher TTFT overhead."
        ),
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["sdpa", "eager"],
        default="sdpa",
        help="Use sdpa for faster baseline/decode; SnapKV prefill temporarily uses eager to obtain attentions.",
    )
    parser.add_argument(
        "--compress-interval",
        type=int,
        default=64,
        help="Recompress every N decode tokens; 0 disables decode recompression.",
    )
    parser.add_argument("--no-tf32", action="store_true", help="Disable TF32 matmul on CUDA.")
    parser.add_argument("--output-json", type=Path, default=Path("eval_results.json"))
    return parser.parse_args()


def resolve_dtype(name: str, device: torch.device) -> torch.dtype | str:
    if name == "auto":
        # This local Pythia-70M checkpoint has very large logits. float16
        # produced NaNs in testing, while bfloat16 gave finite but badly
        # quantized losses. Use float32 by default for trustworthy PPL.
        return torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def read_pg19(data_dir: Path) -> str:
    pg_dir = data_dir / "pg19"
    sample = pg_dir / "validation_sample.jsonl"
    if sample.exists():
        texts: list[str] = []
        with sample.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)["text"])
        return "\n\n".join(texts)

    raw_dir = pg_dir / "raw"
    files = sorted(raw_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No PG-19 text found under {pg_dir}")
    return "\n\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in files)


def read_wikitext(data_dir: Path, split: str) -> str:
    ds = load_from_disk(str(data_dir / "wikitext-103-raw-v1"))[split]
    texts = [row["text"] for row in ds if row["text"].strip()]
    return "\n\n".join(texts)


def make_sequences(tokenizer, text: str, seq_len: int, num_sequences: int) -> list[torch.Tensor]:
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if ids.numel() < seq_len:
        raise ValueError(f"Dataset has only {ids.numel()} tokens, need at least {seq_len}")

    sequences = []
    stride = max(seq_len, (ids.numel() - seq_len) // max(num_sequences, 1))
    for i in range(num_sequences):
        start = min(i * stride, ids.numel() - seq_len)
        sequences.append(ids[start : start + seq_len].clone())
    return sequences


def nll_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(logits.float(), target, reduction="sum")
    if not torch.isfinite(loss):
        raise RuntimeError(
            "Non-finite loss detected. Try --dtype bfloat16 or --dtype float32; "
            "this local Pythia checkpoint produced NaN logits with float16 in testing."
        )
    return loss


def nll_from_batch_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(logits.float(), target, reduction="sum")
    if not torch.isfinite(loss):
        raise RuntimeError(
            "Non-finite loss detected. Try --dtype float32; this local Pythia checkpoint "
            "produced unreliable losses with reduced precision in testing."
        )
    return loss


@torch.inference_mode()
def warmup_model(model, tokenizer, device: torch.device) -> None:
    ids = tokenizer("Warmup text for cache evaluation.", return_tensors="pt").input_ids.to(device)
    fast_attn_impl = getattr(model.config, "_attn_implementation", None)
    for output_attentions in (False, True):
        if output_attentions:
            model.config._attn_implementation = "eager"
        out = model(ids, use_cache=True, output_attentions=output_attentions)
        next_id = ids[:, -1:]
        model(
            next_id,
            past_key_values=out.past_key_values,
            position_ids=torch.tensor([[ids.shape[1] - 1]], device=device),
            use_cache=True,
            output_attentions=output_attentions,
        )
        if fast_attn_impl is not None:
            model.config._attn_implementation = fast_attn_impl
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate_sequence(
    model,
    tokens: torch.Tensor,
    prefill_tokens: int,
    use_snapkv: bool,
    snapkv: SnapKVCompressor | None,
    device: torch.device,
    snapkv_score: str = "keynorm",
) -> dict[str, float]:
    tokens = tokens.to(device)
    prompt_len = min(prefill_tokens, tokens.numel() - 1)
    output_tokens = tokens.numel() - prompt_len
    if output_tokens <= 0:
        raise ValueError("seq-len must be larger than prefill-tokens")

    input_ids = tokens[:prompt_len].unsqueeze(0)
    flop = FlopEstimator(model.config)
    losses: list[torch.Tensor] = []
    decode_times: list[float] = []
    fast_attn_impl = getattr(model.config, "_attn_implementation", None)

    with CudaTimer(device) as timer:
        need_attention_scores = use_snapkv and snapkv_score == "attention"
        if need_attention_scores:
            model.config._attn_implementation = "eager"
        out = model(
            input_ids=input_ids,
            use_cache=True,
            output_attentions=need_attention_scores,
        )
        cache = out.past_key_values
        if use_snapkv and snapkv is not None:
            if snapkv_score == "recent":
                snapkv.compress_recent(cache)
            else:
                snapkv.compress(cache, out.attentions)
        if fast_attn_impl is not None:
            model.config._attn_implementation = fast_attn_impl
    ttft = timer.elapsed
    flop.add_forward(prompt_len, prompt_len)

    # First output token is predicted by the final prefill position.
    losses.append(nll_from_logits(out.logits[:, -1, :], tokens[prompt_len].view(1).to(device)))

    for absolute_pos in range(prompt_len, tokens.numel() - 1):
        current = tokens[absolute_pos].view(1, 1).to(device)
        target = tokens[absolute_pos + 1].view(1).to(device)
        position_ids = torch.tensor([[absolute_pos]], device=device, dtype=torch.long)
        kv_len = cache.get_seq_length() + 1
        step_index = absolute_pos - prompt_len + 1
        request_attentions = (
            use_snapkv
            and snapkv is not None
            and snapkv_score == "attention"
            and snapkv.config.compress_interval > 0
            and step_index % snapkv.config.compress_interval == 0
        )

        with CudaTimer(device) as step_timer:
            out = model(
                input_ids=current,
                past_key_values=cache,
                position_ids=position_ids,
                use_cache=True,
                output_attentions=request_attentions,
            )
            cache = out.past_key_values
            if request_attentions:
                snapkv.compress(cache, out.attentions)
            elif use_snapkv and snapkv is not None and snapkv.config.compress_interval > 0:
                if step_index % snapkv.config.compress_interval == 0 and snapkv_score == "recent":
                    snapkv.compress_recent(cache)
        decode_times.append(step_timer.elapsed)
        flop.add_forward(1, kv_len)
        losses.append(nll_from_logits(out.logits[:, -1, :], target))

    total_decode_time = sum(decode_times)
    total_time = ttft + total_decode_time
    nll = torch.stack(losses).sum().item()
    ppl = math.exp(min(nll / output_tokens, 50.0))

    return {
        "ppl": ppl,
        "ttft_s": ttft,
        "tpot_s": total_decode_time / max(len(decode_times), 1),
        "throughput_tok_s": output_tokens / max(total_time, 1e-12),
        "flops_total": flop.total,
        "flops_avg": flop.average,
        "tokens": float(output_tokens),
    }


@torch.inference_mode()
def evaluate_batch(
    model,
    sequences: list[torch.Tensor],
    prefill_tokens: int,
    use_snapkv: bool,
    snapkv: SnapKVCompressor | None,
    device: torch.device,
    snapkv_score: str = "keynorm",
) -> dict[str, float]:
    tokens = torch.stack(sequences, dim=0).to(device)
    batch_size, seq_len = tokens.shape
    prompt_len = min(prefill_tokens, seq_len - 1)
    output_per_sequence = seq_len - prompt_len
    output_tokens = batch_size * output_per_sequence
    if output_per_sequence <= 0:
        raise ValueError("seq-len must be larger than prefill-tokens")

    flop = FlopEstimator(model.config)
    losses: list[torch.Tensor] = []
    decode_times: list[float] = []
    fast_attn_impl = getattr(model.config, "_attn_implementation", None)

    with CudaTimer(device) as timer:
        need_attention_scores = use_snapkv and snapkv_score == "attention"
        if need_attention_scores:
            model.config._attn_implementation = "eager"
        out = model(
            input_ids=tokens[:, :prompt_len],
            use_cache=True,
            output_attentions=need_attention_scores,
        )
        cache = out.past_key_values
        if use_snapkv and snapkv is not None:
            if snapkv_score == "recent":
                snapkv.compress_recent(cache)
            else:
                snapkv.compress(cache, out.attentions)
        if fast_attn_impl is not None:
            model.config._attn_implementation = fast_attn_impl
    ttft = timer.elapsed
    flop.add_forward(prompt_len, prompt_len, batch_size=batch_size)

    losses.append(nll_from_batch_logits(out.logits[:, -1, :], tokens[:, prompt_len]))

    for absolute_pos in range(prompt_len, seq_len - 1):
        current = tokens[:, absolute_pos].view(batch_size, 1)
        target = tokens[:, absolute_pos + 1]
        position_ids = torch.full((batch_size, 1), absolute_pos, device=device, dtype=torch.long)
        kv_len = cache.get_seq_length() + 1
        step_index = absolute_pos - prompt_len + 1
        request_attentions = (
            use_snapkv
            and snapkv is not None
            and snapkv_score == "attention"
            and snapkv.config.compress_interval > 0
            and step_index % snapkv.config.compress_interval == 0
        )

        with CudaTimer(device) as step_timer:
            out = model(
                input_ids=current,
                past_key_values=cache,
                position_ids=position_ids,
                use_cache=True,
                output_attentions=request_attentions,
            )
            cache = out.past_key_values
            if request_attentions:
                snapkv.compress(cache, out.attentions)
            elif use_snapkv and snapkv is not None and snapkv.config.compress_interval > 0:
                if step_index % snapkv.config.compress_interval == 0 and snapkv_score == "recent":
                    snapkv.compress_recent(cache)
        decode_times.append(step_timer.elapsed)
        flop.add_forward(1, kv_len, batch_size=batch_size)
        losses.append(nll_from_batch_logits(out.logits[:, -1, :], target))

    total_decode_time = sum(decode_times)
    total_time = ttft + total_decode_time
    nll = torch.stack(losses).sum().item()
    ppl = math.exp(min(nll / output_tokens, 50.0))

    return {
        "ppl": ppl,
        "ttft_s": ttft,
        "tpot_s": total_decode_time / max(len(decode_times), 1),
        "throughput_tok_s": output_tokens / max(total_time, 1e-12),
        "flops_total": flop.total,
        "flops_avg": flop.average,
        "tokens": float(output_tokens),
    }


def merge_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    total_tokens = sum(item["tokens"] for item in items)
    weighted_nll = sum(math.log(item["ppl"]) * item["tokens"] for item in items)
    return {
        "ppl": math.exp(weighted_nll / max(total_tokens, 1.0)),
        "ttft_s": sum(item["ttft_s"] for item in items) / len(items),
        "tpot_s": sum(item["tpot_s"] for item in items) / len(items),
        "throughput_tok_s": sum(item["throughput_tok_s"] for item in items) / len(items),
        "flops_total": sum(item["flops_total"] for item in items),
        "flops_avg": sum(item["flops_avg"] for item in items) / len(items),
        "tokens": total_tokens,
    }


def format_flops(value: float) -> str:
    units = [("PFLOPs", 1e15), ("TFLOPs", 1e12), ("GFLOPs", 1e9), ("MFLOPs", 1e6)]
    for name, scale in units:
        if value >= scale:
            return f"{value / scale:.3f} {name}"
    return f"{value:.0f} FLOPs"


def print_table(results: list[dict[str, Any]]) -> None:
    headers = [
        "dataset",
        "mode",
        "ppl",
        "TTFT(s)",
        "TPOT(s)",
        "throughput(tok/s)",
        "total FLOPs",
        "avg FLOPs/token",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in results:
        print(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["mode"],
                    f"{row['ppl']:.4f}",
                    f"{row['ttft_s']:.4f}",
                    f"{row['tpot_s']:.4f}",
                    f"{row['throughput_tok_s']:.2f}",
                    format_flops(row["flops_total"]),
                    format_flops(row["flops_avg"]),
                ]
            )
            + " |"
        )


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    if not args.model_path.is_absolute():
        args.model_path = script_dir / args.model_path
    if not args.data_dir.is_absolute():
        args.data_dir = script_dir / args.data_dir
    if not args.output_json.is_absolute():
        args.output_json = script_dir / args.output_json

    if args.prefill_tokens >= args.seq_len:
        raise ValueError("--prefill-tokens must be smaller than --seq-len")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = not args.no_tf32
        torch.backends.cudnn.allow_tf32 = not args.no_tf32

    dtype = resolve_dtype(args.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
    ).to(device)
    model.eval()
    warmup_model(model, tokenizer, device)

    datasets = {
        "pg-19": read_pg19(args.data_dir),
        "wikitext": read_wikitext(args.data_dir, args.wikitext_split),
    }
    snapkv_config = SnapKVConfig(
        max_capacity=args.snapkv_capacity,
        window_size=args.snapkv_window,
        kernel_size=args.snapkv_kernel,
        pooling=args.snapkv_pooling,
        compress_interval=args.compress_interval,
    )

    results: list[dict[str, Any]] = []
    for dataset_name, text in datasets.items():
        sequences = make_sequences(tokenizer, text, args.seq_len, args.num_sequences)
        for mode, enabled in [("baseline", False), ("snapkv", True)]:
            snapkv = SnapKVCompressor(snapkv_config) if enabled else None
            row = evaluate_batch(
                model,
                sequences,
                args.prefill_tokens,
                enabled,
                snapkv,
                device,
                snapkv_score=args.snapkv_score,
            )
            row["dataset"] = dataset_name
            row["mode"] = mode
            results.append(row)

    print_table(results)
    serializable = [
        {key: (float(value) if isinstance(value, (int, float)) else value) for key, value in row.items()}
        for row in results
    ]
    args.output_json.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON results to {args.output_json}")


if __name__ == "__main__":
    main()
