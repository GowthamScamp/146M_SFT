"""Text-generation inference for the 146M GPT model trained by Train.py.

Features
--------
- Loads safetensors training checkpoints (model_*.safetensors) or legacy .pt files.
- KV-cache accelerated autoregressive generation (prefill once, decode one token at a time).
- Streaming token-by-token output to stdout.
- Top-k + top-p (nucleus) sampling, temperature, optional repetition penalty.
- Multiple samples per prompt (--num_samples).
- Honors the GPT-2 <|endoftext|> token as EOS.

______________________________________________________________________________________________________________

Example
-------
    python3 infer.py --checkpoint log_146m_muon \\
        --prompt "General relativity is" --max_new_tokens 200 --temperature 0.8
-------
    
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import tiktoken
import torch
from safetensors import safe_open

from Train import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_METADATA_KEY,
    GPT,
    GPTConfig,
    clean_state_dict_keys,
    config_from_checkpoint,
    get_autocast,
    load_checkpoint,
    resolve_amp_dtype,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
DEFAULT_CHECKPOINT = r"C:\Users\Gowtham\Documents\APP\Office\MODEL_146M\sft_model_056250.safetensors"
DEFAULT_PROMPT = (
"""

Energy is really a conserved quantity that arises from the symmetries of physical law. Emmy Noether proved in 1915 that every continuous symmetry of a physical system corresponds to a conserved quantity. The laws of physics don't change with time (time-translation symmetry), and the conserved quantity corresponding to that symmetry is what we call energy. This is Noether's theorem, and it's the deepest answer to "what is energy."
"""
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run text inference with a trained 146M GPT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="Checkpoint file OR directory. If a directory is passed, the latest "
             "model_*.safetensors/.pt inside it is loaded.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Read the prompt from a text file instead of --prompt.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--num_samples", type=int, default=1,
                        help="Number of independent completions to generate per prompt.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=50,
                        help="Keep only the top-k logits (0 = disabled).")
    parser.add_argument("--top_p", type=float, default=0.90,
                        help="Nucleus sampling threshold (1.0 = disabled).")
    parser.add_argument("--repetition_penalty", type=float, default=1.15,
                        help="Penalize tokens already in the context (>1 suppresses repeats, 1.0 = off).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility. Default: random per-run "
                             "(use a fixed value to reproduce a specific completion).")
    parser.add_argument("--no_stream", action="store_true",
                        help="Disable token-by-token streaming output.")
    parser.add_argument("--no_kv_cache", action="store_true",
                        help="Disable KV-cache (slow; useful only for debugging).")
    parser.add_argument("--stop_on_eos", action="store_true",
                        help="Stop generation when <|endoftext|> is sampled.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--cuda_index", type=int, default=0)
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--compile", action="store_true")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Path / device resolution
# ---------------------------------------------------------------------------

def resolve_checkpoint(path_or_dir: str | Path) -> Path:
    path = Path(path_or_dir).expanduser().resolve()
    if path.is_dir():
        candidates = [*path.glob("model_*.safetensors"), *path.glob("model_*.pt")]
        if not candidates:
            raise FileNotFoundError(
                f"No model_*.safetensors or model_*.pt checkpoints found in {path}"
            )
        # Sort by step number embedded in the filename ("model_<step>.<ext>").
        def step_key(p: Path) -> tuple[int, str]:
            try:
                return (int(p.stem.split("_")[-1]), p.suffix)
            except ValueError:
                return (-1, p.suffix)
        return sorted(candidates, key=step_key)[-1]
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def resolve_device(args: argparse.Namespace) -> str:
    if args.device == "cpu":
        return "cpu"
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
        device = f"cuda:{args.cuda_index}"
        torch.cuda.set_device(device)
        return device
    if args.device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested, but it is not available.")
        return "mps"
    if torch.cuda.is_available():
        device = f"cuda:{args.cuda_index}"
        torch.cuda.set_device(device)
        return device
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Safetensors checkpoint loader (decodes the JSON metadata layout written by
# Train.save_safetensors_checkpoint).
# ---------------------------------------------------------------------------

def _decode_key(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__type__") == "tensor":
        raise ValueError("Tensor keys are not supported in checkpoint dictionaries.")
    if isinstance(value, dict) and value.get("__type__") == "tuple":
        return tuple(_decode_key(v) for v in value["items"])
    if isinstance(value, dict) and value.get("__type__") == "list":
        return [_decode_key(v) for v in value["items"]]
    return value


def _find_top_level_value(encoded: dict, wanted_key: str) -> Any:
    if not (isinstance(encoded, dict) and encoded.get("__type__") == "dict"):
        raise ValueError("Unsupported checkpoint metadata layout.")
    for key, value in encoded["items"]:
        if _decode_key(key) == wanted_key:
            return value
    raise KeyError(f"Missing {wanted_key!r} in checkpoint metadata.")


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, dict) and "__type__" in value:
        value_type = value["__type__"]
        if value_type == "dict":
            return {_decode_json_value(k): _decode_json_value(v) for k, v in value["items"]}
        if value_type == "list":
            return [_decode_json_value(v) for v in value["items"]]
        if value_type == "tuple":
            return tuple(_decode_json_value(v) for v in value["items"])
        if value_type == "tensor":
            raise ValueError("Tensor value cannot be decoded as JSON.")
        raise ValueError(f"Unsupported checkpoint metadata type: {value_type!r}")
    return value


def load_model_checkpoint_for_inference(
    checkpoint_path: Path,
    device: str,
) -> tuple[GPTConfig, dict[str, torch.Tensor], dict[str, Any]]:
    """Load only the model tensors + a few scalar info fields from a checkpoint."""
    if checkpoint_path.suffix != ".safetensors":
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        return config_from_checkpoint(checkpoint["config"]), checkpoint["model"], checkpoint

    tensor_device = device if device == "cpu" or device.startswith("cuda") else "cpu"
    with safe_open(str(checkpoint_path), framework="pt", device=tensor_device) as f:
        metadata = f.metadata() or {}
        if metadata.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported safetensors checkpoint format in {checkpoint_path}")
        encoded = json.loads(metadata[CHECKPOINT_METADATA_KEY])
        raw_config = _decode_json_value(_find_top_level_value(encoded, "config"))
        try:
            raw_step = _decode_json_value(_find_top_level_value(encoded, "step"))
        except KeyError:
            raw_step = None
        try:
            raw_tokens_seen = _decode_json_value(_find_top_level_value(encoded, "tokens_seen"))
        except KeyError:
            raw_tokens_seen = None
        try:
            raw_val_loss = _decode_json_value(_find_top_level_value(encoded, "val_loss"))
        except KeyError:
            raw_val_loss = None
        model_encoded = _find_top_level_value(encoded, "model")
        if not (isinstance(model_encoded, dict) and model_encoded.get("__type__") == "dict"):
            raise ValueError("Checkpoint model state has an unsupported metadata layout.")

        state_dict: dict[str, torch.Tensor] = {}
        for key, value in model_encoded["items"]:
            name = _decode_key(key)
            if not (isinstance(value, dict) and value.get("__type__") == "tensor"):
                raise ValueError(f"Model parameter {name!r} is not stored as a tensor.")
            state_dict[name] = f.get_tensor(value["key"])

    info = {"step": raw_step, "tokens_seen": raw_tokens_seen, "val_loss": raw_val_loss}
    return config_from_checkpoint(raw_config), state_dict, info


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------
def apply_repetition_penalty(
    logits: torch.Tensor, prev_tokens: torch.Tensor, penalty: float
) -> torch.Tensor:
    """HuggingFace-style repetition penalty: divide positive logits / multiply negative
    logits for tokens already in the context."""
    if penalty == 1.0:
        return logits
    # logits: [B, V],  prev_tokens: [B, T_prev]
    score = torch.gather(logits, 1, prev_tokens)
    score = torch.where(score < 0, score * penalty, score / penalty)
    logits = logits.scatter(1, prev_tokens, score)
    return logits


def apply_sampling_filters(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k and top_k > 0:
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k, dim=-1)
        logits = logits.masked_fill(logits < values[:, [-1]], -float("inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        # Shift right so we always keep the first token that pushes us past top_p.
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False
        remove = torch.zeros_like(logits, dtype=torch.bool)
        remove.scatter_(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, -float("inf"))

    return logits


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    prev_tokens: torch.Tensor | None,
    repetition_penalty: float,
) -> torch.Tensor:
    if prev_tokens is not None and repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, prev_tokens, repetition_penalty)

    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    logits = apply_sampling_filters(logits, top_k=top_k, top_p=top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ---------------------------------------------------------------------------
# Generation (KV-cache accelerated, streaming-capable)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def generate(
    model: GPT,
    enc,
    prompt: str,
    device: str,
    device_type: str,
    amp_dtype: torch.dtype | None,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    num_samples: int,
    use_kv_cache: bool,
    stream: bool,
    stop_on_eos: bool,
    eos_token: int,
) -> list[str]:
    model.eval()
    block_size = model.config.block_size

    input_ids = enc.encode_ordinary(prompt) if prompt else [eos_token]
    if len(input_ids) >= block_size:
        # Keep the right-most block_size-1 tokens so we can still generate at least 1 step.
        input_ids = input_ids[-(block_size - 1):]
    prompt_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    prompt_tensor = prompt_tensor.expand(num_samples, -1).contiguous()

    if stream:
        if num_samples == 1:
            sys.stdout.write(prompt)
            sys.stdout.flush()
        else:
            print(f"[prompt: {prompt!r}]")

    # ---- Prefill ----------------------------------------------------------------
    kv_cache = None
    if use_kv_cache:
        with get_autocast(device_type, amp_dtype):
            logits, _, kv_cache = model(prompt_tensor, use_cache=True, start_pos=0)
        next_logits = logits[:, -1, :].float()
        cur_len = prompt_tensor.size(1)
    else:
        next_logits = None
        cur_len = prompt_tensor.size(1)

    generated = prompt_tensor.clone()
    finished = torch.zeros(num_samples, dtype=torch.bool, device=device)

    for step in range(max_new_tokens):
        if not use_kv_cache:
            idx = generated[:, -block_size:]
            with get_autocast(device_type, amp_dtype):
                logits, _, _ = model(idx)
            next_logits = logits[:, -1, :].float()

        next_token = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            prev_tokens=generated,
            repetition_penalty=repetition_penalty,
        )

        # If a stream has already produced an EOS, freeze it on the EOS token.
        next_token = torch.where(
            finished.unsqueeze(1), torch.full_like(next_token, eos_token), next_token
        )
        generated = torch.cat([generated, next_token], dim=1)
        cur_len += 1

        # Stream this token only if the first sample isn't done AND the token
        # isn't itself the EOS marker (we don't want to print "<|endoftext|>").
        if stream and num_samples == 1 and not bool(finished[0].item()):
            tok_id = int(next_token[0].item())
            if not (stop_on_eos and tok_id == eos_token):
                piece = enc.decode([tok_id])
                sys.stdout.write(piece)
                sys.stdout.flush()

        if stop_on_eos:
            finished = finished | (next_token.squeeze(1) == eos_token)
            if finished.all():
                break

        # Advance the KV-cache by one step.
        if use_kv_cache:
            if cur_len > block_size:
                # We've outgrown the RoPE buffer / cache budget — rebuild prefill on
                # the rightmost block_size-1 tokens and continue (rare for short generations).
                tail = generated[:, -(block_size - 1):]
                with get_autocast(device_type, amp_dtype):
                    logits, _, kv_cache = model(tail, use_cache=True, start_pos=0)
                next_logits = logits[:, -1, :].float()
                cur_len = tail.size(1)
            else:
                with get_autocast(device_type, amp_dtype):
                    logits, _, kv_cache = model(
                        next_token, kv_cache=kv_cache, start_pos=cur_len - 1, use_cache=True
                    )
                next_logits = logits[:, -1, :].float()

    if stream and num_samples == 1:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Trim each sample at the first EOS when stop_on_eos is requested,
    # so the returned strings don't contain trailing "<|endoftext|>" markers.
    completions: list[str] = []
    for i in range(num_samples):
        ids = generated[i].tolist()
        if stop_on_eos and eos_token in ids[prompt_tensor.size(1):]:
            cut = ids.index(eos_token, prompt_tensor.size(1))
            ids = ids[:cut]
        completions.append(enc.decode(ids))
    return completions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.prompt_file:
        args.prompt = Path(args.prompt_file).read_text(encoding="utf-8")

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    device = resolve_device(args)
    device_type = "cuda" if device.startswith("cuda") else device
    amp_dtype = resolve_amp_dtype(device_type, args.amp_dtype)

    # Resolve seed: explicit value if given, otherwise generate a fresh one
    # so two consecutive runs don't produce byte-identical output.
    if args.seed is None:
        args.seed = int.from_bytes(os.urandom(4), "little")
    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")

    config, state_dict, info = load_model_checkpoint_for_inference(checkpoint_path, device)
    model = GPT(config)
    model.load_state_dict(clean_state_dict_keys(state_dict))
    del state_dict
    model.to(device)
    model.eval()

    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build.")
        model = torch.compile(model)

    enc = tiktoken.get_encoding("gpt2")
    eos_token = enc._special_tokens["<|endoftext|>"]

    print(f"loaded checkpoint : {checkpoint_path}", file=sys.stderr)
    print(f"  config          : {config}", file=sys.stderr)
    print(
        f"  step={info.get('step')}  tokens_seen={info.get('tokens_seen')}  "
        f"val_loss={info.get('val_loss')}",
        file=sys.stderr,
    )
    print(
        f"  device={device}  amp={amp_dtype}  kv_cache={not args.no_kv_cache}  "
        f"stream={not args.no_stream and args.num_samples == 1}",
        file=sys.stderr,
    )
    print(
        f"  temperature={args.temperature}  top_k={args.top_k}  top_p={args.top_p}  "
        f"repetition_penalty={args.repetition_penalty}  seed={args.seed}",
        file=sys.stderr,
    )
    print("-" * 72, file=sys.stderr)

    t0 = time.perf_counter()
    completions = generate(
        model=model,
        enc=enc,
        prompt=args.prompt,
        device=device,
        device_type=device_type,
        amp_dtype=amp_dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        num_samples=args.num_samples,
        use_kv_cache=not args.no_kv_cache,
        stream=not args.no_stream,
        stop_on_eos=args.stop_on_eos,
        eos_token=eos_token,
    )
    elapsed = time.perf_counter() - t0

    # When streaming a single sample we've already printed it; for multi-sample
    # mode print all completions now.
    if args.num_samples > 1 or args.no_stream:
        for i, text in enumerate(completions):
            print("-" * 72, file=sys.stderr)
            print(f"[sample {i + 1}/{args.num_samples}]", file=sys.stderr)
            print(text)

    total_new = args.max_new_tokens * args.num_samples
    print("-" * 72, file=sys.stderr)
    print(
        f"generated {total_new} tokens in {elapsed:.2f}s  ({total_new / elapsed:.1f} tok/s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
