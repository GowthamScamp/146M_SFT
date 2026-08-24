import argparse
import inspect
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

# importing the neccessary framework's for the model training ;)
import numpy as np
import tiktoken
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file


CHECKPOINT_METADATA_KEY = "checkpoint_json"
CHECKPOINT_FORMAT = "train_checkpoint_v1"

"""
Train from scratch (10B-token pretrain with the new defaults):


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py
Resume from your existing checkpoint:


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py \
  --resume /media/blu-bridge003/WORK/Model_train_146M/Model_146M/other_weights/model_260000.safetensors
Resume from the latest checkpoint in --out_dir:


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py --resume
Train with split Muon/AdamW LRs (Muon paper convention):


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py \
  --max_lr_muon 6e-4 --max_lr_adamw 3e-4
Push throughput with B=3 (~9 GB VRAM, ~30% faster):


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py \
  --micro_batch_size 3 --total_batch_tokens 245760
Eval-only on a specific checkpoint (val loss + all 8 benchmarks):


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/Train.py \
  --eval_only --resume /media/blu-bridge003/WORK/Model_train_146M/Model_146M/other_weights/model_260000.safetensors
Run all benchmarks on every checkpoint in a folder and dump CSV:


/usr/bin/python3 /media/blu-bridge003/WORK/Model_train_146M/Model_146M/evaluate_all_weights.py \
  --input_folder /media/blu-bridge003/WORK/Model_train_146M/Model_146M/log_146m_muon
Run a long training session in the background with a logfile:


cd /media/blu-bridge003/WORK/Model_train_146M/Model_146M && \
nohup /usr/bin/python3 Train.py > train_run.log 2>&1 &
disown
tail -f /media/blu-bridge003/WORK/Model_train_146M/Model_146M/train_run.log
Use /usr/bin/python3 specifically — that's the Python where PyTorch 2.11 + Muon is installed (the default python3 on PATH is uv's Python 3.12 without torch).

""" 

# defining the GPTconfig hyperparameters for model training ;) 
@dataclass
class GPTConfig:
    block_size: int = 2048
    vocab_size: int = 50257
    n_layer: int = 17
    n_head: int = 12
    n_kv_heads: int = 4
    n_embd: int = 768


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(1)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_heads == 0

        self.n_head = config.n_head
        self.n_kv_heads = config.n_kv_heads
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(self.head_dim, config.block_size * 2),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.size()

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, self.freqs_cis[start_pos : start_pos + T])

        if use_cache and kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = torch.cat([cache_k, k], dim=2)
            v = torch.cat([cache_v, v], dim=2)
        updated_kv_cache = (k, v) if use_cache else None

        n_repeats = self.n_head // self.n_kv_heads
        if n_repeats > 1:
            k = k.repeat_interleave(n_repeats, dim=1)
            v = v.repeat_interleave(n_repeats, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=(not use_cache or kv_cache is None))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), updated_kv_cache


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden_dim = int(8 * config.n_embd / 3)
        self.w1 = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w3 = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.w2.NANOGPT_SCALE_INIT = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_output, updated_kv_cache = self.attn(
            self.ln_1(x),
            kv_cache=kv_cache,
            start_pos=start_pos,
            use_cache=use_cache,
        )
        x = x + attn_output
        x = x + self.mlp(self.ln_2(x))
        return x, updated_kv_cache


class OptimizerBundle:
    """Wraps Muon (body weights) + AdamW (embed/norm/lm_head).

    LR is applied as a multiplier on each param_group's base LR, so Muon and
    AdamW can use independent base LRs while sharing a single schedule shape.
    The "base_lr" attached to each param_group is the construction-time LR
    (i.e. the max LR for that group); the live `group["lr"]` is base_lr * mult.
    """

    def __init__(self, muon: torch.optim.Optimizer, adamw: torch.optim.Optimizer):
        self.muon = muon
        self.adamw = adamw
        # Pin each group's construction LR as base_lr. This sticks across
        # load_state_dict because we re-write group["lr"] from base_lr after
        # any state restore.
        for optimizer in (self.muon, self.adamw):
            for group in optimizer.param_groups:
                group["base_lr"] = float(group["lr"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def set_lr_mult(self, mult: float) -> None:
        """Scale every param_group's lr by `mult * base_lr`."""
        for optimizer in (self.muon, self.adamw):
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * mult

    def current_lrs(self) -> dict[str, float]:
        return {
            "muon": float(self.muon.param_groups[0]["lr"]),
            "adamw_decay": float(self.adamw.param_groups[0]["lr"]),
            "adamw_nodecay": float(self.adamw.param_groups[1]["lr"]),
        }

    def state_dict(self) -> dict:
        return {
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        # Snapshot construction-time base LRs BEFORE the loader overwrites
        # param_group["lr"] with the LR active when the checkpoint was saved.
        muon_base = [float(g["base_lr"]) for g in self.muon.param_groups]
        adamw_base = [float(g["base_lr"]) for g in self.adamw.param_groups]

        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])

        # Restore the construction-time base LRs (which reflect the *current*
        # --max_lr_muon / --max_lr_adamw flags), and reset live LR to base so
        # the next set_lr_mult() call drives the schedule cleanly.
        for group, base in zip(self.muon.param_groups, muon_base):
            group["base_lr"] = base
            group["lr"] = base
        for group, base in zip(self.adamw.param_groups, adamw_base):
            group["base_lr"] = base
            group["lr"] = base


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=RMSNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor] | None] | None]:
        _, T = idx.size()
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block size {self.config.block_size}"
        )

        x = self.transformer.wte(idx)

        if use_cache and kv_cache is None:
            kv_cache = [None] * self.config.n_layer
        updated_kv_cache = [] if use_cache else None

        for i, block in enumerate(self.transformer.h):
            layer_cache = kv_cache[i] if use_cache and kv_cache is not None else None
            x, new_cache = block(x, kv_cache=layer_cache, start_pos=start_pos, use_cache=use_cache)
            if use_cache:
                updated_kv_cache.append(new_cache)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, updated_kv_cache

    def configure_optimizers(
        self,
        weight_decay: float,
        muon_lr: float,
        adamw_lr: float,
        device_type: str,
        master_process: bool = True,
    ) -> OptimizerBundle:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon is unavailable. Please use PyTorch 2.11 or newer.")

        muon_params = []
        adamw_decay_params = []
        adamw_nodecay_params = []
        seen = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if name.startswith("transformer.h.") and param.ndim == 2:
                muon_params.append(param)
            elif param.ndim >= 2:
                adamw_decay_params.append(param)
            else:
                adamw_nodecay_params.append(param)

        if not muon_params:
            raise RuntimeError("Muon parameter group is empty; model block weights were not discovered.")

        adamw_groups = [
            {"params": adamw_decay_params, "weight_decay": weight_decay, "lr": adamw_lr},
            {"params": adamw_nodecay_params, "weight_decay": 0.0, "lr": adamw_lr},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"

        if master_process:
            print(
                "optimizer groups: "
                f"muon={sum(p.numel() for p in muon_params):,} params @ lr={muon_lr:.2e}, "
                f"adamw_decay={sum(p.numel() for p in adamw_decay_params):,} @ lr={adamw_lr:.2e}, "
                f"adamw_nodecay={sum(p.numel() for p in adamw_nodecay_params):,} @ lr={adamw_lr:.2e}"
            )
            print(f"using fused AdamW: {use_fused}")

        muon = torch.optim.Muon(
            muon_params,
            lr=muon_lr,
            weight_decay=weight_decay,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        )
        adamw = torch.optim.AdamW(
            adamw_groups,
            lr=adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused,
        )
        return OptimizerBundle(muon, adamw)


def load_tokens(filename: str | Path) -> np.ndarray:
    tokens = np.load(filename, mmap_mode="r")
    if tokens.dtype not in (np.uint16, np.int32, np.int64):
        raise TypeError(f"Unsupported token dtype in {filename}: {tokens.dtype}")
    return tokens


class DataLoaderLite:
    def __init__(
        self,
        B: int,
        T: int,
        process_rank: int,
        num_processes: int,
        split: str,
        data_root: str | Path,
    ):
        assert split in {"train", "val"}
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.split = split
        self.data_root = Path(data_root)

        if not self.data_root.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_root}. "
                "Run DOWNLOAD_FINEWEB.py or pass --data_root."
            )

        self.shards = sorted(
            p for p in self.data_root.glob("*.npy") if split in p.name
        )
        if not self.shards:
            raise FileNotFoundError(f"No {split} .npy shards found in {self.data_root}")

        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = 0
        self.reset()

    def reset(self) -> None:
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def _advance_shard(self) -> None:
        self.current_shard = (self.current_shard + 1) % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.B, self.T
        required = B * T + 1

        attempts = 0
        while self.current_position + required > len(self.tokens):
            self._advance_shard()
            attempts += 1
            if attempts > len(self.shards):
                raise RuntimeError(
                    f"No {self.split} shard in {self.data_root} is large enough "
                    f"for B={B}, T={T}, rank={self.process_rank}."
                )

        buf_np = np.asarray(self.tokens[self.current_position : self.current_position + required])
        buf = torch.from_numpy(buf_np.astype(np.int64, copy=True))
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes
        return x, y

    def state_dict(self) -> dict[str, int]:
        return {
            "current_shard": self.current_shard,
            "current_position_base": self.current_position - self.B * self.T * self.process_rank,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.current_shard = int(state_dict["current_shard"]) % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        base_position = int(state_dict.get("current_position_base", state_dict.get("current_position", 0)))
        self.current_position = base_position + self.B * self.T * self.process_rank


def get_most_likely_row(tokens: torch.Tensor, mask: torch.Tensor, logits: torch.Tensor) -> int:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction="none")
    shift_losses = shift_losses.view(tokens.size(0), -1)

    shift_mask = mask[..., 1:].contiguous().to(dtype=shift_losses.dtype)
    denom = shift_mask.sum(dim=1)
    masked_shift_losses = shift_losses * shift_mask
    avg_loss = masked_shift_losses.sum(dim=1) / denom.clamp_min(1.0)
    avg_loss = torch.where(denom > 0, avg_loss, torch.full_like(avg_loss, float("inf")))
    return avg_loss.argmin().item()


def crop_multiple_choice(tokens: torch.Tensor, mask: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.size(1) <= block_size:
        return tokens, mask
    return tokens[:, -block_size:], mask[:, -block_size:]


def get_autocast(device_type: str, amp_dtype: torch.dtype | None = None):
    if device_type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type=device_type, dtype=amp_dtype)
    return nullcontext()


def resolve_amp_dtype(device_type: str, amp_dtype: str) -> torch.dtype | None:
    if device_type != "cuda" or amp_dtype == "fp32":
        return None
    if amp_dtype == "bf16":
        return torch.bfloat16
    if amp_dtype == "fp16":
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def cuda_unavailable_message() -> str:
    return (
        "CUDA was requested, but PyTorch cannot initialize it. "
        f"torch={torch.__version__}, torch CUDA build={torch.version.cuda}. "
        "Make sure `nvidia-smi` works and that the NVIDIA driver supports this PyTorch CUDA build, "
        "or install a PyTorch build that matches the current driver."
    )


def setup_distributed(args: argparse.Namespace) -> tuple[bool, int, int, int, str, bool]:
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        if args.device not in {"auto", "cuda"}:
            raise RuntimeError("DDP training requires --device auto or --device cuda.")
        if not torch.cuda.is_available():
            raise RuntimeError(cuda_unavailable_message())
        dist.init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        if args.device == "cpu":
            device = "cpu"
        elif args.device == "cuda":
            cuda_available = torch.cuda.is_available()
            if not cuda_available:
                raise RuntimeError(cuda_unavailable_message())
            device = f"cuda:{args.cuda_index}"
            torch.cuda.set_device(device)
        elif args.device == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("MPS was requested, but it is not available in this PyTorch build.")
            device = "mps"
        else:
            cuda_available = torch.cuda.is_available()
            if cuda_available:
                device = f"cuda:{args.cuda_index}"
                torch.cuda.set_device(device)
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                if torch.version.cuda is not None:
                    print(
                        "CUDA build detected but CUDA is unavailable; falling back to CPU. "
                        "Use --device cuda to fail early with details."
                    )
        print(f"using device: {device}")
    return ddp, ddp_rank, ddp_local_rank, ddp_world_size, device, master_process


def parse_metric_names(value: str | None) -> list[str]:
    if value is None or value.strip().lower() in {"", "none", "off"}:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


# defining the parse_args functionality ;)
# parse_args() functionality defined below ;)
def parse_args() -> argparse.Namespace:
    default_data_root = Path(__file__).resolve().parent / "edu_fineweb10B"
    default_out_dir = Path(__file__).resolve().parent / "Model_Train_146M"
    parser = argparse.ArgumentParser(description="Train a 146M GPT-style model with Muon + AdamW.")
    parser.add_argument("--data_root", type=str, default=str(default_data_root))
    parser.add_argument("--out_dir", type=str, default=str(default_out_dir))
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Checkpoint path/directory. Use --resume without a value to load latest from --out_dir.",
    )
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=10_000_000_000)
    parser.add_argument("--total_batch_tokens", type=int, default=262_144)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--keep_last_n", type=int, default=500,
                        help="Keep at most this many rolling checkpoints (set <=0 to keep all).")
    parser.add_argument("--metrics_interval", type=int, default=4000)
    parser.add_argument(
        "--eval_metrics",
        type=str,
        default="hellaswag,piqa,openbookqa,winogrande,socialiqa,commonsenseqa,arc_easy,arc_challenge",
    )
    parser.add_argument(
        "--light_metrics",
        type=str,
        default="hellaswag,piqa",
        help="Cheaper subset of metrics evaluated every eval_interval (set to 'none' to disable).",
    )
    parser.add_argument("--metrics_max_examples", type=int, default=None)
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--n_layer", type=int, default=17)
    parser.add_argument("--n_head", type=int, default=12)
    parser.add_argument("--n_kv_heads", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=768)
    parser.add_argument("--val_loss_steps", type=int, default=100)
    # Single shared "max LR" knob retained for convenience; max_lr_muon and
    # max_lr_adamw default to it when not overridden. With Muon's built-in
    # `adjust_lr_fn="match_rms_adamw"`, the same numerical base LR for both
    # produces compatible updates; override either to decouple them.
    parser.add_argument("--max_lr", type=float, default=6e-4,
                        help="Convenience knob; sets default for max_lr_muon and max_lr_adamw.")
    parser.add_argument("--max_lr_muon", type=float, default=None,
                        help="Base LR for the Muon body-weights group. Defaults to --max_lr.")
    parser.add_argument("--max_lr_adamw", type=float, default=None,
                        help="Base LR for AdamW (embedding/lm_head/norm) groups. Defaults to --max_lr.")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1,
                        help="Cosine floor as a fraction of base LR (0.1 = decay to 10%% of max).")
    parser.add_argument("--min_lr", type=float, default=None,
                        help="Deprecated; if set, overrides --min_lr_ratio to (min_lr / max_lr).")
    parser.add_argument("--warmup_tokens", type=int, default=200_000_000)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sample_after_train", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--cuda_index", type=int, default=0)
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> GPTConfig:
    return GPTConfig(
        block_size=args.block_size,
        vocab_size=args.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_heads=args.n_kv_heads,
        n_embd=args.n_embd,
    )


def config_from_checkpoint(raw_config) -> GPTConfig:
    if isinstance(raw_config, GPTConfig):
        return raw_config
    if isinstance(raw_config, dict):
        return GPTConfig(**raw_config)
    if hasattr(raw_config, "__dict__"):
        return GPTConfig(**raw_config.__dict__)
    raise TypeError(f"Unsupported checkpoint config type: {type(raw_config)!r}")


def resolve_resume_path(resume: str | None, out_dir: str | Path) -> Path | None:
    if resume is None:
        return None
    path = Path(out_dir) if resume in {"auto", "latest"} else Path(resume)
    if path.is_dir():
        candidates = [*path.glob("model_*.safetensors"), *path.glob("model_*.pt")]
        if not candidates:
            raise FileNotFoundError(f"No model_*.safetensors or model_*.pt checkpoints found in {path}")
        return sorted(candidates, key=lambda p: (p.stem, p.suffix == ".safetensors"))[-1]
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _encode_checkpoint_value(value, tensors: dict[str, torch.Tensor]):
    if torch.is_tensor(value):
        key = f"tensor_{len(tensors):08d}"
        tensors[key] = value.detach().cpu().clone().contiguous()
        return {"__type__": "tensor", "key": key}
    if isinstance(value, dict):
        return {
            "__type__": "dict",
            "items": [
                [_encode_checkpoint_value(k, tensors), _encode_checkpoint_value(v, tensors)]
                for k, v in value.items()
            ],
        }
    if isinstance(value, list):
        return {"__type__": "list", "items": [_encode_checkpoint_value(v, tensors) for v in value]}
    if isinstance(value, tuple):
        return {"__type__": "tuple", "items": [_encode_checkpoint_value(v, tensors) for v in value]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported checkpoint value type: {type(value)!r}")


def _decode_checkpoint_value(value, tensors: dict[str, torch.Tensor]):
    if isinstance(value, dict) and "__type__" in value:
        value_type = value["__type__"]
        if value_type == "tensor":
            return tensors[value["key"]]
        if value_type == "dict":
            return {
                _decode_checkpoint_value(k, tensors): _decode_checkpoint_value(v, tensors)
                for k, v in value["items"]
            }
        if value_type == "list":
            return [_decode_checkpoint_value(v, tensors) for v in value["items"]]
        if value_type == "tuple":
            return tuple(_decode_checkpoint_value(v, tensors) for v in value["items"])
        raise ValueError(f"Unsupported checkpoint metadata type: {value_type!r}")
    return value


def save_safetensors_checkpoint(checkpoint: dict, checkpoint_path: Path) -> None:
    tensors: dict[str, torch.Tensor] = {}
    encoded = _encode_checkpoint_value(checkpoint, tensors)
    metadata = {
        "format": CHECKPOINT_FORMAT,
        CHECKPOINT_METADATA_KEY: json.dumps(encoded, separators=(",", ":")),
    }
    save_safetensors_file(tensors, str(checkpoint_path), metadata=metadata)


def load_safetensors_checkpoint(checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    requested_device = str(map_location)
    device = requested_device if requested_device == "cpu" or requested_device.startswith("cuda") else "cpu"
    with safe_open(str(checkpoint_path), framework="pt", device=device) as f:
        metadata = f.metadata() or {}
        if metadata.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported safetensors checkpoint format in {checkpoint_path}")
        if CHECKPOINT_METADATA_KEY not in metadata:
            raise ValueError(f"Missing safetensors checkpoint metadata in {checkpoint_path}")
        tensors = {key: f.get_tensor(key) for key in f.keys()}
    encoded = json.loads(metadata[CHECKPOINT_METADATA_KEY])
    return _decode_checkpoint_value(encoded, tensors)


def load_checkpoint(checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        return load_safetensors_checkpoint(path, map_location=map_location)
    return torch.load(path, map_location=map_location, weights_only=False)


def clean_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        while key.startswith("module.") or key.startswith("_orig_mod."):
            key = key.removeprefix("module.").removeprefix("_orig_mod.")
        cleaned[key] = value
    return cleaned


def get_rng_state(include_cuda: bool = False) -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if include_cuda else None,
    }


def load_rng_state(rng_state: dict | None) -> None:
    if not rng_state:
        return
    if "torch" in rng_state and rng_state["torch"] is not None:
        torch.set_rng_state(rng_state["torch"].cpu())
    if rng_state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])


def save_checkpoint(
    out_dir: Path,
    model: GPT,
    optimizer: OptimizerBundle,
    config: GPTConfig,
    args: argparse.Namespace,
    step: int,
    tokens_seen: int,
    val_loss: float | None,
    dataloader_state: dict | None = None,
    include_cuda_rng: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"model_{step:06d}.safetensors"
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(config),
        "step": step,
        "tokens_seen": tokens_seen,
        "val_loss": val_loss,
        "args": vars(args),
        "dataloader": dataloader_state,
        "rng_state": get_rng_state(include_cuda=include_cuda_rng),
    }
    save_safetensors_checkpoint(checkpoint, checkpoint_path)
    return checkpoint_path


def rotate_checkpoints(out_dir: Path, keep_last_n: int) -> None:
    """Keep only the most recent `keep_last_n` model_*.safetensors checkpoints."""
    if keep_last_n is None or keep_last_n <= 0:
        return
    candidates = sorted(out_dir.glob("model_*.safetensors"))
    if len(candidates) <= keep_last_n:
        return
    for stale in candidates[:-keep_last_n]:
        try:
            stale.unlink()
        except OSError:
            pass


def get_lr_mult(tokens_seen: int, tokens_per_step: int, args: argparse.Namespace) -> float:
    """Return the LR multiplier in [min_lr_ratio, 1.0] for the upcoming step.

    The same multiplier is applied to every param_group's base_lr, so Muon and
    AdamW share the schedule *shape* while keeping independent base LRs.
    """
    # Use the midpoint of the upcoming step so LR is consistent between warmup and cosine.
    progress_tokens = tokens_seen + tokens_per_step // 2
    min_ratio = float(args.min_lr_ratio)
    if progress_tokens < args.warmup_tokens:
        return max(1e-12, (progress_tokens + 1) / max(1, args.warmup_tokens))
    if progress_tokens >= args.max_tokens:
        return min_ratio
    decay_ratio = (progress_tokens - args.warmup_tokens) / max(1, args.max_tokens - args.warmup_tokens)
    decay_ratio = min(1.0, max(0.0, decay_ratio))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_ratio + coeff * (1.0 - min_ratio)


def resolve_lr_args(args: argparse.Namespace) -> None:
    """Fill in defaults for max_lr_muon/max_lr_adamw and min_lr_ratio (in-place)."""
    if args.max_lr_muon is None:
        args.max_lr_muon = float(args.max_lr)
    if args.max_lr_adamw is None:
        args.max_lr_adamw = float(args.max_lr)
    if args.min_lr is not None:
        # Backwards-compat: derive the ratio from the legacy absolute min_lr.
        # Use the larger of the two base LRs as the denominator to be safe.
        base_for_ratio = max(args.max_lr_muon, args.max_lr_adamw, 1e-12)
        args.min_lr_ratio = float(args.min_lr) / base_for_ratio
    args.min_lr_ratio = max(0.0, min(1.0, float(args.min_lr_ratio)))


def estimate_parameters(config: GPTConfig) -> int:
    model = GPT(config)
    return sum(p.numel() for p in model.parameters())


def run_validation(
    model: nn.Module,
    val_loader: DataLoaderLite,
    device: str,
    device_type: str,
    amp_dtype: torch.dtype | None,
    val_loss_steps: int,
    ddp: bool,
) -> torch.Tensor:
    model.eval()
    val_loader.reset()
    val_loss_accum = torch.tensor(0.0, device=device)
    with torch.inference_mode():
        for _ in range(val_loss_steps):
            x, y = val_loader.next_batch()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with get_autocast(device_type, amp_dtype):
                _, loss, _ = model(x, y)
            val_loss_accum += loss.detach() / val_loss_steps
    if ddp:
        dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
    return val_loss_accum


def run_multiple_choice_evals(
    model: nn.Module,
    metrics: list[str],
    device: str,
    device_type: str,
    amp_dtype: torch.dtype | None,
    block_size: int,
    ddp: bool,
    ddp_rank: int,
    ddp_world_size: int,
    max_examples: int | None,
) -> dict[str, float]:
    if not metrics:
        return {}

    from load_metrics import get_iterator, get_renderer

    model.eval()
    results = {}
    for metric in metrics:
        iterator = get_iterator(metric)
        renderer = get_renderer(metric)
        correct = 0
        total = 0
        skipped = 0
        metric_failed = False
        metric_error = None

        if ddp_rank == 0:
            print(f"running {metric} eval...", flush=True)

        try:
            for i, example in enumerate(iterator(split="val")):
                if max_examples is not None and i >= max_examples:
                    break
                if i % ddp_world_size != ddp_rank:
                    continue

                tokens, mask, label = renderer(example)
                tokens, mask = crop_multiple_choice(tokens, mask, block_size)
                if (mask[..., 1:].sum(dim=1) <= 0).any():
                    skipped += 1
                    continue

                tokens = tokens.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                with torch.inference_mode(), get_autocast(device_type, amp_dtype):
                    logits, _, _ = model(tokens)
                pred = get_most_likely_row(tokens, mask, logits)
                correct += int(pred == int(label))
                total += 1
        except Exception as exc:
            metric_failed = True
            metric_error = f"{type(exc).__name__}: {exc}"

        if ddp:
            fail_t = torch.tensor(int(metric_failed), dtype=torch.long, device=device)
            dist.all_reduce(fail_t)
            metric_failed = fail_t.item() > 0
            if metric_failed:
                if ddp_rank == 0:
                    details = metric_error or "one distributed rank failed"
                    print(f"{metric} skipped: {details}", flush=True)
                continue

            corr_t = torch.tensor(correct, dtype=torch.long, device=device)
            total_t = torch.tensor(total, dtype=torch.long, device=device)
            skipped_t = torch.tensor(skipped, dtype=torch.long, device=device)
            dist.all_reduce(corr_t)
            dist.all_reduce(total_t)
            dist.all_reduce(skipped_t)
            correct, total, skipped = corr_t.item(), total_t.item(), skipped_t.item()
        elif metric_failed:
            print(f"{metric} skipped: {metric_error}", flush=True)
            continue

        acc = correct / total if total > 0 else 0.0
        results[metric] = acc
        if ddp_rank == 0:
            print(f"{metric} accuracy: {correct}/{total} = {acc:.4f} (skipped {skipped})", flush=True)
    return results


def write_log(log_file: Path, line: str) -> None:
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    args = parse_args()
    resolve_lr_args(args)
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device, master_process = setup_distributed(args)
    device_type = "cuda" if device.startswith("cuda") else device
    amp_dtype = resolve_amp_dtype(device_type, args.amp_dtype)

    torch.manual_seed(args.seed + ddp_rank)
    if device_type == "cuda":
        torch.cuda.manual_seed(args.seed + ddp_rank)
    if device_type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    log_file = out_dir / "log.txt"
    if master_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    resume_path = resolve_resume_path(args.resume, out_dir)
    checkpoint = None
    start_step = 0
    tokens_seen = 0
    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, map_location=device)
        config = config_from_checkpoint(checkpoint["config"])
        start_step = int(checkpoint.get("step", 0))
        tokens_seen = int(checkpoint.get("tokens_seen", start_step * args.total_batch_tokens))
        if master_process:
            print(f"resuming from {resume_path} at step {start_step}, tokens_seen={tokens_seen:,}")
    else:
        config = config_from_args(args)
        if master_process:
            print("starting from scratch")

    model = GPT(config)
    if checkpoint is not None:
        model.load_state_dict(clean_state_dict_keys(checkpoint["model"]))
    model.to(device)

    param_count = sum(p.numel() for p in model.parameters())
    if master_process:
        print(f"config: {asdict(config)}")
        print(f"parameters: {param_count:,}")
        if device_type == "cuda":
            print(f"amp dtype: {amp_dtype}")

    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        muon_lr=args.max_lr_muon,
        adamw_lr=args.max_lr_adamw,
        device_type=device_type,
        master_process=master_process,
    )
    if checkpoint is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    train_model: nn.Module = model
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build.")
        train_model = torch.compile(train_model)
    if ddp:
        train_model = DDP(train_model, device_ids=[ddp_local_rank])

    tokens_per_micro_step = args.micro_batch_size * config.block_size * ddp_world_size
    if args.total_batch_tokens % tokens_per_micro_step != 0:
        raise ValueError(
            "--total_batch_tokens must be divisible by "
            f"micro_batch_size * block_size * world_size = {tokens_per_micro_step}"
        )
    grad_accum_steps = args.total_batch_tokens // tokens_per_micro_step
    if master_process:
        print(f"total desired batch tokens: {args.total_batch_tokens:,}")
        print(f"gradient accumulation steps: {grad_accum_steps}")
        write_log(log_file, f"config {asdict(config)}")

    train_loader = DataLoaderLite(
        B=args.micro_batch_size,
        T=config.block_size,
        process_rank=ddp_rank,
        num_processes=ddp_world_size,
        split="train",
        data_root=args.data_root,
    )
    val_loader = DataLoaderLite(
        B=args.micro_batch_size,
        T=config.block_size,
        process_rank=ddp_rank,
        num_processes=ddp_world_size,
        split="val",
        data_root=args.data_root,
    )
    if checkpoint is not None:
        if checkpoint.get("dataloader") is not None:
            train_loader.load_state_dict(checkpoint["dataloader"])
        load_rng_state(checkpoint.get("rng_state"))

    metrics = parse_metric_names(args.eval_metrics)
    light_metrics = [m for m in parse_metric_names(args.light_metrics) if m in metrics]

    def evaluate_and_checkpoint(
        step: int,
        tokens_seen: int,
        force_checkpoint: bool = False,
        save: bool = True,
    ) -> None:
        val_loss = run_validation(
            train_model,
            val_loader,
            device,
            device_type,
            amp_dtype,
            args.val_loss_steps,
            ddp,
        )
        val_loss_value = val_loss.item()
        if master_process:
            line = f"{step} val {val_loss_value:.4f} tokens {tokens_seen}"
            print(f"validation loss: {val_loss_value:.4f}")
            write_log(log_file, line)

        run_full_metrics = (
            metrics
            and args.metrics_interval > 0
            and (args.eval_only or force_checkpoint or (step > 0 and step % args.metrics_interval == 0))
        )
        run_light_metrics = (
            not run_full_metrics
            and light_metrics
            and step > 0
        )
        active_metrics = metrics if run_full_metrics else (light_metrics if run_light_metrics else [])
        if active_metrics:
            results = run_multiple_choice_evals(
                train_model,
                active_metrics,
                device,
                device_type,
                amp_dtype,
                config.block_size,
                ddp,
                ddp_rank,
                ddp_world_size,
                args.metrics_max_examples,
            )
            if master_process:
                for metric, acc in results.items():
                    write_log(log_file, f"{step} {metric} {acc:.4f} tokens {tokens_seen}")

        if save and master_process and (step > 0 or force_checkpoint):
            ckpt_path = save_checkpoint(
                out_dir,
                model,
                optimizer,
                config,
                args,
                step,
                tokens_seen,
                val_loss_value,
                train_loader.state_dict(),
                include_cuda_rng=device_type == "cuda",
            )
            print(f"saved checkpoint: {ckpt_path}")
            rotate_checkpoints(out_dir, args.keep_last_n)

    if args.eval_only:
        evaluate_and_checkpoint(start_step, tokens_seen, force_checkpoint=False, save=False)
        if ddp:
            dist.destroy_process_group()
        return

    step = start_step
    train_model.train()
    while tokens_seen < args.max_tokens:
        is_eval_step = args.eval_interval > 0 and step % args.eval_interval == 0
        is_save_step = args.save_interval > 0 and step > 0 and step % args.save_interval == 0
        if is_eval_step:
            evaluate_and_checkpoint(step, tokens_seen, save=is_save_step)
            train_model.train()

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.tensor(0.0, device=device)

        lr_mult = get_lr_mult(tokens_seen, args.total_batch_tokens, args)
        optimizer.set_lr_mult(lr_mult)
        current_lrs = optimizer.current_lrs()

        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if ddp:
                train_model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            with get_autocast(device_type, amp_dtype):
                _, loss, _ = train_model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if device_type == "cuda":
            torch.cuda.synchronize()
        tokens_seen += args.total_batch_tokens
        step += 1

        dt = time.time() - t0
        tokens_per_sec = args.total_batch_tokens / dt
        if master_process:
            loss_value = loss_accum.item()
            norm_value = float(norm.item() if torch.is_tensor(norm) else norm)
            muon_lr = current_lrs["muon"]
            adamw_lr = current_lrs["adamw_decay"]
            print(
                f"step {step:6d} | loss {loss_value:.6f} | "
                f"muon_lr {muon_lr:.4e} | adamw_lr {adamw_lr:.4e} | mult {lr_mult:.4f} | "
                f"norm {norm_value:.4f} | dt {dt*1000:.2f}ms | tok/sec {tokens_per_sec:.2f} | "
                f"tokens {tokens_seen:,}"
            )
            # Keep "lr" column in the log for backwards-compatible log parsers
            # (visualize_log.py / monitor_check.py read it); use Muon LR which
            # is the schedule's effective body LR.
            write_log(
                log_file,
                f"{step} train {loss_value:.6f} lr {muon_lr:.6e} adamw_lr {adamw_lr:.6e} tokens {tokens_seen}",
            )

        if tokens_seen >= args.max_tokens:
            evaluate_and_checkpoint(step, tokens_seen, force_checkpoint=True)
            break

    if args.sample_after_train and not args.compile and master_process:
        enc = tiktoken.get_encoding("gpt2")
        model.eval()
        prompt = "Hi, I am an AI Research Engineer,"
        tokens = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
        max_new_tokens = 64
        with torch.inference_mode(), get_autocast(device_type, amp_dtype):
            for _ in range(max_new_tokens):
                idx = tokens[:, -config.block_size:]
                logits, _, _ = model(idx)
                next_logits = logits[:, -1, :] / 0.8
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                tokens = torch.cat([tokens, next_token], dim=1)
        print("sample:")
        print(enc.decode(tokens[0].tolist()))

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

