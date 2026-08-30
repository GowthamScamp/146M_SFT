# MODEL_146M

A 146M-parameter GPT-style language model, trained from scratch.

# Hugging Face Model path 

HF link : https://huggingface.co/Gowtham2962S/146M_Model/blob/main/README.md

## Model

- 17 transformer blocks, 12 attention heads, 4 KV heads (grouped-query attention), 768 embedding dim
- RoPE positional embeddings, RMSNorm, SwiGLU MLP
- GPT-2 BPE tokenizer (`tiktoken`, vocab size 50257)
- Context length: 2048 tokens
- Optimizer: Muon (body weights) + AdamW (embeddings/norms/lm_head)

## Data

- **Pretraining:** 10B tokens from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`edu_fineweb10B`)
- **SFT:** [Magpie-Align/Magpie-Pro-300K-Filtered](https://huggingface.co/datasets/Magpie-Align/Magpie-Pro-300K-Filtered)

## Training

Train from scratch (10B-token pretrain with defaults):

```bash
python Train.py
```

Resume from a specific checkpoint:

```bash
python Train.py --resume model_089500.safetensors
```

Resume from the latest checkpoint in `--out_dir`:

```bash
python Train.py --resume
```

Train with split Muon/AdamW learning rates:

```bash
python Train.py --max_lr_muon 6e-4 --max_lr_adamw 3e-4
```

Eval-only on a specific checkpoint (val loss + benchmark suite):

```bash
python Train.py --eval_only --resume model_089500.safetensors
```

Key flags: `--data_root` (expects `.npy` token shards, train/val split), `--out_dir`, `--total_batch_tokens`, `--micro_batch_size`, `--block_size`, `--max_tokens`, `--eval_interval`, `--save_interval`, `--compile`.

## Inference

```bash
python infer.py --checkpoint sft_model_056250.safetensors --prompt "General relativity is" --max_new_tokens 200 --temperature 0.8
```

`--checkpoint` accepts either a specific `.safetensors` file or a directory (loads the latest checkpoint inside it). Other useful flags: `--top_k`, `--top_p`, `--repetition_penalty`, `--num_samples`, `--stop_on_eos`, `--no_stream`, `--device`.
