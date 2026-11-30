# snpo_v1

Unlearn selected text responses and reasoning traces in Qwen3.6-35B-A3B. Unlearning saves a LoRA adapter. A separate inference command loads that adapter and writes Parquet results.

## 1. Set up the environment with uv

From the repository root, create and activate a Python environment. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv venv --python 3.12
source .venv/bin/activate
```

## 2. Install requirements

On the GPU host, install the project dependencies declared in `pyproject.toml`. The `auto` backend selects a PyTorch build based on the host.

```bash
uv pip install --torch-backend=auto -e .
```

On a login node without GPU visibility, replace `auto` with the CUDA backend supported by your deployment driver, such as `cu128`. For CPU development, install the test extra with `uv pip install --torch-backend=cpu -e '.[test]'`.

## 3. Run unlearning

Use an original BF16 safetensors checkpoint and a forget Parquet file with unique `id` values and nonempty `user_prompt` and `answer` columns. The `system_prompt` and `reasoning` columns are optional, and individual rows can leave either blank or null. System prompts are context and are always masked from the loss. Rows without reasoning train on answer tokens alone. Override columns and other settings in [configs/snpo_v1.yaml](configs/snpo_v1.yaml) or with repeated `--set section.key=value` arguments.

```bash
MODEL=/path/to/Qwen3.6-35B-A3B
FORGET=/path/to/forget.parquet

CUDA_VISIBLE_DEVICES=0 python scripts/train_snpo.py \
  --model-name-or-path "$MODEL" --forget-path "$FORGET"
```

For multi-GPU unlearning, use Accelerate DDP. Set `CUDA_VISIBLE_DEVICES` to the allocated GPUs and match `--num_processes` to their count. Each GPU holds one full BF16 replica and its working activations.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 accelerate launch --multi_gpu --num_processes 5 \
  scripts/train_snpo.py --model-name-or-path "$MODEL" --forget-path "$FORGET"
```

The adapter is saved to `outputs/snpo_v1`. The main process writes `outputs/snpo_v1/logs/training.jsonl`. Each record includes `simnpo_loss`, the pre-clipping `gradient_norm`, `attention_lora_gradient_norm`, `expert_lora_gradient_norm`, forget NLL, learning rate, routing metrics, throughput, and peak allocated GPU memory. Metrics are saved every optimizer step by default. Set `training.logging_steps` for a different interval. The first and final steps are always logged. Set `output.logging_dir` to keep separate logs for fresh runs. Resumed training appends to its log.

```bash
tail -f outputs/snpo_v1/logs/training.jsonl
```

To enable resumable checkpoints, set `training.checkpoint_steps` to a positive interval. Resume with `--resume-training outputs/snpo_v1/checkpoints/step-00000001` and the same input, training configuration, and GPU count. When replaying an older checkpoint, use a fresh output directory to preserve later checkpoints.

## 4. Run inference

After unlearning finishes, launch inference with the saved adapter. Use the forget file or point `--dataset-path` at a separate evaluation Parquet file with `id` and `user_prompt`. Include `system_prompt` for rows that need one.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_snpo.py \
  --adapter-path outputs/snpo_v1 --dataset-path "$FORGET"
```

Results default to `results/snpo_v1.parquet` and include `reasoning_snpo` and `answer_snpo`. To use multiple GPUs, launch `scripts/infer_snpo.py` with the same Accelerate DDP prefix used for training. Resume with `--resume-inference` using the same input, adapter, generation settings, and rank count. Inference checkpoints live beside the output file under `<results-path>.checkpoints`.

To leave single-GPU inference running after disconnecting from SSH, run the launcher from the repository root with the project environment active.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_inference.sh "$FORGET"
tail -f outputs/snpo_v1/logs/inference.log
```

The launcher returns immediately and prints the PID. It uses the configured adapter directory and accepts the same inference options, including `--adapter-path`, `--set inference.batch_size=4`, and `--resume-inference`. Set `INFERENCE_LOG` to choose a different log file.

## Optional checks

```bash
snpo --mode inspect-config --model-name-or-path "$MODEL"
snpo --mode inspect-dataset --model-name-or-path "$MODEL" --forget-path "$FORGET" --device cpu
CUDA_VISIBLE_DEVICES=0 snpo --mode dry-run --model-name-or-path "$MODEL" --forget-path "$FORGET"
CUDA_VISIBLE_DEVICES=0 snpo --mode verify-loss --model-name-or-path "$MODEL"
OMP_NUM_THREADS=1 python -m pytest -q
```

`inspect-config` works with a standalone `config.json`. `--mode smoke` uses one short complete sample for a single optimizer step. Add `--verify-reload` to the training command to compare adapter logits after reload. With the test extra installed on a GPU host, use `python -m pytest -m gpu --run-gpu-integration -q -rs` to run the opt-in miniature model tests.

## Architecture and loss

The supplied Qwen3.6-35B-A3B config resolves to `Qwen3_5MoeForConditionalGeneration` in Transformers 5.24.1. It declares 40 decoder layers, with 30 Gated DeltaNet layers and 10 full-attention layers. Each token is routed to 8 of 256 experts. The checkpoint context limit is 262,144 tokens and the experiment uses a 131,072-token ceiling. Config-only inspection confirmed the following zero-based targets and tensor shapes. Repeat it for any different checkpoint revision. [Official model configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json) · [Transformers model implementation](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)

| Target | LoRA placement under `model.language_model.layers.26` |
| --- | --- |
| Layer 26 attention | Gated DeltaNet `linear_attn.in_proj_qkv.weight` rows `[0:2048]` (Q), `[2048:4096]` (K), and `[4096:8192]` (V) |
| Layer 26 expert 236 | `mlp.experts.gate_up_proj[236, :512, :]` (gate), `mlp.experts.gate_up_proj[236, 512:, :]` (up), and `mlp.experts.down_proj[236]` |

The rank-16 adapters have 352,256 trainable scalars, with 229,376 for QKV and 122,880 for expert 236. The two frozen expert tensors have shapes `[256, 1024, 2048]` and `[256, 2048, 512]` respectively. QKV adapters are layer-level. The expert wrapper groups the existing router assignments and applies low-rank updates only to the selected expert's projected activations. It reads views of the frozen stacked weights. The vision stack, router, original text weights, embeddings, and output head stay frozen.

The frozen prefix through L25 runs under `torch.no_grad()`. L26 and each following decoder layer use non-reentrant checkpointing by default, preserving input gradients through the frozen suffix to L26. The original weights and LoRA projection GEMMs use BF16. FP32 adapter master parameters keep AdamW moments in FP32. Training disables the KV cache and leaves the embedding outputs detached.

The optimized loss projects only supervised next-token positions and rematerializes small vocabulary chunks during backward. It computes cross-entropy and SimNPO in FP32, normalizes each sample by its own shifted supervised-token count, then averages samples. `--mode verify-loss` reports optimized and full-logit reference values and gradient errors for each adapter tensor on a short batch. Zero and unused gradients are reported separately. Target routing is left to the model.

Packing is disabled because the hybrid model's recurrent and convolution states require verified per-sample isolation. Dynamic padding, optional length bucketing, and gradient accumulation are available.

## CUDA memory profile

```bash
snpo --mode profile --model-name-or-path "$MODEL"
```

This profiles exactly 2,048, 4,096, 8,192, 11,000, and 16,384 tokens. Each case uses one synthetic input with about 75% supervised tokens, one backward pass, and one AdamW step with fresh optimizer state and the same initial adapter. Profiling uses one micro-batch per optimizer step to make lengths directly comparable. Training uses the configured accumulation count.

The JSON report defaults to `outputs/snpo_v1/logs/memory_profile.json`. It includes model-loading usage, allocator peaks for forward, backward and optimizer step, overall per-case allocated and reserved peaks, phase and step durations, and input tokens per second. Byte counts are absolute PyTorch allocator measurements. Timing synchronizes CUDA at phase boundaries. The report includes the CUDA device's initial free and total memory. An out-of-memory case records the failing phase and exits nonzero after attempting the remaining exact lengths. If model loading runs out of memory, all cases are marked unrun. The profiler never changes precision or shortens a case.

## Validation status

CPU tests cover the optimized loss and targeted adapter gradients, label masking, expert isolation, serialization, reasoning extraction, two-rank Accelerate DDP sample weighting with Gloo, and separate miniature train and inference runs. Config-only inspection passed with the supplied Qwen3.6 `config.json`. With a synthetic tokenizer, the supplied chat template preserved `reasoning_content` and produced the expected supervised spans, structural delimiters, and thinking-mode prefills. The supplied generation config loaded EOS token IDs `248046` and `248044` and pad token ID `248044`. The shipped tokenizer's token offsets and the weight shards remain to be checked with a deployment copy. [Official chat template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) · [Official generation configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/generation_config.json)

Single-GPU BF16 execution, NCCL execution, full-checkpoint training and generation, and the memory and throughput figures for the five profile lengths remain pending GPU-server validation. The 80–96 GB target is a profiling goal.
