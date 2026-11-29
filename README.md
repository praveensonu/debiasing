# snpo_v1

Unlearn selected text responses and reasoning traces in Qwen3.6-35B-A3B. Like OARS SimNPO, the training script loads the model and forget data, trains the selected LoRA parameters, and saves the adapter. The Qwen model loader freezes the vision encoder and all base weights before adding layer- and expert-specific LoRA. [OARS unlearning code](https://github.com/praveensonu/OARS/tree/main/unlearning)

```bash
MODEL=/path/to/Qwen3.6-35B-A3B
FORGET=/path/to/forget.parquet
python scripts/train_snpo.py --model-name-or-path "$MODEL" --forget-path "$FORGET"
```

## Setup

Use Python 3.11 or newer and a CUDA-enabled PyTorch build compatible with your GPU and driver. Install that PyTorch build first, then install the project.

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=1 python -m pytest -q
```

The default tests use CPU tensors, synthetic Parquet files, and miniature Qwen models. On the GPU server, run the opt-in integration tests with locally generated miniature weights. The two-GPU test requires NCCL and two visible BF16 GPUs. Each test skips if its required hardware is unavailable.

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 \
  python -m pytest -m gpu --run-gpu-integration -q -rs
```

Use the original BF16 safetensors checkpoint. A local checkpoint directory avoids Hub access at run time. Approximately 35 billion BF16 weights alone occupy about 65 GiB. Actual peak use depends on the GPU, CUDA backend, sample length, and supervised-token fraction. Measure it on the intended 80–96 GB device before training. PyTorch fallbacks for the hybrid attention layers can be slow at long sequence lengths.

## Input and preflight

The forget Parquet file must have unique `id` values and the columns `system_prompt`, `user_prompt`, `reasoning`, and `answer`. The system value can be null. The dataset renders each row with the native Qwen chat template and identifies the reasoning and answer directly in the last assistant turn. Override column names in [configs/snpo_v1.yaml](configs/snpo_v1.yaml) or with repeated `--set section.key=value` arguments. A separate evaluation file needs only the ID and prompt columns.

```bash
export CUDA_VISIBLE_DEVICES=0

snpo --mode inspect-config --model-name-or-path "$MODEL"
snpo --mode inspect-dataset --model-name-or-path "$MODEL" --forget-path "$FORGET" --device cpu
snpo --mode dry-run --model-name-or-path "$MODEL" --forget-path "$FORGET"
snpo --mode smoke --model-name-or-path "$MODEL" --forget-path "$FORGET"
snpo --mode verify-loss --model-name-or-path "$MODEL"
```

`inspect-config` can point to a directory containing only the official `config.json`, or to the model ID if the Hub is accessible. It builds the module layout on the PyTorch `meta` device and reports shapes without loading checkpoint shards, tokenizers, or allocating CUDA memory. `inspect-model` inspects the loaded checkpoint. Dataset inspection displays sample text and supervised spans. Dry-run mode validates the architecture and dataset without training. Smoke mode executes a full optimizer step on the shortest complete sample that fits `--smoke-max-length` (default 512). Use a short valid smoke dataset if none fits. Overlength examples fail by default. Set `data.overlength_policy=drop` to explicitly drop them from training. The context limit is an upper bound, and batches pad to their current length, optionally rounded up to a multiple.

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

## Training and inference

A single Accelerator manages device selection, DDP, optimizer and scheduler preparation, and synchronization. The plain launch uses one GPU without a process group. The model loads directly in BF16 and keeps the adapters and optimizer state in FP32, so the Accelerator uses no autocast.

```bash
python scripts/infer_snpo.py --adapter-path outputs/snpo_v1 --dataset-path "$FORGET"
python scripts/run_snpo.py --model-name-or-path "$MODEL" --forget-path "$FORGET"
```

For five GPUs, use Accelerate DDP with one full BF16 replica per GPU. DDP synchronizes only the trainable adapters. Each GPU must fit the full model and its working activations.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 accelerate launch --multi_gpu --num_processes 5 scripts/run_snpo.py \
  --model-name-or-path "$MODEL" --forget-path "$FORGET"
```

Set `CUDA_VISIBLE_DEVICES` to the allocated device IDs and match `--num_processes` to the replica count. Local ranks map to devices in that order. Watch the free memory on each GPU when selecting replicas. Override `output.adapter_dir`, `output.logging_dir`, `output.results_path`, and `output.profile_path` to select deployment paths. Use `--set model.revision=<commit>` when loading from the Hub to pin the checkpoint.

Set accumulation through `training.gradient_accumulation_steps`. SimNPO normalizes each step over its real samples, including when ranks have unequal numbers of inputs in the last step. Metrics go to `outputs/snpo_v1/logs/training.jsonl`. Add `--verify-reload` to compare logits after loading the saved adapter into a fresh base. To enable checkpointed training, set `training.checkpoint_steps` to a positive interval, then resume with `--resume-training outputs/snpo_v1/checkpoints/step-00000001` and the same training configuration, input file, and GPU count. When replaying from an older checkpoint, use a fresh output directory to preserve later checkpoints.

Inference uses the prompt columns, native thinking template, and trained adapter. It generates within each row's remaining context budget and appends `reasoning_snpo` and `answer_snpo`, plus optional diagnostics. The default output is `results/snpo_v1.parquet`. Resume with `--resume-inference` using the same input, adapter, generation options, and rank count. Per-rank checkpoints live beside the result file under `<results-path>.checkpoints`.

## Validation status

CPU tests cover the optimized loss and targeted adapter gradients, label masking, expert isolation, serialization, reasoning extraction, two-rank Accelerate DDP sample weighting with Gloo, and the miniature CLI pipeline. Config-only inspection passed with the supplied Qwen3.6 `config.json`. With a synthetic tokenizer, the supplied chat template preserved `reasoning_content` and produced the expected supervised spans, structural delimiters, and thinking-mode prefills. The supplied generation config loaded EOS token IDs `248046` and `248044` and pad token ID `248044`. The shipped tokenizer's token offsets and the weight shards remain to be checked with a deployment copy. [Official chat template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) · [Official generation configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/generation_config.json)

Single-GPU BF16 execution, NCCL execution, full-checkpoint training and generation, and the memory and throughput figures for the five profile lengths remain pending GPU-server validation. The 80–96 GB target is a profiling goal.
