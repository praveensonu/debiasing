"""Text generation with the unmerged adapter and resumable, rank-local results."""

import fcntl
import hashlib
import itertools
import json
import logging
import re
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from .data import build_prompt_messages, validate_frame

LOGGER = logging.getLogger(__name__)
REASONING_TAG = re.compile(r"</?think>")
OUTPUT_COLUMNS = {"reasoning_snpo": pa.string(), "answer_snpo": pa.string()}
DIAGNOSTICS = {
    "raw_output_snpo": pa.string(),
    "generation_status_snpo": pa.string(),
    "generated_tokens_snpo": pa.int64(),
    "reasoning_tokens_snpo": pa.int64(),
    "answer_tokens_snpo": pa.int64(),
}


@dataclass(frozen=True)
class ParsedGeneration:
    reasoning: str
    answer: str
    status: str


def parse_generation(text: str, *, reasoning_open: bool = False) -> ParsedGeneration:
    """Parse the native Qwen thinking markers, including an opener in the prompt."""
    markers = list(REASONING_TAG.finditer(text))
    close = next((match for match in markers if match[0] == "</think>"), None)
    if close is None:
        content = REASONING_TAG.sub("", text).strip()
        if reasoning_open or markers:
            return ParsedGeneration(content, "", "unclosed_reasoning")
        return ParsedGeneration("", content, "answer_only" if content else "empty_generation")

    before, after = text[:close.start()], text[close.end():]
    reasoning = REASONING_TAG.sub("", before).strip()
    answer = REASONING_TAG.sub("", after).strip()
    opens = [marker for marker in markers if marker[0] == "<think>"]
    expected_opens = 0 if reasoning_open else 1
    if len(opens) > expected_opens or any(marker.start() > close.start() for marker in opens):
        status = "malformed_delimiters"
    elif len(markers) - len(opens) > 1:
        status = "malformed_delimiters"
    elif opens and text[:opens[0].start()].strip():
        status = "malformed_delimiters"
    elif not reasoning_open and not opens:
        status = "missing_opening_delimiter"
    else:
        status = "complete" if answer else "empty_answer"
    return ParsedGeneration(reasoning, answer, status)


def _token_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def prepare_prompt(tokenizer, messages, enable_thinking: bool) -> tuple[list[int], bool]:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if not isinstance(rendered, str):
        raise ValueError("The checkpoint must provide a native text chat template")
    ids = _token_ids(tokenizer, rendered)
    if not ids:
        raise ValueError("The native chat template produced an empty generation prompt")
    return ids, rendered.rstrip().endswith("<think>")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _active_adapter_hash(model, adapter_path) -> str:
    from .model import FusedExpertLoRA, LoRALinear, LowRankUpdate, SlicedLoRALinear, adapter_parameters

    try:
        params = sorted(adapter_parameters(model), key=lambda item: item[0])
    except AttributeError as error:
        raise ValueError("Inference requires an injected SimNPO adapter") from error
    if not params:
        raise ValueError("Inference requires an injected SimNPO adapter")
    if any(not module.enabled for module in model.modules() if isinstance(module, (FusedExpertLoRA, LoRALinear, SlicedLoRALinear))):
        raise ValueError("Inference requires all injected SimNPO adapters to be enabled")
    # Hash the adapter actually attached to this model. The base weights stay on GPU.
    digest = hashlib.sha256()
    for name, parameter in params:
        digest.update(name.encode())
        digest.update(str((tuple(parameter.shape), parameter.dtype)).encode())
        data = parameter.detach().cpu().contiguous().view(torch.uint8)
        digest.update(data.numpy().tobytes())
    for name, module in model.named_modules():
        if isinstance(module, LowRankUpdate):
            digest.update(f"{name}:{module.scaling}".encode())
    if adapter_path is not None:
        metadata = Path(adapter_path) / "adapter_config.json"
        if metadata.is_file():
            digest.update(_file_hash(metadata).encode())
    return digest.hexdigest()


def _diagnostic_columns(setting) -> list[str]:
    if setting is True:
        return list(DIAGNOSTICS)
    if setting is False:
        return []
    if isinstance(setting, list) and all(isinstance(name, str) and name in DIAGNOSTICS for name in setting) and len(set(setting)) == len(setting):
        return setting
    raise ValueError("inference.diagnostics must be a boolean or a list of unique diagnostic column names")


def _checkpoints(directory: Path, manifest: dict, resume: bool) -> None:
    path = directory / "manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"Inference checkpoints exist at {directory}; use --resume-inference or a different output path")
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Inference checkpoint at {directory} differs in input, adapter, rank count, or generation settings")
        return
    if any(directory.glob("rank-*.sqlite3")):
        raise ValueError(f"Inference checkpoint at {directory} is missing its manifest")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def _exclusive_results(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another inference run is writing to {directory}") from error
        yield


def _on_rank_zero(action, rank, world_size):
    if world_size == 1:
        action()
        return
    result = [None]
    error = None
    if rank == 0:
        try:
            action()
        except Exception as caught:
            error = caught
            result[0] = str(caught)
    dist.broadcast_object_list(result, src=0)
    if error is not None:
        raise error
    if result[0] is not None:
        raise RuntimeError(f"Rank 0 inference setup or merge failed: {result[0]}")


def _rank_db(directory: Path, rank: int) -> Path:
    return directory / f"rank-{rank}.sqlite3"


def _seed(device: torch.device, value: int) -> None:
    torch.random.default_generator.manual_seed(value)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(value)


def _generate(model, tokenizer, prompts, settings, budget, device, first_row):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Model tokenizer has neither a pad token nor an EOS token")
    width = max(map(len, prompts))
    input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts], device=device)
    sample = settings["do_sample"]
    sampling = {"temperature": settings["temperature"], "top_p": settings["top_p"]} if sample else {}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        _seed(device, (settings["seed"] + first_row) % (1 << 63))
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=mask,
            max_new_tokens=budget,
            pad_token_id=pad_id,
            do_sample=sample,
            use_cache=True,
            synced_gpus=False,
            return_dict_in_generate=False,
            output_scores=False,
            output_logits=False,
            output_attentions=False,
            output_hidden_states=False,
            **sampling,
        )
    return generated[:, width:].cpu().tolist()


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _parse_response(tokenizer, raw, prompt_ids, reasoning_open):
    fallback = parse_generation(raw, reasoning_open=reasoning_open)
    native_parser = getattr(tokenizer, "parse_response", None)
    if not callable(native_parser) or getattr(tokenizer, "response_template", None) is None:
        return fallback
    if fallback.status in {"unclosed_reasoning", "malformed_delimiters", "missing_opening_delimiter"}:
        return fallback
    try:
        message = native_parser(raw, prefix=_decode(tokenizer, prompt_ids))
    except ValueError:
        return fallback
    if not isinstance(message, dict):
        return fallback
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    answer = message.get("content")
    return ParsedGeneration(
        reasoning.strip() if isinstance(reasoning, str) else fallback.reasoning,
        answer.strip() if isinstance(answer, str) else fallback.answer,
        fallback.status,
    )


def _result(ids, tokenizer, eos_ids, budget, prompt_ids, reasoning_open, diagnostic_columns):
    stop = next((i for i, token in enumerate(ids) if token in eos_ids), None)
    produced = ids if stop is None else ids[:stop]
    raw = _decode(tokenizer, produced)
    parsed = _parse_response(tokenizer, raw, prompt_ids, reasoning_open)
    reason = "eos" if stop is not None else "length" if len(ids) == budget else "stopped"
    row = {
        "reasoning_snpo": parsed.reasoning,
        "answer_snpo": parsed.answer,
        "generation_status_snpo": f"{parsed.status}:{reason}",
        "raw_output_snpo": raw,
        "generated_tokens_snpo": len(ids) if stop is None else stop + 1,
    }
    if "reasoning_tokens_snpo" in diagnostic_columns:
        row["reasoning_tokens_snpo"] = len(_token_ids(tokenizer, parsed.reasoning))
    if "answer_tokens_snpo" in diagnostic_columns:
        row["answer_tokens_snpo"] = len(_token_ids(tokenizer, parsed.answer))
    return row


def _failure(row: int, status: str) -> dict:
    LOGGER.error("Inference row %d failed (%s)", row, status)
    return {"reasoning_snpo": None, "answer_snpo": None, "generation_status_snpo": status}


def _merge(table, output: Path, directory: Path, world_size: int, diagnostic_columns) -> None:
    results = [None] * len(table)
    for rank in range(world_size):
        with closing(sqlite3.connect(_rank_db(directory, rank))) as db:
            for row, payload in db.execute("SELECT row, payload FROM results"):
                if not 0 <= row < len(results) or row % world_size != rank or results[row] is not None:
                    raise ValueError(f"Unexpected or duplicate checkpoint row {row} in rank {rank}")
                results[row] = json.loads(payload)
    if any(record is None for record in results):
        raise ValueError("Inference checkpoints do not cover every input row")
    columns = OUTPUT_COLUMNS | {name: DIAGNOSTICS[name] for name in diagnostic_columns}
    for name, dtype in columns.items():
        table = table.append_column(name, pa.array([row.get(name) for row in results], type=dtype))
    tmp = output.with_suffix(output.suffix + ".partial")
    pq.write_table(table, tmp, use_compliant_nested_type=False)
    tmp.replace(output)


@torch.inference_mode()
def run_inference(model, tokenizer, cfg, device, rank=0, world_size=1, adapter_path=None, resume=False):
    """Generate independently on each replica and write ordered Parquet on rank 0."""
    if world_size > 1 and (not dist.is_initialized() or (rank, world_size) != (dist.get_rank(), dist.get_world_size())):
        raise ValueError("Multi-GPU inference requires a matching initialized process group")
    if world_size == 1 and rank != 0:
        raise ValueError("Single-GPU inference requires rank 0")
    device = torch.device(device)
    data = cfg["data"]
    inference = cfg["inference"]
    source_value = inference.get("dataset_path") or data.get("forget_path")
    if not source_value:
        raise ValueError("Set inference.dataset_path or data.forget_path")
    source = Path(source_value)
    output = Path(cfg["output"]["results_path"])
    if source.resolve() == output.resolve():
        raise ValueError("Inference input and results must be different Parquet files")
    diagnostic_columns = _diagnostic_columns(inference.get("diagnostics", True))
    table = pq.read_table(source)
    collisions = set(OUTPUT_COLUMNS).union(diagnostic_columns).intersection(table.column_names)
    if collisions:
        raise ValueError(f"Inference result columns already exist in the input: {sorted(collisions)}")
    required = [data[name] for name in ("id_column", "system_column", "question_column")]
    missing = set(required).difference(table.column_names)
    if missing:
        raise ValueError(f"Missing required inference columns: {sorted(missing)}")
    frame = table.select(required).to_pandas(ignore_metadata=True)
    validate_frame(frame, data, training=False)

    max_length = cfg["model"]["max_seq_length"]
    batch_size = inference["batch_size"]
    max_new_tokens = inference["max_new_tokens"]
    if any(type(value) is not int or value < 1 for value in (batch_size, max_new_tokens)):
        raise ValueError("Inference batch_size and max_new_tokens must be positive integers")
    directory = output.with_suffix(output.suffix + ".checkpoints")
    adapter_hash = _active_adapter_hash(model, adapter_path)
    if world_size > 1:
        hashes = [None] * world_size
        dist.all_gather_object(hashes, adapter_hash)
        if len(set(hashes)) != 1:
            raise RuntimeError("Inference ranks have different active adapters")

    with ExitStack() as stack:
        def initialize():
            stack.enter_context(_exclusive_results(directory))
            _checkpoints(directory, {
                "version": 1,
                "input_sha256": _file_hash(source),
                "adapter_sha256": adapter_hash,
                "model": getattr(model.config, "_name_or_path", None),
                "model_commit": getattr(model.config, "_commit_hash", None),
                "model_revision": cfg["model"].get("revision"),
                "max_seq_length": max_length,
                "prompt_columns": required,
                "world_size": world_size,
                "inference": inference,
            }, resume)

        _on_rank_zero(initialize, rank, world_size)
        _infer_rows(model, tokenizer, frame, data, inference, max_length, device,
                    directory, rank, world_size, diagnostic_columns)
        if world_size > 1:
            dist.barrier()
        _on_rank_zero(lambda: _merge(table, output, directory, world_size, diagnostic_columns), rank, world_size)


def _infer_rows(model, tokenizer, frame, data, inference, max_length, device, directory, rank, world_size, diagnostic_columns):
    model.eval()
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
    row_numbers = iter(range(rank, len(frame), world_size))
    batch_size, max_new_tokens = inference["batch_size"], inference["max_new_tokens"]
    with closing(sqlite3.connect(_rank_db(directory, rank))) as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (row INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        complete = set()
        for row, payload in db.execute("SELECT row, payload FROM results"):
            if json.loads(payload)["generation_status_snpo"] != "error_cuda_oom":
                complete.add(row)
        while batch := list(itertools.islice(row_numbers, batch_size)):
            groups = {}
            for row in batch:
                if row in complete:
                    continue
                messages = build_prompt_messages(frame.iloc[row], data)
                ids, reasoning_open = prepare_prompt(tokenizer, messages, inference["enable_thinking"])
                budget = min(max_new_tokens, max_length - len(ids))
                if budget < 1:
                    with db:
                        db.execute("INSERT OR REPLACE INTO results VALUES (?, ?)", (row, json.dumps(_failure(row, "error_context_limit"))))
                    continue
                if budget < max_new_tokens:
                    LOGGER.warning("Inference row %d generation budget adjusted from %d to %d for the context limit", row, max_new_tokens, budget)
                groups.setdefault(budget, []).append((row, ids, reasoning_open))
            for budget, prompts in groups.items():
                oom = False
                try:
                    generated = _generate(model, tokenizer, [ids for _, ids, _ in prompts], inference, budget, device, prompts[0][0])
                except torch.cuda.OutOfMemoryError:
                    records = [(row, _failure(row, "error_cuda_oom")) for row, _, _ in prompts]
                    oom = True
                else:
                    records = [
                        (row, _result(new_ids, tokenizer, eos_ids, budget, prompt_ids, reasoning_open, diagnostic_columns))
                        for (row, prompt_ids, reasoning_open), new_ids in zip(prompts, generated, strict=True)
                    ]
                if oom and device.type == "cuda":
                    torch.cuda.empty_cache()
                with db:
                    db.executemany("INSERT OR REPLACE INTO results VALUES (?, ?)", ((row, json.dumps(record)) for row, record in records))
