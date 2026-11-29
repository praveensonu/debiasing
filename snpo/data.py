"""Validate forget data and supervise verified spans of the native chat template."""

import json
from numbers import Integral
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100
REASONING = 1
ANSWER = 2
STRUCTURE = 3
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class Span(NamedTuple):
    start: int
    end: int
    kind: int


def _missing(value):
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))


def _text(value, column, row_index, optional=False):
    if _missing(value):
        if optional:
            return None
        raise ValueError(f"Row {row_index}: missing {column!r}")
    if not isinstance(value, str):
        raise ValueError(f"Row {row_index}: {column!r} must contain text")
    if not value.strip() and not optional:
        raise ValueError(f"Row {row_index}: empty {column!r}")
    return value if value.strip() else None


def validate_frame(frame, data_config, *, training):
    """Check configured columns, row types and sample identifiers in file order."""
    fields = ["id", "system", "question"]
    if training:
        fields.extend(["reasoning", "answer"])
    columns = [data_config[f"{field}_column"] for field in fields]
    if len(set(columns)) != len(columns):
        raise ValueError("Data column mappings must be distinct")
    if not frame.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required Parquet columns: {missing}; found {list(frame.columns)}")
    if frame.empty:
        raise ValueError("Dataset has no rows")

    seen_ids = set()
    for row_index, row in enumerate(frame[columns].itertuples(index=False, name=None)):
        sample_id = row[0]
        if not ((isinstance(sample_id, str) and sample_id.strip()) or
                (isinstance(sample_id, Integral) and not isinstance(sample_id, bool))):
            raise ValueError(f"Row {row_index}: {columns[0]!r} must be a nonempty string or integer")
        if sample_id in seen_ids:
            raise ValueError(f"Row {row_index}: duplicate sample identifier {sample_id!r}")
        seen_ids.add(sample_id)
        for field, column, value in zip(fields[1:], columns[1:], row[1:]):
            _text(value, column, row_index, optional=field == "system")


def prompt_messages(system, question):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    return messages


def build_prompt_messages(row, data_config):
    system = row[data_config["system_column"]]
    if _missing(system) or not system.strip():
        system = None
    return prompt_messages(system, row[data_config["question_column"]])


def _assistant_content(tokenizer, reasoning, answer):
    terminal_tokens = tuple(dict.fromkeys(filter(None, (
        tokenizer.eos_token, tokenizer.bos_token, "<|im_end|>", "<|endoftext|>",
    ))))

    def clean(text, reasoning_field):
        text = text.strip()
        while text:
            previous = text
            for token in terminal_tokens:
                text = text.removeprefix(token).removesuffix(token).strip()
            if reasoning_field:
                text = text.removeprefix(THINK_OPEN).removesuffix(THINK_CLOSE).strip()
            if text == previous:
                break
        if not text:
            raise ValueError("Assistant reasoning and answer must each contain content after normalization")
        if any(token in text for token in (*terminal_tokens, THINK_OPEN, THINK_CLOSE, "<|im_start|>")):
            raise ValueError("Embedded chat control token in assistant content")
        return text

    return clean(reasoning, True), clean(answer, False)


def _render(tokenizer, messages, *, generation_prompt=False):
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=True,
        preserve_thinking=True,
    )
    if not isinstance(rendered, str):
        raise ValueError("The checkpoint must provide a native text chat template")
    return rendered


def _render_assistant(tokenizer, messages, reasoning, answer, data_config):
    used_text = [message["content"] for message in messages] + [reasoning, answer]
    reason_marker, answer_marker = "__SNPO_reasoning__", "__SNPO_answer__"
    while any(reason_marker in text or answer_marker in text for text in used_text):
        reason_marker += "_"
        answer_marker += "_"

    def render_pair(dedicated, reason_text, answer_text):
        assistant = {"role": "assistant", "content": answer_text}
        if dedicated:
            assistant["reasoning_content"] = reason_text
        else:
            assistant["content"] = f"{THINK_OPEN}\n{reason_text}\n{THINK_CLOSE}\n\n{answer_text}"
        return _render(tokenizer, [*messages, assistant])

    dedicated = True
    template = render_pair(dedicated, reason_marker, answer_marker)
    if reason_marker not in template:
        # Verify the fallback against the checkpoint's own thinking prefill.
        if not _render(tokenizer, messages, generation_prompt=True).rstrip().endswith(THINK_OPEN):
            raise ValueError("Cannot verify a native Qwen reasoning representation for this checkpoint")
        dedicated = False
        template = render_pair(dedicated, reason_marker, answer_marker)
    if template.count(reason_marker) != 1 or template.count(answer_marker) != 1:
        raise ValueError("The chat template must preserve one reasoning span and one answer span")

    prefix, suffix = template.split(reason_marker)
    if answer_marker not in suffix:
        raise ValueError("The chat template must put reasoning before the final answer")
    between, ending = suffix.split(answer_marker)
    if not prefix.rstrip().endswith(THINK_OPEN) or between.strip() != THINK_CLOSE:
        raise ValueError("The native assistant turn does not have the expected Qwen reasoning delimiters")

    terminal = ending.strip()
    if not terminal or terminal not in {tokenizer.eos_token, "<|im_end|>"}:
        raise ValueError(f"Unexpected native assistant turn ending {ending!r}")

    expected = f"{prefix}{reasoning}{between}{answer}{ending}"
    rendered = render_pair(dedicated, reasoning, answer)
    if rendered != expected:
        raise ValueError("The chat template changed or duplicated assistant content")

    reason_start = len(prefix)
    reason_end = reason_start + len(reasoning)
    answer_start = reason_end + len(between)
    answer_end = answer_start + len(answer)
    spans = [Span(reason_start, reason_end, REASONING), Span(answer_start, answer_end, ANSWER)]
    if data_config["supervise_reasoning_delimiters"]:
        open_end = len(prefix.rstrip())
        close_start = reason_end + between.index(THINK_CLOSE)
        spans.extend([
            Span(open_end - len(THINK_OPEN), open_end, STRUCTURE),
            Span(close_start, close_start + len(THINK_CLOSE), STRUCTURE),
        ])
    if data_config["supervise_eos"]:
        terminal_start = answer_end + ending.index(terminal)
        spans.append(Span(terminal_start, terminal_start + len(terminal), STRUCTURE))
    return rendered, sorted(spans)


def _token_kind(rendered, start, end, spans):
    overlaps = [span for span in spans if start < span.end and end > span.start]
    if not overlaps:
        return 0
    if len(overlaps) > 1:
        raise ValueError("A token crosses two assistant supervision spans")
    span = overlaps[0]
    # A tokenizer may merge leading whitespace with a content token.
    if start < span.start and rendered[start:span.start].strip():
        raise ValueError("A token crosses the beginning of an assistant supervision span")
    if end > span.end and rendered[span.end:end].strip():
        raise ValueError("A token crosses the end of an assistant supervision span")
    return span.kind


def encode_sample(row, row_index, tokenizer, data_config):
    reasoning, answer = _assistant_content(
        tokenizer, row[data_config["reasoning_column"]], row[data_config["answer_column"]],
    )
    rendered, spans = _render_assistant(
        tokenizer, build_prompt_messages(row, data_config), reasoning, answer, data_config,
    )
    encoded = tokenizer(
        rendered, add_special_tokens=False, truncation=False, return_offsets_mapping=True,
    )
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    offsets = encoded["offset_mapping"]
    if len(offsets) != ids.numel() or any(not 0 <= start <= end <= len(rendered) for start, end in offsets):
        raise ValueError("Tokenizer returned invalid character offsets")
    kinds = torch.tensor([
        _token_kind(rendered, start, end, spans) if start < end else 0 for start, end in offsets
    ], dtype=torch.uint8)
    if ids.numel() < 2 or not all(bool((kinds[1:] == kind).any()) for kind in (REASONING, ANSWER)):
        raise ValueError("Reasoning and answer must each contain supervised next-token labels")
    labels = ids.masked_fill(kinds == 0, IGNORE_INDEX)
    sample_id = row[data_config["id_column"]]
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "token_kinds": kinds,
        "sample_id": int(sample_id) if isinstance(sample_id, Integral) else sample_id,
        "row_index": row_index,
    }


class ForgetDataset(Dataset):
    def __init__(self, frame, tokenizer, data_config, max_seq_length):
        if data_config["packing"]:
            raise ValueError(
                "Sequence packing is unavailable for Qwen's hybrid attention: independent "
                "convolutional and recurrent states have not been verified. Use dynamic padding."
            )
        if not tokenizer.is_fast:
            raise ValueError("Preprocessing requires the checkpoint's fast tokenizer for character offsets")
        overlength_policy = data_config["overlength_policy"]
        if overlength_policy not in ("error", "drop"):
            raise ValueError("Overlength policy must be 'error' or 'drop'")
        if max_seq_length < 2:
            raise ValueError("Maximum sequence length must be at least two tokens")
        validate_frame(frame, data_config, training=True)
        self.frame = frame
        self.samples = []
        self.lengths = []
        all_lengths = []
        overlength = []
        reason_count = answer_count = 0
        columns = [data_config[f"{field}_column"] for field in ("id", "system", "question", "reasoning", "answer")]
        for row_index, values in enumerate(frame[columns].itertuples(index=False, name=None)):
            row = dict(zip(columns, values))
            try:
                sample = encode_sample(row, row_index, tokenizer, data_config)
            except (ValueError, NotImplementedError) as exc:
                raise ValueError(f"Row {row_index}, sample {row[data_config['id_column']]!r}: {exc}") from exc
            length = sample["input_ids"].numel()
            all_lengths.append(length)
            kinds = sample["token_kinds"][1:]
            reason_count += int((kinds == REASONING).sum())
            answer_count += int((kinds == ANSWER).sum())
            if length > max_seq_length:
                overlength.append((sample["sample_id"], length))
                continue
            self.samples.append(sample)
            self.lengths.append(length)

        self.stats = {
            "num_samples": len(all_lengths),
            "train_samples": len(self.samples),
            "num_overlength": len(overlength),
            "min_length": min(all_lengths),
            "max_length": max(all_lengths),
            "mean_length": float(np.mean(all_lengths)),
            "median_length": float(np.median(all_lengths)),
            **{f"p{p}_length": float(np.percentile(all_lengths, p)) for p in (90, 95, 99)},
            "supervised_reasoning_tokens": reason_count,
            "supervised_answer_tokens": answer_count,
        }
        if overlength:
            details = f"{len(overlength)} rows exceed {max_seq_length} tokens, including {overlength[:10]!r}"
            if overlength_policy == "error" or not self.samples:
                raise ValueError(f"{details}. Dataset statistics: {json.dumps(self.stats)}")
            warnings.warn(f"Dropping overlength rows: {details}", stacklevel=2)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def load_forget_dataset(path, tokenizer, data_config, max_seq_length):
    if not path:
        raise ValueError("Set data.forget_path to the forget dataset Parquet file")
    return ForgetDataset(pd.read_parquet(path, engine="pyarrow"), tokenizer, data_config, max_seq_length)


def load_dataset(config, tokenizer):
    data = config["data"]
    return load_forget_dataset(data["forget_path"], tokenizer, data, config["model"]["max_seq_length"])


class DynamicCollator:
    def __init__(self, pad_token_id, pad_to_multiple_of=None, max_length=None):
        if pad_token_id is None:
            raise ValueError("The native tokenizer must define a padding token")
        if pad_to_multiple_of is not None and pad_to_multiple_of < 1:
            raise ValueError("Padding multiple must be positive or null")
        self.pad_token_id = pad_token_id
        self.multiple = pad_to_multiple_of
        self.max_length = max_length

    def __call__(self, samples):
        longest = max(sample["input_ids"].numel() for sample in samples)
        if self.max_length is not None and longest > self.max_length:
            raise ValueError("Sample exceeds the configured maximum sequence length")
        padded_length = longest
        if self.multiple:
            rounded = ((longest + self.multiple - 1) // self.multiple) * self.multiple
            if self.max_length is None or rounded <= self.max_length:
                padded_length = rounded
        defaults = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": IGNORE_INDEX, "token_kinds": 0}
        batch = {
            key: samples[0][key].new_full((len(samples), padded_length), value)
            for key, value in defaults.items()
        }
        for index, sample in enumerate(samples):
            length = sample["input_ids"].numel()
            for key in defaults:
                batch[key][index, :length] = sample[key]
        batch["sample_ids"] = [sample["sample_id"] for sample in samples]
        batch["row_indices"] = [sample["row_index"] for sample in samples]
        return batch


def make_collator(config, tokenizer):
    return DynamicCollator(
        tokenizer.pad_token_id, config["data"]["pad_to_multiple_of"], config["model"]["max_seq_length"],
    )


def verify_preprocessing(dataset, tokenizer, count=2):
    print(json.dumps(dataset.stats, indent=2))
    for sample in dataset.samples[:count]:
        ids = sample["input_ids"].tolist()
        kinds = sample["token_kinds"].tolist()
        print(f"Sample {sample['sample_id']!r}")
        print(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        start = 0
        for end in range(1, len(kinds) + 1):
            if end == len(kinds) or kinds[end] != kinds[start]:
                if kinds[start]:
                    name = {REASONING: "reasoning", ANSWER: "answer", STRUCTURE: "structure"}[kinds[start]]
                    text = tokenizer.decode(ids[start:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    print(f"  [{start}, {end}) {name}: {text!r}")
                start = end
