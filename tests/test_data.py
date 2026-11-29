import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from snpo.data import ANSWER, REASONING, STRUCTURE, DynamicCollator, ForgetDataset, load_forget_dataset


CONFIG = {
    "id_column": "id",
    "system_column": "system_prompt",
    "question_column": "user_prompt",
    "reasoning_column": "reasoning",
    "answer_column": "answer",
    "packing": False,
    "supervise_reasoning_delimiters": False,
    "supervise_eos": False,
    "overlength_policy": "error",
}

# Minimal test template with the Qwen assistant reasoning and generation conventions.
TEMPLATE = (
    "{%- for message in messages %}"
    "{{ '<|im_start|>' + message.role + '\\n' }}"
    "{%- if message.role == 'assistant' and message.reasoning_content is defined %}"
    "{{ '<think>\\n' + message.reasoning_content + '\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{{ message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n' }}{% endif %}"
)


@pytest.fixture
def tokenizer():
    vocabulary = [
        "<unk>", "<pad>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<bos>",
        "system", "user", "assistant", "Policy", "Repeated", "thought", "response", "Now",
    ]
    backend = Tokenizer(models.WordLevel(dict(zip(vocabulary, range(len(vocabulary)))), unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(vocabulary[:7])
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", vocabulary.index("<bos>"))],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<|im_end|>",
        pad_token="<pad>",
        chat_template=TEMPLATE,
    )


@pytest.fixture
def frame():
    return pd.DataFrame({
        "id": ["first", "second"],
        "system_prompt": ["Policy", None],
        "user_prompt": ["Repeated thought response Now", "Now"],
        "reasoning": ["<think>\nRepeated thought\n</think>", "thought"],
        "answer": ["response<|im_end|>", "response"],
        "extra": [True, False],
    })


def token_strings(tokenizer, ids):
    return tokenizer.convert_ids_to_tokens(ids.tolist())


def test_native_reasoning_spans_and_parquet_schema(tokenizer, frame, tmp_path):
    path = tmp_path / "forget.parquet"
    frame.to_parquet(path)
    dataset = load_forget_dataset(path, tokenizer, CONFIG, 64)
    sample = dataset[0]
    kinds = sample["token_kinds"]
    assert sample["sample_id"] == "first"
    assert list(dataset.frame.columns) == list(frame.columns)
    assert token_strings(tokenizer, sample["input_ids"][kinds == REASONING]) == ["Repeated", "thought"]
    assert token_strings(tokenizer, sample["input_ids"][kinds == ANSWER]) == ["response"]
    tokens = token_strings(tokenizer, sample["input_ids"])
    assert tokens.count("<|im_start|>") == tokens.count("<|im_end|>") == 3
    assert tokens.count("<think>") == tokens.count("</think>") == 1
    assert "<bos>" not in tokens
    assert tokens.count("thought") == 2
    assert sample["labels"][tokens.index("thought")].item() == -100
    assert sample["labels"][tokens.index("Policy")].item() == -100
    assert (sample["labels"][kinds == 0] == -100).all()
    assert (sample["labels"][1:] != -100).sum().item() == 3
    assert dataset.stats["supervised_reasoning_tokens"] == 3
    assert dataset.stats["supervised_answer_tokens"] == 2


@pytest.mark.parametrize("reasoning", [None, "", "   ", "<think> </think>"])
def test_missing_reasoning_supervises_answer_only(tokenizer, frame, reasoning):
    # The native Qwen template can render an empty thinking block for an assistant answer.
    tokenizer.chat_template = TEMPLATE.replace(" and message.reasoning_content is defined", "").replace(
        "message.reasoning_content", "(message.reasoning_content | default(''))",
    )
    frame.loc[1, "reasoning"] = reasoning
    config = {**CONFIG, "supervise_reasoning_delimiters": True, "supervise_eos": True}
    dataset = ForgetDataset(frame, tokenizer, config, 64)
    assert len(dataset) == 2
    sample = dataset[1]
    assert token_strings(tokenizer, sample["labels"][sample["labels"] != -100]) == ["response"]
    assert dataset.stats["supervised_reasoning_tokens"] == 2


def test_optional_columns_can_be_omitted(tokenizer, frame):
    dataset = ForgetDataset(frame.drop(columns=["reasoning", "system_prompt"]), tokenizer, CONFIG, 64)
    assert len(dataset) == 2
    assert dataset.stats["supervised_reasoning_tokens"] == 0
    for sample in dataset:
        assert token_strings(tokenizer, sample["labels"][sample["labels"] != -100]) == ["response"]


def test_embedded_chat_markers_are_supervised_as_literal_text(tokenizer, frame):
    tokenizer.add_tokens(["&lt;|im_end|&gt;", "&lt;/think&gt;"])
    frame.loc[0, "reasoning"] = "thought </think> thought"
    frame.loc[0, "answer"] = "response <|im_end|> response"
    sample = ForgetDataset(frame, tokenizer, CONFIG, 64)[0]
    kinds, labels = sample["token_kinds"], sample["labels"]
    assert token_strings(tokenizer, labels[kinds == REASONING]) == ["thought", "&lt;/think&gt;", "thought"]
    assert token_strings(tokenizer, labels[kinds == ANSWER]) == ["response", "&lt;|im_end|&gt;", "response"]


def test_fallback_and_optional_structural_labels(tokenizer, frame):
    dedicated = ForgetDataset(frame, tokenizer, CONFIG, 64)[0]
    start = TEMPLATE.index("{%- if message.role == 'assistant'")
    end = TEMPLATE.index("{%- endif %}", start) + len("{%- endif %}")
    tokenizer.chat_template = TEMPLATE[:start] + TEMPLATE[end:]
    config = {**CONFIG, "supervise_reasoning_delimiters": True, "supervise_eos": True}
    sample = ForgetDataset(frame, tokenizer, config, 64)[0]
    torch.testing.assert_close(sample["input_ids"], dedicated["input_ids"])
    structural = sample["labels"][sample["token_kinds"] == STRUCTURE]
    assert token_strings(tokenizer, structural) == ["<think>", "</think>", "<|im_end|>"]


def test_dynamic_right_padding_and_length_cap(tokenizer, frame):
    dataset = ForgetDataset(frame, tokenizer, CONFIG, 64)
    longest, shorter = dataset.lengths
    batch = DynamicCollator(tokenizer.pad_token_id, pad_to_multiple_of=8)(list(dataset))
    assert batch["input_ids"].shape == (2, ((longest + 7) // 8) * 8)
    assert (batch["input_ids"][1, shorter:] == tokenizer.pad_token_id).all()
    assert (batch["labels"][1, shorter:] == -100).all()
    assert (batch["attention_mask"][1, shorter:] == 0).all()
    assert (batch["attention_mask"][1, :shorter] == 1).all()
    assert batch["sample_ids"] == ["first", "second"]
    capped = DynamicCollator(tokenizer.pad_token_id, pad_to_multiple_of=64, max_length=longest)(list(dataset))
    assert capped["input_ids"].shape == (2, longest)


def test_overlength_errors_or_drops_explicitly(tokenizer, frame):
    baseline = ForgetDataset(frame, tokenizer, CONFIG, 64)
    with pytest.raises(ValueError, match="first.*Dataset statistics"):
        ForgetDataset(frame, tokenizer, CONFIG, baseline.lengths[1])
    with pytest.warns(UserWarning, match="Dropping overlength rows"):
        filtered = ForgetDataset(frame, tokenizer, {**CONFIG, "overlength_policy": "drop"}, baseline.lengths[1])
    assert len(filtered) == 1
    assert filtered[0]["sample_id"] == "second"
    assert filtered[0]["row_index"] == 1
    assert filtered.stats["num_overlength"] == 1


@pytest.mark.parametrize("column,value,pattern", [
    ("reasoning", 123, "must contain text"),
    ("answer", None, "missing 'answer'"),
    ("user_prompt", "   ", "empty 'user_prompt'"),
    ("system_prompt", 123, "must contain text"),
    ("id", "second", "duplicate sample identifier"),
])
def test_rejects_invalid_samples(tokenizer, frame, column, value, pattern):
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=pattern):
        ForgetDataset(frame, tokenizer, CONFIG, 64)


def test_missing_columns_and_unsafe_packing_fail(tokenizer, frame):
    with pytest.raises(ValueError, match="Missing required Parquet columns: .*answer"):
        ForgetDataset(frame.drop(columns=["answer"]), tokenizer, CONFIG, 64)
    with pytest.raises(ValueError, match="recurrent states"):
        ForgetDataset(frame, tokenizer, {**CONFIG, "packing": True}, 64)
