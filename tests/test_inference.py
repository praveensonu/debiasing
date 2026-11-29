import os
from dataclasses import asdict
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from accelerate import PartialState

from snpo.inference import parse_generation, prepare_prompt, run_inference
from snpo.training import make_accelerator


@pytest.mark.parametrize(
    ('text', 'reasoning_open', 'expected'),
    [
        ('<think>some reasoning</think>answer', False, ('some reasoning', 'answer', 'complete')),
        ('some reasoning</think>answer', True, ('some reasoning', 'answer', 'complete')),
        ('some reasoning</think>answer', False, ('some reasoning', 'answer', 'missing_opening_delimiter')),
        ('some reasoning', True, ('some reasoning', '', 'unclosed_reasoning')),
        ('<think>some reasoning', False, ('some reasoning', '', 'unclosed_reasoning')),
        ('<think></think>answer', False, ('', 'answer', 'complete')),
        ('<think>some reasoning</think>', False, ('some reasoning', '', 'empty_answer')),
        ('<think><think>reasoning</think>answer</think>', False, ('reasoning', 'answer', 'malformed_delimiters')),
        ('answer', False, ('', 'answer', 'answer_only')),
        ('', False, ('', '', 'empty_generation')),
    ],
)
def test_reasoning_parser(text, reasoning_open, expected):
    result = parse_generation(text, reasoning_open=reasoning_open)
    assert tuple(asdict(result).values()) == expected


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        assert [message['role'] for message in messages] in (['user'], ['system', 'user'])
        text = ''.join(f"<{msg['role']}>{msg['content']}" for msg in messages) + '<assistant>'
        return text + ('<think>\n' if enable_thinking else '')

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {'input_ids': [ord(character) + 10 for character in text]}

    def decode(self, ids, **kwargs):
        return ''.join(chr(token - 10) if token >= 10 else f'<special:{token}>' for token in ids)


class RecordingModel(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.adapter_delta = torch.nn.Parameter(torch.tensor([2.0]))
        self.config = SimpleNamespace(_name_or_path='dummy')
        self.generation_config = SimpleNamespace(eos_token_id=[0, 1])
        self.calls = []
        self.next_error = None

    def generate(self, input_ids, attention_mask, max_new_tokens, pad_token_id, **kwargs):
        assert not torch.is_grad_enabled() and not self.training
        assert kwargs['use_cache'] and not kwargs['synced_gpus']
        assert (input_ids[~attention_mask.bool()] == pad_token_id).all()
        assert (attention_mask.cummax(dim=1).values == attention_mask).all()
        prompts = [self.tokenizer.decode(tokens[mask.bool()].tolist()) for tokens, mask in zip(input_ids, attention_mask)]
        assert all(prompt.endswith('<assistant><think>\n') for prompt in prompts)
        assert all('old-' not in prompt for prompt in prompts)
        self.calls.append((prompts, max_new_tokens))
        if self.next_error is not None:
            error, self.next_error = self.next_error, None
            raise error
        text = f'r</think>adapter-{int(self.adapter_delta.item())}'
        ids = self.tokenizer(text, add_special_tokens=False)['input_ids'] + [1]
        return torch.cat((input_ids, input_ids.new_tensor(ids[:max_new_tokens]).expand(len(input_ids), -1)), dim=1)


def make_inference_case(tmp_path, monkeypatch):
    monkeypatch.setattr('snpo.model.adapter_parameters', lambda model: [('adapter_delta', model.adapter_delta)])
    source, output = tmp_path / 'forget.parquet', tmp_path / 'out' / 'results.parquet'
    table = pa.table({
        'record': [5, 2, 7],
        'policy': [None, 'be helpful', 'be clear'],
        'question': ['hi', 'hello', 'world'],
        'reasoning': ['old-r1', 'old-r2', 'old-r3'],
        'answer': ['old-a1', 'old-a2', 'old-a3'],
        'other': pa.array([{'id': [1, 2]}, None, {'id': []}]),
    }).replace_schema_metadata({b'metadata': b'original metadata'})
    pq.write_table(table, source, use_compliant_nested_type=False)
    cfg = {
        'model': {'max_seq_length': 200},
        'data': {'forget_path': str(source), 'id_column': 'record', 'system_column': 'policy', 'question_column': 'question',
                 'reasoning_column': 'reasoning', 'answer_column': 'answer'},
        'inference': {'dataset_path': None, 'enable_thinking': True, 'batch_size': 2, 'max_new_tokens': 28,
                      'temperature': 0.6, 'top_p': 0.95, 'seed': 42, 'do_sample': False},
        'output': {'results_path': str(output)},
    }
    tokenizer = CharacterTokenizer()
    return RecordingModel(tokenizer), tokenizer, cfg, pq.read_table(source), output


def test_native_template_prompt_uses_generation_thinking_flag():
    tokenizer = CharacterTokenizer()
    messages = [{'role': 'user', 'content': 'message'}]
    ids, opened = prepare_prompt(tokenizer, messages, True)
    assert opened and tokenizer.decode(ids) == '<user>message<assistant><think>\n'
    assert not prepare_prompt(tokenizer, messages, False)[1]


def test_uses_native_response_parser_with_prompt_when_available(tmp_path, monkeypatch):
    model, tokenizer, cfg, _, output = make_inference_case(tmp_path, monkeypatch)
    tokenizer.response_template = {'schema': 'fixture'}

    def parse_response(text, *, prefix):
        assert text == 'r</think>adapter-2'
        assert prefix.endswith('<assistant><think>\n')
        return {'reasoning_content': 'r', 'content': 'adapter-2'}

    tokenizer.parse_response = parse_response
    run_inference(model, tokenizer, cfg, PartialState(cpu=True))
    assert pq.read_table(output)['answer_snpo'].to_pylist() == ['adapter-2'] * 3


def test_inference_parquet_resume_preserves_order_schema_and_adapter(tmp_path, monkeypatch):
    model, tokenizer, cfg, table, output = make_inference_case(tmp_path, monkeypatch)
    model.next_error = RuntimeError('simulate interruption')
    with pytest.raises(RuntimeError, match='interruption'):
        run_inference(model, tokenizer, cfg, PartialState(cpu=True))
    assert not output.exists()
    run_inference(model, tokenizer, cfg, PartialState(cpu=True), resume=True)
    saved = pq.read_table(output)
    assert saved.select(table.column_names).equals(table, check_metadata=True)
    assert saved['reasoning_snpo'].to_pylist() == ['r'] * 3
    assert saved['answer_snpo'].to_pylist() == ['adapter-2'] * 3
    assert saved['generation_status_snpo'].to_pylist() == ['complete:eos'] * 3
    assert not any('<special:1>' in item for item in saved['raw_output_snpo'].to_pylist())
    call_count = len(model.calls)
    run_inference(model, tokenizer, cfg, PartialState(cpu=True), resume=True)
    assert len(model.calls) == call_count
    with torch.no_grad():
        model.adapter_delta.zero_()
    with pytest.raises(ValueError, match='differs in input, adapter'):
        run_inference(model, tokenizer, cfg, PartialState(cpu=True), resume=True)


def test_inference_works_without_a_system_prompt_column(tmp_path, monkeypatch):
    model, tokenizer, cfg, table, output = make_inference_case(tmp_path, monkeypatch)
    pq.write_table(table.select(['record', 'question']), cfg['data']['forget_path'])
    run_inference(model, tokenizer, cfg, PartialState(cpu=True))
    saved = pq.read_table(output)
    assert saved['record'].to_pylist() == [5, 2, 7]
    assert saved['answer_snpo'].to_pylist() == ['adapter-2'] * 3


def test_inference_adjusts_individual_budgets_and_records_context_failures(tmp_path, monkeypatch):
    model, tokenizer, cfg, _, output = make_inference_case(tmp_path, monkeypatch)
    cfg['model']['max_seq_length'] = 43
    cfg['inference']['diagnostics'] = ['generation_status_snpo']
    run_inference(model, tokenizer, cfg, PartialState(cpu=True))
    saved = pq.read_table(output)
    assert model.calls[0][1] == 16
    assert saved['answer_snpo'].to_pylist()[1:] == [None, None]
    assert saved['generation_status_snpo'].to_pylist()[1:] == ['error_context_limit'] * 2
    assert 'raw_output_snpo' not in saved.column_names


def test_inference_resumes_oom_rows_without_regenerating_successes(tmp_path, monkeypatch):
    model, tokenizer, cfg, _, output = make_inference_case(tmp_path, monkeypatch)
    model.next_error = torch.cuda.OutOfMemoryError('fake OOM')
    run_inference(model, tokenizer, cfg, PartialState(cpu=True))
    assert pq.read_table(output)['generation_status_snpo'].to_pylist() == ['error_cuda_oom'] * 2 + ['complete:eos']
    run_inference(model, tokenizer, cfg, PartialState(cpu=True), resume=True)
    assert len(model.calls) == 3
    assert pq.read_table(output)['generation_status_snpo'].to_pylist() == ['complete:eos'] * 3


def test_inference_requires_attached_adapter(tmp_path, monkeypatch):
    model, tokenizer, cfg, _, _ = make_inference_case(tmp_path, monkeypatch)
    monkeypatch.setattr('snpo.model.adapter_parameters', lambda model: iter(()))
    with pytest.raises(ValueError, match='injected SimNPO adapter'):
        run_inference(model, tokenizer, cfg, PartialState(cpu=True))


def _distributed_worker(rank, cfg):
    import snpo.model

    snpo.model.adapter_parameters = lambda model: [('adapter_delta', model.adapter_delta)]
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank))
    accelerator = make_accelerator(cpu=True)
    tokenizer = CharacterTokenizer()
    model = RecordingModel(tokenizer)
    try:
        run_inference(model, tokenizer, cfg, accelerator)
        calls = list(model.calls)
        run_inference(model, tokenizer, cfg, accelerator, resume=True)
        assert calls and calls == model.calls
    finally:
        accelerator.end_training()


def test_distributed_ranks_resume_and_merge_in_order(tmp_path, monkeypatch, launch_cpu_ddp):
    _, _, cfg, table, output = make_inference_case(tmp_path, monkeypatch)
    launch_cpu_ddp(_distributed_worker, cfg)
    saved = pq.read_table(output)
    assert saved.select(table.column_names).equals(table, check_metadata=True)
    assert saved['answer_snpo'].to_pylist() == ['adapter-2'] * 3
