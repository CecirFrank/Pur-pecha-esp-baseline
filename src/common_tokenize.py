
"""Common tokenization helpers for different models."""
from typing import Dict
def tokenize_for_seq2seq(batch, tokenizer, source_key='pu', target_key='es', max_length=128):
    sources = [item[source_key] if source_key in item else item['translation'].get(source_key) for item in batch['translation']]
    targets = [item[target_key] if target_key in item else item['translation'].get(target_key) for item in batch['translation']]
    model_inputs = tokenizer(sources, truncation=True, padding='max_length', max_length=max_length)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(targets, truncation=True, padding='max_length', max_length=max_length)
    model_inputs['labels'] = labels['input_ids']
    return model_inputs
