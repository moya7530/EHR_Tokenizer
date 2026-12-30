"""GPT-2 and LLaMA3 backbones (next-token prediction, trained from scratch)."""
import json
import os

import torch.nn as nn
from transformers import AutoModelForCausalLM, GPT2Config, LlamaConfig, LlamaForCausalLM

from ..paths import PKG


class GPTLanguageModel(nn.Module):
    """GPT-2 small: 12 layers, hidden size 768, 12 heads."""

    def __init__(self, vocab_size, pad_token_id):
        super().__init__()
        self.config = GPT2Config(vocab_size=vocab_size, n_positions=512, pad_token_id=pad_token_id, use_cache=False)
        self.model = AutoModelForCausalLM.from_config(self.config)

    @property
    def base(self):
        return self.model.transformer

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class LlamaLanguageModel(nn.Module):
    """LLaMA3 architecture, configs/llama3_config.json: 8 layers, hidden size 768, 12 heads, 4 key-value heads."""

    def __init__(self, vocab_size, pad_token_id):
        super().__init__()
        with open(os.path.join(PKG, 'configs', 'llama3_config.json')) as f:
            self.config = LlamaConfig.from_dict(json.load(f))
        self.config.vocab_size, self.config.pad_token_id = vocab_size, pad_token_id
        self.config.use_cache = False
        self.config.keys_to_ignore_at_inference = ['past_key_values']
        self.model = LlamaForCausalLM(self.config)

    @property
    def base(self):
        return self.model.model

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                          use_cache=False, return_dict=True)
