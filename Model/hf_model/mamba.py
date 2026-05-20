import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel
from typing import Optional
#from omegaconf import DictConfig

class MambaLanguageModel(nn.Module):
    def __init__(self, config, vocab_size: int ):
        super().__init__()

        if torch.cuda.is_available() and torch.cuda.get_device_capability('cuda')[0] >= 8:
            kwargs = {'torch_dtype': torch.float16}
        else:
            kwargs = {}

        

        self.model = AutoModelForCausalLM.from_config(config, **kwargs)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)