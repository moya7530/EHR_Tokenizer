import torch
from torch import nn, optim
from typing import Any, Dict
from omegaconf import DictConfig

class BaseModel(nn.Module):
    def __init__(self, config: DictConfig, vocab_size: int, pad_token_id: int) -> None:
        super().__init__()
        self.model_name = config.model.name
        self.config = config
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id

        from transformers import AutoModelForCausalLM
        self.model = AutoModelForCausalLM.from_pretrained(config.model.name)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        return self.model(input_ids=input_ids,
                          attention_mask=attention_mask,
                          labels=labels,
                          **kwargs)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.forward(**batch)
        return outputs.loss