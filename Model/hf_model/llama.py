import torch
import torch.nn as nn
from transformers import AutoConfig, LlamaForCausalLM
#from omegaconf import DictConfig
from typing import Optional


class LlamaLanguageModel(nn.Module):
    def __init__(self, config, vocab_size, pad_token_id) -> None:
        super().__init__()

        # Trainer.prediction_step에서 inference ignore key를 참조할 수 있도록 노출
        self.config = config
        if not hasattr(self.config, 'keys_to_ignore_at_inference') or self.config.keys_to_ignore_at_inference is None:
            self.config.keys_to_ignore_at_inference = ["past_key_values"]
        elif "past_key_values" not in self.config.keys_to_ignore_at_inference:
            self.config.keys_to_ignore_at_inference = list(self.config.keys_to_ignore_at_inference) + ["past_key_values"]

        # 학습/평가에서는 cache를 꺼서 DynamicCache가 출력으로 전달되지 않게 함
        self.config.use_cache = False

        if torch.cuda.get_device_capability('cuda')[0] >= 8:
            kwargs = {
                'attn_implementation': 'flash_attention_2',
                'torch_dtype': torch.bfloat16,
            }
        else:
            kwargs = {}


        #for key, val in config.model.config_kwargs.items():
        #    setattr(model_config, key, val)
        self.model = LlamaForCausalLM(config)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )