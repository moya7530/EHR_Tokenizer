from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
import torch
import torch.nn as nn
from typing import Optional, Tuple, Union

class HyenaForCausalLM(PreTrainedModel):
    def __init__(self, config,vocab_size ,pad_token_id: Optional[int] = None):
        super().__init__(config)
        self.hf_name =  'LongSafari/hyenadna-large-1m-seqlen-hf'
        model_config = AutoConfig.from_pretrained(self.hf_name, trust_remote_code=True)
        model_config.vocab_size = vocab_size
        model_config.n_positions = 512#config.data.dataloader.max_length
        self.model = AutoModelForCausalLM.from_config(model_config, trust_remote_code=True)
        self.pad_token_id = pad_token_id
        self.vocab_size = config.vocab_size

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutput]:
        
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model.hyena(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.model.lm_head(hidden_states).float()
        labels = input_ids
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss(ignore_index=pad_token_id)
            shift_logits = shift_logits.view(-1, self.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
        )