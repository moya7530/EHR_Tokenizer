from transformers import AutoConfig, AutoModelForMaskedLM, PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput
import torch
import torch.nn as nn
from transformers.models.bert.modeling_bert import BertSelfAttention

class RoPEBertSelfAttention(BertSelfAttention):
    def __init__(self, config):
        super().__init__(config)
        print("Initialized RoPEBertSelfAttention with RoPE enabled.")

    def apply_rope(self, q, k):
        seq_len = q.shape[2]
        dim = q.shape[-1]
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))

        sinusoid_inp = torch.einsum("i,d->id", torch.arange(seq_len).float(), inv_freq)
        sin = torch.sin(sinusoid_inp)
        cos = torch.cos(sinusoid_inp)
        sin, cos = sin.to(q.device), cos.to(q.device)

        print(f"RoPE is being applied: Sequence Length = {seq_len}, Dim = {dim}")
        q_sin_cos = torch.cat([q[..., ::2] * cos - q[..., 1::2] * sin,
                               q[..., ::2] * sin + q[..., 1::2] * cos], dim=-1)
        k_sin_cos = torch.cat([k[..., ::2] * cos - k[..., 1::2] * sin,
                               k[..., ::2] * sin + k[..., 1::2] * cos], dim=-1)

        print(f"q shape after RoPE: {q_sin_cos.shape}, k shape after RoPE: {k_sin_cos.shape}")
        return q_sin_cos, k_sin_cos

    def forward(self, hidden_states, attention_mask=None, head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, past_key_value=None, output_attentions=False):
        mixed_query_layer = self.query(hidden_states)
        if self.is_decoder:
            mixed_key_layer = self.key(hidden_states) if encoder_hidden_states is None else self.key(encoder_hidden_states)
            mixed_value_layer = self.value(hidden_states) if encoder_hidden_states is None else self.value(encoder_hidden_states)
        else:
            mixed_key_layer = self.key(hidden_states)
            mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        query_layer, key_layer = self.apply_rope(query_layer, key_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / torch.sqrt(torch.tensor(self.attention_head_size, dtype=torch.float32))

        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs
    
class BERTLanguageModelForTrainer(PreTrainedModel):
    def __init__(self, config, is_use_rope=False):
        super().__init__(config)
        self.model = AutoModelForMaskedLM.from_config(config)
        self.is_use_rope = is_use_rope

        if self.is_use_rope:
            self._replace_attention_with_rope()

    def _replace_attention_with_rope(self):
        for layer in self.model.bert.encoder.layer:
            layer.attention.self = RoPEBertSelfAttention(self.config)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )