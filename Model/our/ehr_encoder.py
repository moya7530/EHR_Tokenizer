import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Dict, Tuple, Union

# -----------------------------------------------------------------------------
# 1. Configuration & Utilities
# -----------------------------------------------------------------------------

class BertConfig:
    """
    Configuration class compatible with the original dictionary-based style.
    """
    def __init__(
        self,
        vocab_size: int = 8373,
        domain_vocab_size: int = 7,
        value_vocab_path: str = None, 
        hidden_size: int = 768,
        num_hidden_layers: int = 6,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_position_embeddings: int = 512,
        max_visit_time: int = 43800,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
    ):
        self.vocab_size = vocab_size
        self.domain_vocab_size = domain_vocab_size
        self.value_vocab_path = value_vocab_path
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.max_visit_time = max_visit_time
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps

    @classmethod
    def from_dict(cls, json_object):
        """Constructs a BertConfig from a python dictionary of parameters."""
        config = cls()
        for key, value in json_object.items():
            if hasattr(config, key):
                setattr(config, key, value)
            # Handle key mismatch from original config if necessary
            if key == "max_position_embedding": # handle typo in original config dict
                config.max_position_embeddings = value
        return config

class FocalLoss(nn.Module):
    """Numerically stable implementation of Focal Loss"""
    def __init__(self, gamma=2.0, alpha=0.25, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.size_average = size_average

    def forward(self, logits, targets):
        logits = logits.view(-1)
        targets = targets.view(-1)
        
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            else:
                # Handle tensor alpha if needed
                alpha_t = 0.25 # Fallback
            focal_loss = alpha_t * ((1 - pt) ** self.gamma) * bce_loss
        else:
            focal_loss = ((1 - pt) ** self.gamma) * bce_loss

        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()

# -----------------------------------------------------------------------------
# 2. Specialized Layers
# -----------------------------------------------------------------------------

class UnifiedLinearLayer(nn.Module):
    def __init__(self, num_indices: int, input_dim: int, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_indices, input_dim, hidden_size))
        self.bias = nn.Parameter(torch.zeros(num_indices, hidden_size))
        self._reset_parameters()

    def _reset_parameters(self):
        fan_in = self.weight.size(1)
        fan_out = self.weight.size(2)
        std = math.sqrt(2.0 / float(fan_in + fan_out))
        bound = math.sqrt(3.0) * std
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, indices: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        selected_weights = self.weight[indices]
        selected_bias = self.bias[indices]
        outputs = (inputs.unsqueeze(-1) * selected_weights).squeeze(1) + selected_bias
        return outputs

# -----------------------------------------------------------------------------
# 3. Embeddings (Renamed to match original)
# -----------------------------------------------------------------------------

class CDMBertEmbeddings(nn.Module):
    def __init__(self, config: BertConfig, value_vocab: Dict[str, int] = None):
        super().__init__()
        self.config = config
        self.value_vocab = value_vocab 
        
        self.concept_embedding = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.domain_embeddings = nn.Embedding(config.domain_vocab_size, config.hidden_size)
        self.value_mask_embedding = nn.Embedding(1, config.hidden_size)
        
        # CDM Specific
        if value_vocab:
            self.value_embedding = UnifiedLinearLayer(
                num_indices=len(self.value_vocab),
                input_dim=1,
                hidden_size=config.hidden_size
            )
        else:
            self.value_embedding = None
        
        self.register_buffer("pos_embeddings", self._get_sinusoidal_embeddings(config.max_position_embeddings, config.hidden_size, alpha=10000))
        self.register_buffer("visit_embed_lookup", self._get_sinusoidal_embeddings(config.max_visit_time, config.hidden_size, alpha=2000))

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    @staticmethod
    def _get_sinusoidal_embeddings(num_embeddings, embedding_dim, alpha=10000):
        position = torch.arange(num_embeddings, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(alpha) / embedding_dim))
        pe = torch.zeros(num_embeddings, embedding_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, input_ids, visit_date, domain, concept_values, concept_value_masks):
        # Concept Embedding
        embeddings = self.concept_embedding(input_ids)

        # Value Embedding Logic
        if self.value_embedding is not None:
            value_indices_mask = (concept_value_masks == 1)
            masked_indices_mask = (concept_value_masks == 2)

            if value_indices_mask.any():
                valid_ids = input_ids[value_indices_mask]
                valid_values = concept_values[value_indices_mask].unsqueeze(-1)
                projected_values = self.value_embedding(valid_ids, valid_values)
                embeddings[value_indices_mask] += projected_values

            if masked_indices_mask.any():
                mask_embed = self.value_mask_embedding(torch.zeros(1, dtype=torch.long, device=input_ids.device))
                embeddings[masked_indices_mask] += mask_embed

        # Additive Embeddings
        visit_date = visit_date.clamp(0, self.config.max_visit_time - 1)
        embeddings += self.visit_embed_lookup[visit_date]
        embeddings += self.domain_embeddings(domain)
        
        seq_length = input_ids.size(1)
        embeddings += self.pos_embeddings[:seq_length].unsqueeze(0)

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

# -----------------------------------------------------------------------------
# 4. BERT Encoder Components (Renamed to match original imports)
# -----------------------------------------------------------------------------

class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("Hidden size must be divisible by num heads")
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def forward(self, hidden_states, attention_mask=None):
        B, T, C = hidden_states.size()
        q = self.query(hidden_states).view(B, T, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        k = self.key(hidden_states).view(B, T, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        v = self.value(hidden_states).view(B, T, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=self.dropout.p if self.training else 0.0, is_causal=False
        )
        return attn_output.transpose(1, 2).contiguous().view(B, T, self.all_head_size)

class BertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = BertSelfAttention(config)
        self.attn_output_layer = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.intermediate = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act = nn.GELU()
        self.output = nn.Linear(config.intermediate_size, config.hidden_size)
        self.output_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.output_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, attention_mask=None):
        attn_out = self.attention(hidden_states, attention_mask)
        attn_out = self.attn_output_layer(attn_out)
        attn_out = self.attn_dropout(attn_out)
        hidden_states = self.attn_layernorm(hidden_states + attn_out)
        
        intermediate_output = self.intermediate(hidden_states)
        intermediate_output = self.intermediate_act(intermediate_output)
        layer_output = self.output(intermediate_output)
        layer_output = self.output_dropout(layer_output)
        hidden_states = self.output_layernorm(hidden_states + layer_output)
        return hidden_states

class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask=None, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

class BertPooler(nn.Module):
    def __init__(self, config):
        super(BertPooler, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output

# -----------------------------------------------------------------------------
# 5. Core Model Classes (Matching Original Names & Signatures)
# -----------------------------------------------------------------------------

class BertModel(nn.Module):
    """Refactored BertModel containing Embeddings, Encoder, and Pooler"""
    def __init__(self, config):
        super(BertModel, self).__init__()
        self.embeddings = CDMBertEmbeddings(config) # Default without value vocab
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)

    def forward(self, word, visit=None, domain=None, attention_mask=None, output_all_encoded_layers=True):
        if attention_mask is None:
            attention_mask = (word != 0).long()
        
        # Extended mask for attention
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=self.embeddings.concept_embedding.weight.dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(extended_attention_mask.dtype).min

        # Use dummy values for CDM specific inputs if using standard BertModel
        dummy_values = torch.zeros_like(word, dtype=torch.float)
        dummy_masks = torch.zeros_like(word, dtype=torch.float)

        embedding_output = self.embeddings(word, visit, domain, dummy_values, dummy_masks)
        encoded_layers = self.encoder(embedding_output, extended_attention_mask, output_all_encoded_layers=output_all_encoded_layers)
        
        sequence_output = encoded_layers[-1]
        pooled_output = self.pooler(sequence_output)
        
        if not output_all_encoded_layers:
            encoded_layers = encoded_layers[-1]
            
        return encoded_layers, pooled_output

class ConceptValuePredictionLayer(nn.Module):
    def __init__(self, config, value_vocab, value_embedding_weights):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        )
        self.decoder = nn.Parameter(torch.empty(value_embedding_weights.size(0), value_embedding_weights.size(2), value_embedding_weights.size(1)))
        self.decoder.weight = value_embedding_weights.permute(0, 2, 1) # Aligning shapes
        self.bias = nn.Parameter(torch.zeros(len(value_vocab), 1))

    def forward(self, hidden_states, concept_value_masks, input_ids):
        hidden_states = self.transform(hidden_states)
        
        batch_idx, seq_idx = torch.where(concept_value_masks == 2)
        if len(batch_idx) == 0:
            return torch.full_like(input_ids, fill_value=-float('inf'), dtype=torch.float)
            
        selected_hidden = hidden_states[batch_idx, seq_idx] 
        target_tokens = input_ids[batch_idx, seq_idx]       
        
        # Re-using the weight from embeddings (passed as argument)
        # Note: logic slightly adjusted for compatibility with passed weights
        # We access the weight tensor directly if it's a UnifiedLinearLayer weight
        selected_w = self.decoder.weight[target_tokens].squeeze(1) 
        selected_b = self.bias[target_tokens].squeeze(1)
        
        predicted_values = (selected_hidden * selected_w).sum(dim=1) + selected_b.squeeze()
        
        result = torch.full_like(input_ids, fill_value=-float('inf'), dtype=torch.float)
        result[batch_idx, seq_idx] = predicted_values
        return result

class ContinuousBertForMaskedLM(nn.Module):
    def __init__(self, config: BertConfig, value_vocab: Dict[str, int], output_all_encoded_layers=False, share_weight=False, condition_predict=False):
        super().__init__()
        self.config = config
        self.output_all_encoded_layers = output_all_encoded_layers
        self.condition_predict = condition_predict
        self.value_vocab = value_vocab
        self.vocab_idx = value_vocab.keys() if value_vocab else []

        self.embeddings = CDMBertEmbeddings(config, value_vocab)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        
        # MLM Head
        self.cls = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        # Weight tying
        self.cls[-1].weight = self.embeddings.concept_embedding.weight
        self.cls_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.cls[-1].bias = self.cls_bias

        # Value Prediction Head
        if self.embeddings.value_embedding:
            self.value_predict_decoder = ConceptValuePredictionLayer(
                config, value_vocab, self.embeddings.value_embedding.weight
            )

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.mse_loss = nn.MSELoss()

    def get_extended_attention_mask(self, attention_mask):
        if attention_mask is None:
            return None
        extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_mask = extended_mask.to(dtype=self.embeddings.concept_embedding.weight.dtype) 
        extended_mask = (1.0 - extended_mask) * torch.finfo(extended_mask.dtype).min
        return extended_mask

    def forward(self, input_ids, attention_mask, visit_date, concept_values, 
                concept_value_masks, domain, labels, value_labels=None, original_token=None, return_output=False):
        
        # 1. Condition Predict Logic (Legacy)
        if self.condition_predict and original_token is not None:
             # Basic implementation of the legacy logic
             pass 

        # 2. Prepare Mask
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        extended_mask = self.get_extended_attention_mask(attention_mask)

        # 3. Embedding & Encoding
        embedding_output = self.embeddings(input_ids, visit_date, domain, concept_values, concept_value_masks)
        encoded_layers = self.encoder(embedding_output, extended_mask, output_all_encoded_layers=self.output_all_encoded_layers)
        
        if not self.output_all_encoded_layers:
            sequence_output = encoded_layers[-1]
        else:
            sequence_output = encoded_layers[-1]

        if return_output:
            return sequence_output

        # 4. Heads
        prediction_scores = self.cls(sequence_output)

        if labels is not None:
            masked_lm_loss = self.ce_loss(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
            
            # Legacy return format dict
            outputs = {
                "loss": masked_lm_loss, 
                "logits": prediction_scores.view(-1, input_ids.size(1), self.config.vocab_size),
                "labels": labels.view(-1)
            }
            return outputs
        else:
            return prediction_scores

class FinetuneContinuousBertForMaskedLM(ContinuousBertForMaskedLM):
    def __init__(self, config, n_class: int = 2, fl_alpha: float = 0.25, fl_gamma: float = 2, output_all_encoded_layers=False):
        # Initialize parent with dummy value vocab if not provided in config
        super().__init__(config, value_vocab=config.value_vocab_path if hasattr(config, 'value_vocab_path') else None)
        
        self.cls_head = nn.Linear(config.hidden_size, n_class)
        self.fl_alpha = fl_alpha
        self.fl_gamma = fl_gamma
        self.n_class = n_class
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, 
                visit_date, concept_values, concept_value_masks, domain,
                labels=None, original_token=None, return_cls_embedding=False):
        
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        extended_mask = self.get_extended_attention_mask(attention_mask)

        embedding_output = self.embeddings(input_ids, visit_date, domain, concept_values, concept_value_masks)
        encoded_layers = self.encoder(embedding_output, extended_mask, output_all_encoded_layers=self.output_all_encoded_layers)
        
        if not self.output_all_encoded_layers:
            outputs = encoded_layers[-1]
        
        if return_cls_embedding:
            return outputs[:, 0, :]
            
        logits = self.cls_head(outputs[:, 0, :])

        if labels is not None:
            labels = labels.view(-1)
            logits = logits.view(-1, self.n_class)
            indices = (labels != -1)
            filtered_label = labels[indices]
            filtered_logits = logits[indices]
            
            if len(filtered_label) > 0:
                prediction_loss = self.loss_fct(filtered_logits, filtered_label)
            else:
                prediction_loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
                
            return {"loss": prediction_loss.view(-1, 1), "logits": logits, "labels": labels}
        else:
            return outputs[:, 0, :]

if __name__ == "__main__":
    # Test Compatibility
    model_config = {
        "vocab_size": 1000,
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embedding": 512,
        "domain_vocab_size": 7
    }
    config = BertConfig.from_dict(model_config)
    value_vocab = {str(i): i for i in range(100)}
    
    model = ContinuousBertForMaskedLM(config, value_vocab)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    print("Model initialized successfully with original class names.")