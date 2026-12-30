"""CEHR-BERT (same model as mimic/ehrfm/models/cehrbert): 12 layers,
hidden 128, 8 heads, FFN 2048, 16-dim time / age / visit-order embeddings (~9M parameters). Left out: the
fine-tuning classifier; the output dataclass is the HF one.

CehrBertForEHR feeds it exactly as the MIMIC pipeline did (the
same tokens / MLM masks as `our`, dates = visit_date, ages = 0, visit order = 0, segment = 2 for real tokens and
0 for CLS / PAD, no VS/VE/ATT tokens, no concept values (the value-prediction loss term is then exactly 0).
State-dict keys = MIMIC keys with a 'model.' prefix.
"""
import math

import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.activations import gelu_new
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.bert.modeling_bert import BertEncoder, BertOnlyMLMHead, BertPooler


class CehrBertConfig(PretrainedConfig):
    model_type = "cehrbert"

    def __init__(
        self,
        vocab_size=20000,
        n_visit_segments=3,
        hidden_size=128,
        n_time_embd=16,
        num_hidden_layers=12,
        num_attention_heads=8,
        intermediate_size=2048,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        lab_token_ids=None,
        tie_word_embeddings=True,
        num_labels=2,
        classifier_dropout=0.1,
        bidirectional=True,
        include_value_prediction=True,
        mlm_probability=0.15,
        is_decoder=False,
        add_cross_attention=False,
        use_cache=False,
        position_embedding_type="absolute",
        chunk_size_feed_forward=0,
        time_embedding_scaling_factor: float = 1000,
        age_embedding_scaling_factor: float = 100,
        **kwargs,
    ):
        id2label = kwargs.pop("id2label", None)
        label2id = kwargs.pop("label2id", None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.n_time_embd = n_time_embd
        self.n_visit_segments = n_visit_segments
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.tie_word_embeddings = tie_word_embeddings
        self.classifier_dropout = classifier_dropout
        self.bidirectional = bidirectional
        self.include_value_prediction = include_value_prediction
        self.mlm_probability = mlm_probability
        self.is_decoder = is_decoder
        self.add_cross_attention = add_cross_attention
        self.use_cache = use_cache
        self.position_embedding_type = position_embedding_type
        self.chunk_size_feed_forward = chunk_size_feed_forward
        self.time_embedding_scaling_factor = time_embedding_scaling_factor
        self.age_embedding_scaling_factor = age_embedding_scaling_factor
        self.lab_token_ids = lab_token_ids

        super().__init__(
            pad_token_id=pad_token_id, num_labels=num_labels,
            id2label=id2label, label2id=label2id, **kwargs,
        )


LARGE_POSITION_VALUE = 1000000


class PositionalEncodingLayer(nn.Module):
    def __init__(self, embedding_size: int, max_sequence_length: int):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        position = torch.arange(max_sequence_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_size, 2) * (-math.log(10000.0) / embedding_size))
        pe = torch.zeros(max_sequence_length, embedding_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, visit_concept_orders):
        masked = torch.where(visit_concept_orders > 0, visit_concept_orders, torch.tensor(LARGE_POSITION_VALUE))
        first_vals = torch.min(masked, dim=1).values.unsqueeze(-1)
        orders = torch.clamp(visit_concept_orders - first_vals, 0, self.max_sequence_length - 1)
        return self.pe[orders]


class TimeEmbeddingLayer(nn.Module):
    def __init__(self, embedding_size: int, is_time_delta: bool = False, scaling_factor: float = 1.0):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.is_time_delta = is_time_delta
        self.w = nn.Parameter(torch.randn(1, embedding_size))
        self.phi = nn.Parameter(torch.randn(1, embedding_size))

    def forward(self, dates):
        dates = dates.to(torch.float) / self.scaling_factor
        if self.is_time_delta:
            dates = torch.cat([torch.zeros(dates[..., 0:1].shape, device=dates.device), dates[..., 1:] - dates[..., :-1]], dim=-1)
        return torch.sin(dates.unsqueeze(-1) * self.w + self.phi)


class ConceptValueTransformationLayer(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.merge = nn.Linear(embedding_size + 1, embedding_size)

    def forward(self, concept_embeddings, concept_values=None, concept_value_masks=None):
        if concept_values is None or concept_value_masks is None:
            return concept_embeddings
        vals = concept_values.unsqueeze(-1)
        masks = concept_value_masks.unsqueeze(-1)
        merged = self.merge(torch.cat([concept_embeddings, vals], dim=-1))
        return torch.where(masks.to(torch.bool), gelu_new(merged), concept_embeddings)


class ConceptValuePredictionLayer(nn.Module):
    def __init__(self, embedding_size, layer_norm_eps):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, embedding_size // 2), gelu_new,
            nn.LayerNorm(embedding_size // 2, eps=layer_norm_eps),
            nn.Linear(embedding_size // 2, 1), gelu_new,
        )

    def forward(self, hidden_states):
        return self.decoder(hidden_states)


class CehrBertEmbeddings(nn.Module):
    def __init__(self, config: CehrBertConfig):
        super().__init__()
        self.concept_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.visit_segment_embeddings = nn.Embedding(config.n_visit_segments, config.hidden_size)
        self.time_embedding_layer = TimeEmbeddingLayer(config.n_time_embd, scaling_factor=config.time_embedding_scaling_factor)
        self.age_embedding_layer = TimeEmbeddingLayer(config.n_time_embd, scaling_factor=config.age_embedding_scaling_factor)
        self.positional_embedding_layer = PositionalEncodingLayer(config.n_time_embd, config.max_position_embeddings)
        self.concept_value_transformation_layer = ConceptValueTransformationLayer(config.hidden_size)
        self.linear_proj = nn.Linear(config.hidden_size + 3 * config.n_time_embd, config.hidden_size)

    def forward(self, input_ids, ages=None, dates=None, visit_concept_orders=None,
                concept_values=None, concept_value_masks=None, visit_segments=None):
        x = self.concept_embeddings(input_ids)
        x = self.concept_value_transformation_layer(x, concept_values, concept_value_masks)
        x = self.linear_proj(torch.cat([
            x, self.time_embedding_layer(dates),
            self.age_embedding_layer(ages),
            self.positional_embedding_layer(visit_concept_orders),
        ], dim=-1))
        x = gelu_new(x) + self.visit_segment_embeddings(visit_segments)
        return x


class CehrBertPreTrainedModel(PreTrainedModel):
    config_class = CehrBertConfig
    base_model_prefix = "cehrbert"
    supports_gradient_checkpointing = True
    _no_split_modules = ["BertLayer"]

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


class CehrBert(CehrBertPreTrainedModel):
    def __init__(self, config: CehrBertConfig):
        super().__init__(config)
        self.cehr_bert_embeddings = CehrBertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.post_init()

    def forward(self, input_ids, attention_mask, ages=None, dates=None,
                visit_concept_orders=None, concept_values=None, concept_value_masks=None,
                visit_segments=None, output_attentions=None, output_hidden_states=None):
        ext_mask = self.get_extended_attention_mask(attention_mask, input_ids.size())
        emb = self.cehr_bert_embeddings(input_ids, ages, dates, visit_concept_orders,
                                         concept_values, concept_value_masks, visit_segments)
        enc = self.encoder(emb, attention_mask=ext_mask, output_attentions=output_attentions,
                           output_hidden_states=output_hidden_states, return_dict=True)
        return BaseModelOutputWithPooling(
            last_hidden_state=enc.last_hidden_state, attentions=enc.attentions,
            pooler_output=self.pooler(enc[0]),
        )


class CehrBertForPreTraining(CehrBertPreTrainedModel):
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.cehr_bert_embeddings.concept_embeddings.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config: CehrBertConfig):
        super().__init__(config)
        self.bert = CehrBert(config)
        if config.include_value_prediction:
            self.concept_value_decoder_layer = ConceptValuePredictionLayer(config.hidden_size, config.layer_norm_eps)
        self.cls = BertOnlyMLMHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.bert.cehr_bert_embeddings.concept_embeddings

    def set_input_embeddings(self, value):
        self.bert.cehr_bert_embeddings.concept_embeddings = value

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings

    def forward(self, input_ids, attention_mask, ages=None, dates=None,
                visit_concept_orders=None, concept_values=None, concept_value_masks=None,
                visit_segments=None, mlm_skip_values=None, output_attentions=None,
                output_hidden_states=None, labels=None, age_at_index=None):
        out = self.bert(input_ids, attention_mask, ages, dates, visit_concept_orders,
                        concept_values, concept_value_masks, visit_segments,
                        output_attentions, output_hidden_states)
        scores = self.cls(out.last_hidden_state)

        total_loss = None
        if labels is not None:
            labels = labels.to(torch.long)
            if not self.config.include_value_prediction and mlm_skip_values is not None:
                labels = torch.where(mlm_skip_values, -100, labels)
            total_loss = nn.CrossEntropyLoss(ignore_index=-1)(scores.view(-1, self.config.vocab_size), labels.view(-1))
            if self.config.include_value_prediction:
                mlm_masks = labels != -100
                predicted = self.concept_value_decoder_layer(out.last_hidden_state)
                total_loss += torch.mean((predicted.squeeze(-1) - concept_values) ** 2 * concept_value_masks * mlm_masks)

        return {"loss": total_loss, "logits": scores.view(-1, input_ids.size(1), self.config.vocab_size), "labels": labels.view(-1) if labels is not None else None}


class CehrBertForEHR(nn.Module):
    """Same call signature as OurBertForMaskedLM (input_ids, attention_mask, visit_date, labels); domain is unused."""

    def __init__(self, vocab_size, max_len=512):
        super().__init__()
        self.model = CehrBertForPreTraining(CehrBertConfig(vocab_size=vocab_size, max_position_embeddings=max_len))

    @staticmethod
    def inputs(input_ids, attention_mask, visit_date):
        am = attention_mask.long()
        seg = am * 2
        seg[:, 0] = 0                                            # CLS
        z = torch.zeros_like(input_ids)
        zf = torch.zeros(input_ids.shape, dtype=torch.float, device=input_ids.device)
        return dict(input_ids=input_ids, attention_mask=am, ages=z, dates=visit_date, visit_concept_orders=z,
                    concept_values=zf, concept_value_masks=zf, visit_segments=seg)

    def forward(self, input_ids, attention_mask=None, visit_date=None, labels=None, **kw):
        out = self.model(**self.inputs(input_ids, attention_mask, visit_date), labels=labels)
        return {'loss': out['loss'], 'logits': out['logits']} if labels is not None else {'logits': out['logits']}

    def encode(self, input_ids, attention_mask, visit_date, domain=None):
        return self.model.bert(**self.inputs(input_ids, attention_mask, visit_date)).last_hidden_state
