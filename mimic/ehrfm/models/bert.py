"""The paper's encoder ("our"): a BERT encoder over token, domain, position and visit-date embeddings, trained with
masked language modelling. Tokens carry no numeric values."""
import math

import pytorch_pretrained_bert as Bert
import torch
import torch.nn as nn


def sinusoidal_encoding(num_positions: int, dim: int, base: float = 10000.0) -> torch.Tensor:
    """
    Vectorized sinusoidal positional encoding.
    Returns: [num_positions, dim] float tensor.
    """
    position = torch.arange(num_positions, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(base) / dim))
    pe = torch.zeros(num_positions, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class CDMBertConfig(Bert.modeling.BertConfig):
    def __init__(self, config: dict):
        super().__init__(
            vocab_size_or_config_json_file=config.get("vocab_size"),
            hidden_size=config["hidden_size"],
            num_hidden_layers=config.get("num_hidden_layers"),
            num_attention_heads=config.get("num_attention_heads"),
            intermediate_size=config.get("intermediate_size"),
            hidden_act=config.get("hidden_act"),
            hidden_dropout_prob=config.get("hidden_dropout_prob"),
            attention_probs_dropout_prob=config.get("attention_probs_dropout_prob"),
            max_position_embeddings=config.get("max_position_embedding"),
            initializer_range=config.get("initializer_range"),
        )
        self.domain_vocab_size = config.get("domain_vocab_size", 9)


def our_config(vocab_size):
    return CDMBertConfig({
        "vocab_size": vocab_size, "hidden_size": 768, "num_hidden_layers": 6, "num_attention_heads": 12,
        "intermediate_size": 3072, "hidden_act": "gelu", "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1, "max_position_embedding": 512, "initializer_range": 0.02,
        "domain_vocab_size": 9})


class BertEmbeddings(nn.Module):
    """Standard embeddings: word + domain + position + visit_time."""

    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=1)
        self.domain_embeddings = nn.Embedding(config.domain_vocab_size, config.hidden_size, padding_idx=1)
        self.LayerNorm = Bert.modeling.BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.register_buffer("visit_embed_lookup", sinusoidal_encoding(43800, config.hidden_size, base=2000))
        self.register_buffer("pos_embeddings", sinusoidal_encoding(config.max_position_embeddings, config.hidden_size))

    def forward(self, word, visit, domain):
        embeddings = (
            self.word_embeddings(word)
            + self.visit_embed_lookup[visit]
            + self.domain_embeddings(domain)
            + self.pos_embeddings[torch.arange(word.size(1))]
        )
        return self.dropout(self.LayerNorm(embeddings))


class BertModel(Bert.modeling.BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BertEmbeddings(config)
        self.encoder = Bert.modeling.BertEncoder(config)
        self.pooler = Bert.modeling.BertPooler(config)

    def forward(self, word, visit=None, domain=None, attention_mask=None, output_all_encoded_layers=True):
        if attention_mask is None:
            attention_mask = torch.ones_like(word)
        ext_mask = attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=torch.float32)
        ext_mask = (1.0 - ext_mask) * -10000.0

        emb = self.embeddings(word, visit, domain)
        layers = self.encoder(emb, ext_mask, output_all_encoded_layers=output_all_encoded_layers)
        pooled = self.pooler(layers[-1])
        if not output_all_encoded_layers:
            layers = layers[-1]
        return layers, pooled


class BertForMaskedLM(Bert.modeling.BertPreTrainedModel):
    """Masked language model on top of BertModel."""

    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        self.cls = Bert.modeling.BertOnlyMLMHead(config, self.bert.embeddings.word_embeddings.weight)

    def forward(self, input_ids, attention_mask=None, visit_date=None, domain=None,
                labels=None, return_cls_embedding=False, **kwargs):
        seq_out, _ = self.bert(input_ids, visit_date, domain, attention_mask,
                               output_all_encoded_layers=False)
        if return_cls_embedding:
            return seq_out[:, 0, :]
        scores = self.cls(seq_out)
        if labels is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-1)(
                scores.view(-1, self.config.vocab_size), labels.view(-1))
            return {
                "loss": loss,
                "logits": scores.view(-1, input_ids.size(1), self.config.vocab_size),
                "labels": labels.view(-1),
            }
        return scores
