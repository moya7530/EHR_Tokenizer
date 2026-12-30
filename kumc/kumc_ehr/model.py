"""Backbones.

'our' = discrete_BertForMaskedLM of the MIMIC pipeline (mimic/ehrfm/models/bert.py) with the
pytorch_pretrained_bert layers it uses vendored here verbatim (BertEncoder, BertPooler, BertOnlyMLMHead,
TF-style BertLayerNorm, erf-gelu), so the package needs no pytorch_pretrained_bert / boto3 / requests.
State-dict keys are identical to the MIMIC checkpoints. As in the original, no BERT weight init is
applied (PyTorch default init), word/domain embeddings use padding_idx=1 (CLS row stays zero), and the
time embedding is a fixed sinusoidal table over visit_date (base 2000) + fixed sinusoidal positions.
Config: hidden 768, 6 layers, 12 heads, FFN 3072, dropout 0.1, 512 positions, 9 domain slots.

'gpt' = HF GPT-2 small (GPT2Config() defaults = the 'gpt2' config: 12 layers, 768, 12 heads) with
n_positions 512, built locally (the MIMIC code fetched AutoConfig.from_pretrained('gpt2') from the hub).

'cehr' = CEHR-BERT (cehrbert.py; same config as the MIMIC pipeline). Hidden size 128, so embeddings are 128-d.

'llama' = LLaMA3 of the MIMIC pipeline (mimic/configs/llama3_config.json: 8 layers,
768, 12 heads / 4 KV heads, FFN 2688, llama3 RoPE). Same input, loss and pooling as 'gpt'.
"""
import copy
import math

import torch
import torch.nn as nn

BERT_CONFIG = dict(hidden_size=768, num_hidden_layers=6, num_attention_heads=12, intermediate_size=3072,
                   hidden_act='gelu', hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
                   max_position_embeddings=512, initializer_range=0.02, domain_vocab_size=9)


class Cfg:
    def __init__(self, vocab_size, **kw):
        self.vocab_size = vocab_size
        for k, v in dict(BERT_CONFIG, **kw).items():
            setattr(self, k, v)

    def to_dict(self):
        return dict(self.__dict__)

    def to_json_string(self, *a, **k):          # used by the HF Trainer when logging / saving
        import json
        return json.dumps(self.to_dict(), indent=1)


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def sinusoidal_encoding(num_positions, dim, base=10000.0):
    position = torch.arange(num_positions, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(base) / dim))
    pe = torch.zeros(num_positions, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class BertLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class BertSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.num_attention_heads = c.num_attention_heads
        self.attention_head_size = int(c.hidden_size / c.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(c.hidden_size, self.all_head_size)
        self.key = nn.Linear(c.hidden_size, self.all_head_size)
        self.value = nn.Linear(c.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(c.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        x = x.view(*(x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)))
        return x.permute(0, 2, 1, 3)

    def forward(self, h, mask):
        q = self.transpose_for_scores(self.query(h))
        k = self.transpose_for_scores(self.key(h))
        v = self.transpose_for_scores(self.value(h))
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.attention_head_size) + mask
        p = self.dropout(nn.Softmax(dim=-1)(s))
        ctx = torch.matmul(p, v).permute(0, 2, 1, 3).contiguous()
        return ctx.view(*(ctx.size()[:-2] + (self.all_head_size,)))


class BertSelfOutput(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.hidden_size)
        self.LayerNorm = BertLayerNorm(c.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(c.hidden_dropout_prob)

    def forward(self, h, inp):
        return self.LayerNorm(self.dropout(self.dense(h)) + inp)


class BertAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self = BertSelfAttention(c)
        self.output = BertSelfOutput(c)

    def forward(self, x, mask):
        return self.output(self.self(x, mask), x)


class BertIntermediate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.intermediate_size)

    def forward(self, h):
        return gelu(self.dense(h))


class BertOutput(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c.intermediate_size, c.hidden_size)
        self.LayerNorm = BertLayerNorm(c.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(c.hidden_dropout_prob)

    def forward(self, h, inp):
        return self.LayerNorm(self.dropout(self.dense(h)) + inp)


class BertLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = BertAttention(c)
        self.intermediate = BertIntermediate(c)
        self.output = BertOutput(c)

    def forward(self, h, mask):
        a = self.attention(h, mask)
        return self.output(self.intermediate(a), a)


class BertEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        layer = BertLayer(c)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(c.num_hidden_layers)])

    def forward(self, h, mask, output_all_encoded_layers=True):
        out = []
        for m in self.layer:
            h = m(h, mask)
            if output_all_encoded_layers:
                out.append(h)
        if not output_all_encoded_layers:
            out.append(h)
        return out


class BertPooler(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, h):
        return self.activation(self.dense(h[:, 0]))


class BertPredictionHeadTransform(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.hidden_size)
        self.LayerNorm = BertLayerNorm(c.hidden_size, eps=1e-12)

    def forward(self, h):
        return self.LayerNorm(gelu(self.dense(h)))


class BertLMPredictionHead(nn.Module):
    def __init__(self, c, emb_weight):
        super().__init__()
        self.transform = BertPredictionHeadTransform(c)
        self.decoder = nn.Linear(emb_weight.size(1), emb_weight.size(0), bias=False)
        self.decoder.weight = emb_weight
        self.bias = nn.Parameter(torch.zeros(emb_weight.size(0)))

    def forward(self, h):
        return self.decoder(self.transform(h)) + self.bias


class BertOnlyMLMHead(nn.Module):
    def __init__(self, c, emb_weight):
        super().__init__()
        self.predictions = BertLMPredictionHead(c, emb_weight)

    def forward(self, h):
        return self.predictions(h)


class BertEmbeddings(nn.Module):
    """word + fixed sinusoidal visit-time (base 2000) + domain + fixed sinusoidal position."""

    def __init__(self, c):
        super().__init__()
        self.word_embeddings = nn.Embedding(c.vocab_size, c.hidden_size, padding_idx=1)
        self.domain_embeddings = nn.Embedding(c.domain_vocab_size, c.hidden_size, padding_idx=1)
        self.LayerNorm = BertLayerNorm(c.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(c.hidden_dropout_prob)
        self.register_buffer('visit_embed_lookup', sinusoidal_encoding(43800, c.hidden_size, base=2000))
        self.register_buffer('pos_embeddings', sinusoidal_encoding(c.max_position_embeddings, c.hidden_size))

    def forward(self, word, visit, domain):
        e = (self.word_embeddings(word) + self.visit_embed_lookup[visit] + self.domain_embeddings(domain)
             + self.pos_embeddings[torch.arange(word.size(1), device=word.device)])
        return self.dropout(self.LayerNorm(e))


class BertModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embeddings = BertEmbeddings(c)
        self.encoder = BertEncoder(c)
        self.pooler = BertPooler(c)

    def forward(self, word, visit=None, domain=None, attention_mask=None, output_all_encoded_layers=True):
        if attention_mask is None:
            attention_mask = torch.ones_like(word)
        ext = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=torch.float32)) * -10000.0
        layers = self.encoder(self.embeddings(word, visit, domain), ext, output_all_encoded_layers)
        pooled = self.pooler(layers[-1])
        if not output_all_encoded_layers:
            layers = layers[-1]
        return layers, pooled


class OurBertForMaskedLM(nn.Module):
    """= discrete_BertForMaskedLM (MIMIC pipeline 'our_discrete')."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.bert = BertModel(c)
        self.cls = BertOnlyMLMHead(c, self.bert.embeddings.word_embeddings.weight)

    def forward(self, input_ids, attention_mask=None, visit_date=None, domain=None, labels=None, **kw):
        seq, _ = self.bert(input_ids, visit_date, domain, attention_mask, output_all_encoded_layers=False)
        scores = self.cls(seq)
        if labels is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-1)(scores.view(-1, self.config.vocab_size), labels.view(-1))
            return {'loss': loss, 'logits': scores}
        return {'logits': scores}

    def encode(self, input_ids, attention_mask, visit_date, domain):
        seq, _ = self.bert(input_ids, visit_date, domain, attention_mask, output_all_encoded_layers=False)
        return seq


class GPT2ForEHR(nn.Module):
    """GPT-2 small, next-token loss (labels: PAD positions = -100)."""

    def __init__(self, vocab_size, n_positions=512, pad_id=0, eos_id=3):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel
        cfg = GPT2Config(vocab_size=vocab_size, n_positions=n_positions, pad_token_id=pad_id,
                         eos_token_id=eos_id, bos_token_id=eos_id, use_cache=False)
        self.model = GPT2LMHeadModel(cfg)

    def forward(self, input_ids, attention_mask=None, labels=None, **kw):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return {'loss': out.loss, 'logits': out.logits} if labels is not None else {'logits': out.logits}

    def encode(self, input_ids, attention_mask, **kw):
        return self.model.transformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


# = mimic/configs/llama3_config.json (vocab_size / pad / positions are set below; bos/eos ids are only
# used by generation). The original KUMC config (hf_model/configs/model/llama-base.yaml) has the same sizes.
LLAMA3_CONFIG = dict(attention_bias=False, attention_dropout=0.0, bos_token_id=0, eos_token_id=1, hidden_act='silu',
                     hidden_size=768, initializer_range=0.02, intermediate_size=2688, mlp_bias=False,
                     num_attention_heads=12, num_hidden_layers=8, num_key_value_heads=4, pretraining_tp=1,
                     rms_norm_eps=1e-05, rope_theta=500000.0, tie_word_embeddings=False,
                     rope_scaling=dict(factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                       original_max_position_embeddings=512, rope_type='llama3'))


class LlamaForEHR(nn.Module):
    """LLaMA3, next-token loss (labels: PAD positions = -100)."""

    def __init__(self, vocab_size, n_positions=512, pad_id=0):
        super().__init__()
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=vocab_size, max_position_embeddings=n_positions, pad_token_id=pad_id,
                          use_cache=False, **copy.deepcopy(LLAMA3_CONFIG))
        self.model = LlamaForCausalLM(cfg)

    def forward(self, input_ids, attention_mask=None, labels=None, **kw):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        return {'loss': out.loss, 'logits': out.logits} if labels is not None else {'logits': out.logits}

    def encode(self, input_ids, attention_mask, **kw):
        return self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state


def hidden_size(backbone):
    return 128 if backbone == 'cehr' else 768


def build(backbone, vocab_size, max_len=512):
    if backbone == 'our':
        return OurBertForMaskedLM(Cfg(vocab_size, max_position_embeddings=max_len))
    if backbone == 'gpt':
        return GPT2ForEHR(vocab_size, n_positions=max_len)
    if backbone == 'cehr':
        from .cehrbert import CehrBertForEHR
        return CehrBertForEHR(vocab_size, max_len)
    if backbone == 'llama':
        return LlamaForEHR(vocab_size, n_positions=max_len)
    raise ValueError(backbone)
