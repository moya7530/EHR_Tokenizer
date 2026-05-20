import pytorch_pretrained_bert as Bert
import os
import pickle

class BertConfig(Bert.modeling.BertConfig):
    def __init__(self, config):
        super(BertConfig, self).__init__(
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
        self.domain_vocab_size = config.get("domain_vocab_size")

cdm_bert_config = BertConfig({
        "vocab_size": 8677,  # number of disease + symbols for word embedding
        "hidden_size": 768,  # word embedding and seg embedding hidden size
        "domain_vocab_size": 9,  # number of vocab for age embedding
        "max_position_embedding": 512,  # 1119,  # maximum number of tokens
        "hidden_dropout_prob": 0.1,  # dropout rate
        "num_hidden_layers": 6,  # number of multi-head attention layers required
        "num_attention_heads": 12,  # number of attention heads
        "attention_probs_dropout_prob": 0.1,  # multi-head attention dropout rate
        "intermediate_size": 3072,  # the size of the "intermediate" layer in the transformer encoder
        "hidden_act": "gelu",
        # The non-linear activation function in the encoder and the pooler "gelu", 'relu', 'swish' are supported
        "initializer_range": 0.02,  # parameter weight initializer range
    })

cdm_bert_config_contituous = BertConfig({
        "vocab_size": 8677,  # number of disease + symbols for word embedding
        "hidden_size": 768,  # word embedding and seg embedding hidden size
        "domain_vocab_size": 9,  # number of vocab for age embedding ## kucdm 8, mimiciv 9
        "max_position_embedding": 512,  # 1119,  # maximum number of tokens
        "hidden_dropout_prob": 0.1,  # dropout rate
        "num_hidden_layers": 6,  # number of multi-head attention layers required
        "num_attention_heads": 12,  # number of attention heads
        "attention_probs_dropout_prob": 0.1,  # multi-head attention dropout rate
        "intermediate_size": 3072,  # the size of the "intermediate" layer in the transformer encoder
        "hidden_act": "gelu",
        # The non-linear activation function in the encoder and the pooler "gelu", 'relu', 'swish' are supported
        "initializer_range": 0.02,  # parameter weight initializer range
    })



cdm_bert_config_EHR_tokenizer = BertConfig({
        "vocab_size": 11973,  # number of disease + symbols for word embedding
        "hidden_size": 768,  # word embedding and seg embedding hidden size
        "domain_vocab_size": 8,  # number of vocab for age embedding
        "max_position_embedding": 512,  # 1119,  # maximum number of tokens
        "hidden_dropout_prob": 0.1,  # dropout rate
        "num_hidden_layers": 6,  # number of multi-head attention layers required
        "num_attention_heads": 12,  # number of attention heads
        "attention_probs_dropout_prob": 0.1,  # multi-head attention dropout rate
        "intermediate_size": 3072,  # the size of the "intermediate" layer in the transformer encoder
        "hidden_act": "gelu",
        # The non-linear activation function in the encoder and the pooler "gelu", 'relu', 'swish' are supported
        "initializer_range": 0.02,  # parameter weight initializer range
    })


