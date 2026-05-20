import os
import pickle
import pytorch_pretrained_bert as Bert

# MIMIC-derived vocab files are not distributed in this repo; build them with
# dataloader/vocab/make_*_vocab.py. The loader below keeps this module importable
# even when the vocab files are absent (BEHRT itself still needs them at runtime).
_VOCAB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'dataloader', 'vocab')


def _load_vocab(name):
    path = os.path.join(_VOCAB_DIR, name)
    if os.path.isfile(path):
        with open(path, 'rb') as file:
            return pickle.load(file)
    return {}


BertVocab = _load_vocab('BEHRT_vocab.pkl')
ageVocab = _load_vocab('age_vocab.pkl')


class behrt_BertConfig(Bert.modeling.BertConfig):
    def __init__(self, config):
        super(behrt_BertConfig, self).__init__(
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
        self.seg_vocab_size = config.get('seg_vocab_size')
        self.age_vocab_size = config.get('age_vocab_size')

behrt_config = {
    'vocab_size': len(BertVocab.keys()), # number of disease + symbols for word embedding
    'hidden_size': 288, # word embedding and seg embedding hidden size
    'seg_vocab_size': 2, # number of vocab for seg embedding
    'age_vocab_size': len(ageVocab.keys()), # number of vocab for age embedding
    'max_position_embedding': 512, # maximum number of tokens
    'hidden_dropout_prob': 0.1, # dropout rate
    'num_hidden_layers': 6, # number of multi-head attention layers required
    'num_attention_heads': 12, # number of attention heads
    'attention_probs_dropout_prob': 0.1, # multi-head attention dropout rate
    'intermediate_size': 512, # the size of the "intermediate" layer in the transformer encoder
    'hidden_act': 'gelu', # The non-linear activation function in the encoder and the pooler "gelu", 'relu', 'swish' are supported
    'initializer_range': 0.02, # parameter weight initializer range
}