"""Backbones of the paper: our | cehr | gpt | llama."""


def build_model(backbone, vocab_size, pad_token_id=0):
    if backbone == 'our':
        from .bert import BertForMaskedLM, our_config
        return BertForMaskedLM(our_config(vocab_size))
    if backbone == 'cehr':
        from .cehrbert import CehrBertConfig, CehrBertForPreTraining
        return CehrBertForPreTraining(CehrBertConfig(vocab_size=vocab_size))
    if backbone == 'gpt':
        from .decoders import GPTLanguageModel
        return GPTLanguageModel(vocab_size, pad_token_id)
    if backbone == 'llama':
        from .decoders import LlamaLanguageModel
        return LlamaLanguageModel(vocab_size, pad_token_id)
    raise ValueError(f'unknown backbone {backbone}')
