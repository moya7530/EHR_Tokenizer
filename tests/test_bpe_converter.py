import pandas as pd
import pytest


def _build_fake_converter(vocab_dict, bpe_vocab_entries):
    """vocab_dict: {merged_token_str: freq}.
       bpe_vocab_entries: list of (index_str, int_id) tuples."""
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter
    c = MIMIC_4_Converter.__new__(MIMIC_4_Converter)
    c.ehr_tokenizer = False
    c.bpe_tokenizer = True
    c.cehrbert_mode = False
    c.vocab = pd.Series({k: v for k, v in bpe_vocab_entries})
    c._vocab_index_set = set(c.vocab.index)
    c.vocab_dict = {1: vocab_dict, 3: None, 4: None, 6: None, 7: None, 2: None}
    c.sorted_merges = {
        1: sorted(vocab_dict.items(), key=lambda x: -x[1])
    } if vocab_dict else {}
    return c


def test_bpe_merges_adjacent_pair():
    c = _build_fake_converter(
        vocab_dict={'100_200': 50},
        bpe_vocab_entries=[('100_200', 999)],  # merge's int ID is 999
    )
    vdata = pd.DataFrame({
        'FileName': ['diagnoses_icd'] * 3,
        'Time':     [0, 0, 0],
        'Item':     [100, 200, 300],  # INT IDs
        'Value':    [1.0, 2.0, 3.0],
        'visit_date': [0, 0, 0],
        'Domain':   [1, 1, 1],
        'group_order': [0, 0, 0],
    })
    out = c.BPE_Tokenizer(vdata)
    assert out['Item'].tolist() == [999, 300]  # merged id, then 300
    assert out['Value'].tolist() == [3.0, 3.0]


def test_bpe_skips_non_adjacent_pair():
    c = _build_fake_converter(
        vocab_dict={'100_200': 50},
        bpe_vocab_entries=[('100_200', 999)],
    )
    vdata = pd.DataFrame({
        'FileName': ['diagnoses_icd'] * 3,
        'Time':     [0, 0, 0],
        'Item':     [100, 300, 200],
        'Value':    [1.0, 2.0, 3.0],
        'visit_date': [0, 0, 0],
        'Domain':   [1, 1, 1],
        'group_order': [0, 0, 0],
    })
    out = c.BPE_Tokenizer(vdata)
    assert out['Item'].tolist() == [100, 300, 200]


def test_bpe_applies_compound_merge_via_high_freq_first():
    """Rule '100_200' (freq 100) applies before '100_200_300' (freq 50).
    After '100_200' merge, list becomes [999, 300]. Then '100_200_300' splits
    to ('100', '200_300'); left_id=100, right_id=self.vocab['200_300'] which
    does not exist -> skipped. Final: [999, 300]."""
    c = _build_fake_converter(
        vocab_dict={'100_200': 100, '100_200_300': 50},
        bpe_vocab_entries=[('100_200', 999), ('100_200_300', 1001)],
    )
    vdata = pd.DataFrame({
        'FileName': ['diagnoses_icd'] * 3,
        'Time':     [0, 0, 0],
        'Item':     [100, 200, 300],
        'Value':    [1.0, 2.0, 3.0],
        'visit_date': [0, 0, 0],
        'Domain':   [1, 1, 1],
        'group_order': [0, 0, 0],
    })
    out = c.BPE_Tokenizer(vdata)
    assert out['Item'].tolist() == [999, 300]


def test_bpe_skips_merge_not_in_vocab():
    c = _build_fake_converter(
        vocab_dict={'100_200': 50},
        bpe_vocab_entries=[],  # merge not in vocab
    )
    vdata = pd.DataFrame({
        'FileName': ['diagnoses_icd'] * 3,
        'Time':     [0, 0, 0],
        'Item':     [100, 200, 300],
        'Value':    [1.0, 2.0, 3.0],
        'visit_date': [0, 0, 0],
        'Domain':   [1, 1, 1],
        'group_order': [0, 0, 0],
    })
    out = c.BPE_Tokenizer(vdata)
    assert out['Item'].tolist() == [100, 200, 300]


def test_bpe_handles_no_value_column():
    c = _build_fake_converter(
        vocab_dict={'100_200': 50},
        bpe_vocab_entries=[('100_200', 999)],
    )
    vdata = pd.DataFrame({
        'FileName': ['diagnoses_icd'] * 2,
        'Time':     [0, 0],
        'Item':     [100, 200],
        'visit_date': [0, 0],
        'Domain':   [1, 1],
        'group_order': [0, 0],
    })
    out = c.BPE_Tokenizer(vdata)
    assert out['Item'].tolist() == [999]
    assert 'Value' not in out.columns


def test_converter_rejects_both_ehr_and_bpe_flags():
    """MIMIC_4_Converter.__init__ asserts ehr_tokenizer and bpe_tokenizer are mutually exclusive."""
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter
    with pytest.raises(AssertionError, match="mutually exclusive"):
        MIMIC_4_Converter(ehr_tokenizer=True, bpe_tokenizer=True)


def test_bpe_converter_end_to_end_on_sample_pkl():
    from glob import glob
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter

    pkl_paths = glob('./data/mimic_4/train/*.pkl')
    if not pkl_paths:
        pytest.skip("No MIMIC-IV sample pkls available")

    c = MIMIC_4_Converter(bpe_tokenizer=True).load('dataloader/vocab')
    df = pd.read_pickle(pkl_paths[0])
    out = c(df)

    assert 'Item' in out.columns
    assert 'Domain' in out.columns
    assert 'visit_date' in out.columns
    assert len(out) > 0

    valid_ids = set(int(v) for v in c.vocab.values)
    out_ids = [int(x) for x in out['Item'].tolist()]
    missing = [x for x in out_ids if x not in valid_ids]
    assert len(missing) == 0, f"{len(missing)} Items not a valid vocab ID; first few: {missing[:5]}"


def test_bpe_load_populates_vocab_and_merges():
    """load() for bpe_tokenizer=True reads the pickle + 6 JSONs and sets
    vocab_dict, sorted_merges, _vocab_index_set correctly."""
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter

    c = MIMIC_4_Converter(bpe_tokenizer=True).load('dataloader/vocab')

    # vocab loaded
    assert len(c.vocab) > 0
    assert 'PAD' in c.vocab.index
    assert 'CLS' in c.vocab.index

    # all 6 domains present in vocab_dict
    assert set(c.vocab_dict.keys()) == {1, 2, 3, 4, 6, 7}
    for dom, rules in c.vocab_dict.items():
        assert rules is not None, f"domain {dom} has no rules"
        assert len(rules) > 0

    # sorted_merges is freq-desc
    for dom, merges in c.sorted_merges.items():
        if len(merges) > 1:
            freqs = [m[1] for m in merges]
            assert freqs == sorted(freqs, reverse=True), \
                f"domain {dom} merges not freq-desc sorted"

    # vocab index set cached
    assert isinstance(c._vocab_index_set, set)
    assert len(c._vocab_index_set) == len(c.vocab)
