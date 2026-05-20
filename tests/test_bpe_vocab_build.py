import pandas as pd


def test_assemble_bpe_vocab_keeps_special_token_ids():
    """Special tokens retain the exact IDs from mimic4_EHR_vocab.pkl.

    After stripping legacy EHR merges (digit-only underscore keys like
    '100_200'), the survivors PAD/CLS/MASK/100/200 keep their ORIGINAL IDs
    (0, 1, 7, 11, 12). The legacy '100_200' (id 13) is dropped. BPE merges
    are appended with fresh IDs starting from max(surviving_id) + 1 = 13.
    '100_200_300' is skipped because base token '300' is missing.
    """
    from dataloader.vocab.make_BPE_Tokenizer_vocab import assemble_bpe_vocab

    base_vocab = pd.Series(
        {'PAD': 0, 'CLS': 1, 'MASK': 7, '100': 11, '200': 12, '100_200': 13}
    )
    merges_by_domain = {
        'condition': {'100_200': 99, '100_200_300': 50},  # 300 missing -> skipped
    }

    bpe_vocab, dropped = assemble_bpe_vocab(base_vocab, merges_by_domain)

    # Surviving non-merge entries preserve their ORIGINAL IDs.
    assert bpe_vocab['PAD'] == 0
    assert bpe_vocab['CLS'] == 1
    assert bpe_vocab['MASK'] == 7
    assert bpe_vocab['100'] == 11
    assert bpe_vocab['200'] == 12

    # Legacy '100_200' with id 13 was stripped, then re-added from BPE with fresh ID >= 13.
    assert '100_200' in bpe_vocab.index
    assert bpe_vocab['100_200'] >= 13
    assert bpe_vocab['100_200'] != 99  # fresh sequential id, not the JSON freq value

    # Unresolvable merge is dropped.
    assert '100_200_300' not in bpe_vocab.index
    assert '100_200_300' in dropped


def test_assemble_bpe_vocab_no_duplicate_ids():
    from dataloader.vocab.make_BPE_Tokenizer_vocab import assemble_bpe_vocab

    base_vocab = pd.Series({'PAD': 0, 'CLS': 1, '100': 2, '200': 3})
    merges_by_domain = {
        'condition': {'100_200': 500},
        'Drug': {'100_200': 400},  # same merge from two domains
    }

    bpe_vocab, _ = assemble_bpe_vocab(base_vocab, merges_by_domain)

    # No duplicate IDs.
    assert len(bpe_vocab) == len(bpe_vocab.unique())
    # Same merge from two domains is deduped.
    assert (bpe_vocab.index == '100_200').sum() == 1


def test_assemble_bpe_vocab_resolves_id_based_merge_keys():
    """BPE merge keys reference base-token IDs (stringified), not token names.
    Example: base {'d_E785': 39, 'd_E786': 40}, merge '39_40' (freq 100).
    Should resolve: 39 and 40 are IDs of base entries."""
    from dataloader.vocab.make_BPE_Tokenizer_vocab import assemble_bpe_vocab

    base_vocab = pd.Series({'PAD': 0, 'CLS': 1, 'd_E785': 39, 'd_E786': 40})
    merges_by_domain = {'condition': {'39_40': 100}}

    bpe_vocab, dropped = assemble_bpe_vocab(base_vocab, merges_by_domain)

    assert '39_40' in bpe_vocab.index
    assert '39_40' not in dropped
    # Assigned a fresh ID after max base ID
    assert bpe_vocab['39_40'] == 41


def test_assemble_bpe_vocab_drops_unresolvable_id_merge():
    """Merge key referencing an unknown ID gets dropped."""
    from dataloader.vocab.make_BPE_Tokenizer_vocab import assemble_bpe_vocab

    base_vocab = pd.Series({'PAD': 0, 'd_E785': 39, 'd_E786': 40})
    merges_by_domain = {'condition': {'39_999': 100}}  # 999 does not exist

    bpe_vocab, dropped = assemble_bpe_vocab(base_vocab, merges_by_domain)

    assert '39_999' not in bpe_vocab.index
    assert '39_999' in dropped
