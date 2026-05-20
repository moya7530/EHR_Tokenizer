import pytest


def test_kudataset_bpe_flag_builds_bpe_converter():
    """KU_Dataset(BPE_tokenizer=True) wires through to MIMIC_4_Converter(bpe_tokenizer=True)."""
    from glob import glob
    from dataloader.KU_Dataset import KU_Dataset
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter

    pkl_paths = glob('./data/mimic_4/train/*.pkl')
    if not pkl_paths:
        pytest.skip("No MIMIC-IV sample pkls")

    ds = KU_Dataset(
        pkl_paths[:5],
        model='our_discrete',
        mode='mimiciv',
        EHR_tokenizer=False,
        BPE_tokenizer=True,
    )

    conv = ds.tokenizer.converter
    assert isinstance(conv, MIMIC_4_Converter)
    assert conv.bpe_tokenizer is True
    assert conv.ehr_tokenizer is False
    assert conv.vocab['PAD'] == 0
    assert conv.vocab['CLS'] == 1
    assert len(conv.vocab) > 22883


def test_kudataset_bpe_exclusive_with_ehr():
    from dataloader.KU_Dataset import KU_Dataset

    with pytest.raises(AssertionError):
        KU_Dataset(
            [],
            model='our_discrete',
            mode='mimiciv',
            EHR_tokenizer=True,
            BPE_tokenizer=True,
        )
