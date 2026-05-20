"""
Assemble a unified BPE vocab pickle + per-domain merge rule JSONs for the
our_discrete + BPE Tokenizer pretraining pipeline.

- Seeds special tokens and base concept IDs from mimic4_EHR_vocab.pkl so that
  mimic4_normalized_vocab.pkl and existing data pickles stay compatible.
  Original IDs of non-stripped entries are preserved.
- Strips legacy EHR merge tokens (string keys containing '_' that are not
  special prefixes like 'd_', 'p_', 'm_', 'o_') so the BPE vocab only contains
  base + BPE merges. Stripping creates gaps in the ID space; those gaps are
  left as-is (IDs are not contiguous) so surviving entries keep their IDs.
- Appends BPE adjacent merge tokens from the per-domain _adj_vocab.json files,
  starting from max(surviving_id) + 1, skipping any whose constituent base
  concepts are not in the surviving base vocab.
"""
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# The script lives at foundation/dataloader/vocab/make_BPE_Tokenizer_vocab.py
# so parents[2] resolves to the repo root (foundation/).
REPO_ROOT = Path(__file__).resolve().parents[2]

BASE_VOCAB_PATH = REPO_ROOT / 'dataloader' / 'vocab' / 'mimic4_EHR_vocab.pkl'
OUT_PICKLE      = REPO_ROOT / 'dataloader' / 'vocab' / 'mimic4_BPE_vocab.pkl'
OUT_JSON_DIR    = REPO_ROOT / 'dataloader' / 'vocab' / 'mimic_iv_BPE_vocab'

# External BPE result directory holding the per-domain *_adj_vocab.json merge
# rules. Override via the BPE_RESULT_DIR env var or the --bpe-result-dir CLI arg.
DEFAULT_BPE_RESULT_DIR = os.environ.get('BPE_RESULT_DIR', './data/bpe/result')

DOMAINS = ['condition', 'Drug', 'Measurement', 'Procedure', 'visit_occurrence', 'others']

# Keep tokens that start with these prefixes even if they contain '_'.
# These are domain-prefixed base concepts, not legacy EHR merges.
KEEP_UNDERSCORE_PREFIXES = ('d_', 'p_', 'm_', 'o_')


def _is_legacy_merge(token) -> bool:
    """A legacy EHR merge is a string key containing '_' that is NOT a
    prefix-tagged base concept (d_, p_, m_, o_).
    """
    if not isinstance(token, str):
        return False
    if '_' not in token:
        return False
    if token.startswith(KEEP_UNDERSCORE_PREFIXES):
        return False
    return True


def _merge_is_resolvable(merged_token: str, valid_parts: set) -> bool:
    """All underscore-separated pieces must be present in ``valid_parts``.

    ``valid_parts`` is a set of strings representing either:
      - integer vocab IDs (as strings) of surviving base tokens, OR
      - merge token strings (for the test-harness case where merges reference
        other base token names).
    The test harness uses base-token names ('100', '200') as part references;
    the real data uses integer vocab IDs (as strings, e.g. '39'). Both are
    exercised by checking string membership directly.
    """
    parts = merged_token.split('_')
    return all(p in valid_parts for p in parts)


def assemble_bpe_vocab(
    base_vocab: pd.Series,
    merges_by_domain: Dict[str, Dict[str, int]],
) -> Tuple[pd.Series, List[str]]:
    """Build the BPE vocab series.

    Preserves original IDs of non-stripped entries. Appends BPE merges with
    fresh IDs starting from max(surviving_id) + 1.

    A merge token like 'A_B_C' is resolvable if every underscore-separated
    constituent exists in the surviving ID/token space. Real BPE rules
    reference surviving vocab IDs (stringified integers), while the test
    harness references base token names — both forms are checked by building
    a union set from:
      - stringified values of surviving base entries (vocab IDs), and
      - index strings of surviving base entries (token names).
    Previously-appended BPE merges are added to this set, enabling multi-level
    merges like 'A_B_C' when ID(A_B) is appended before 'A_B_C'.
    """
    kept_mask = ~base_vocab.index.to_series().apply(_is_legacy_merge)
    stripped = base_vocab[kept_mask]
    # NOTE: do not reassign IDs; keep originals so data pickles stay compatible.

    # Valid atomic reference set: stringified surviving IDs ∪ surviving token
    # index strings. Real BPE rules use the former; the unit test uses the
    # latter. Previously-appended merge tokens join this set as they are made.
    valid_parts = {str(v) for v in stripped.values}
    valid_parts.update(str(k) for k in stripped.index)

    next_id = int(stripped.max()) + 1 if len(stripped) > 0 else 0

    # Dedupe across domains — first occurrence wins.
    seen: Dict[str, int] = {}
    for domain, rules in merges_by_domain.items():
        for merged_token, freq in rules.items():
            if merged_token in seen:
                continue
            seen[merged_token] = freq

    new_entries: Dict[str, int] = {}
    dropped: List[str] = []
    for merged_token in seen:
        if not _merge_is_resolvable(merged_token, valid_parts):
            dropped.append(merged_token)
            continue
        new_entries[merged_token] = next_id
        # The new merge token itself can participate in higher-order merges,
        # AND its new ID (as a string) can be referenced by them.
        valid_parts.add(merged_token)
        valid_parts.add(str(next_id))
        next_id += 1

    appended = pd.Series(new_entries, dtype=stripped.dtype)
    bpe_vocab = pd.concat([stripped, appended])
    return bpe_vocab, dropped


def main():
    parser = argparse.ArgumentParser(
        description='Assemble BPE vocab pickle + per-domain merge JSONs.',
    )
    parser.add_argument(
        '--bpe-result-dir',
        default=os.environ.get('BPE_RESULT_DIR', DEFAULT_BPE_RESULT_DIR),
        help=(
            'Directory containing per-domain <domain>_adj_vocab.json files. '
            f'Defaults to env BPE_RESULT_DIR or {DEFAULT_BPE_RESULT_DIR}.'
        ),
    )
    args = parser.parse_args()
    bpe_result_dir = args.bpe_result_dir

    print(f'Loading base vocab from {BASE_VOCAB_PATH} ...')
    base_vocab = pd.read_pickle(BASE_VOCAB_PATH)
    print(f'  base size: {len(base_vocab)}')

    merges_by_domain = {}
    for dom in DOMAINS:
        p = os.path.join(bpe_result_dir, f'{dom}_adj_vocab.json')
        with open(p, 'r') as f:
            merges_by_domain[dom] = json.load(f)
        print(f'  {dom}: {len(merges_by_domain[dom])} merges')

    bpe_vocab, dropped = assemble_bpe_vocab(base_vocab, merges_by_domain)
    print(
        f'Assembled BPE vocab: {len(bpe_vocab)} '
        f'(dropped {len(dropped)} unresolvable merges)'
    )
    if dropped[:5]:
        print(f'  first dropped: {dropped[:5]}')

    os.makedirs(os.path.dirname(OUT_PICKLE), exist_ok=True)
    bpe_vocab.to_pickle(OUT_PICKLE)
    print(f'  wrote {OUT_PICKLE}')

    os.makedirs(OUT_JSON_DIR, exist_ok=True)
    for dom, rules in merges_by_domain.items():
        out_path = os.path.join(OUT_JSON_DIR, f'{dom}_vocab.json')
        with open(out_path, 'w') as f:
            json.dump(rules, f)
        print(f'  wrote {out_path}')


if __name__ == '__main__':
    main()
