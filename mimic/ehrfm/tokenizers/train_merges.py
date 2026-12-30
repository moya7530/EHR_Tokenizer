"""Learn the merges of one domain on the corpus of make_corpus.py.

--order id        EHR Tokenizer merges (set-aware; the order of the codes does not matter)
--order recorded  BPE and random merges on the recorded order, as many merges as the EHR trainer learns there

Merges are learned once down to --min_freq; larger thresholds tau are prefixes of the same list
(assemble_vocab.py). Domains with more than --max_groups groups are subsampled once with a fixed seed.

Usage: python -m ehrfm.tokenizers.train_merges --order id --domain Drug
Output: merges/<order>/<ehr|bpe|random>/<domain>_rules.json, <domain>_freq.json
"""
import argparse
import json
import os
import random
import re

from ..paths import data
from .adjacent_bpe_trainer import AdjacentBPETokenizer
from .ehr_merge_trainer import EHRMergeTrainer


def save(kind, order, domain, pairs, freq):
    d = data('merges', order, kind)
    os.makedirs(d, exist_ok=True)
    for name, obj in (('rules', pairs), ('freq', freq)):
        with open(os.path.join(d, f'{domain}_{name}.json'), 'w') as f:
            json.dump(obj, f)
    print(f'[{domain}] {kind}: {len(pairs)} merges')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--order', choices=['id', 'recorded'], required=True)
    ap.add_argument('--domain', choices=['Drug', 'Measurement', 'Procedure', 'others'], required=True)
    ap.add_argument('--cap', type=int, default=3000, help='maximum number of merges')
    ap.add_argument('--min_freq', type=int, default=100)
    ap.add_argument('--max_groups', type=int, default=1_000_000)
    ap.add_argument('--random_seed', type=int, default=42)
    a = ap.parse_args()
    with open(data('merges', a.order, 'corpus', f'text_{a.domain}.txt')) as f:
        groups = [g.strip() for g in re.split(r'[\n#]', f.read()) if g.strip()]
    if len(groups) > a.max_groups:
        groups = random.Random(0).sample(groups, a.max_groups)
    ehr = EHRMergeTrainer(a.domain)
    ehr.train(groups, a.cap, a.min_freq)
    save('ehr', a.order, a.domain, ehr.merge_pairs, ehr.vocab)
    if a.order == 'recorded':
        for kind, strategy in (('bpe', 'frequency'), ('random', 'random')):
            t = AdjacentBPETokenizer(a.domain, strategy, seed=a.random_seed)
            t.train_adjacent(groups, target_merges=len(ehr.merge_pairs))
            save(kind, a.order, a.domain, t.merge_pairs, t.adj_vocab)


if __name__ == '__main__':
    main()
