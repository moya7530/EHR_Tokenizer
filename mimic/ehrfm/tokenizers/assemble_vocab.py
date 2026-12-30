"""Element vocabulary + learned merges -> vocabulary and merge rules of one arm.

  ehr_tau<T>     merges learned with pair frequency >= T
  bpe_tau<T>     the first n BPE merges of each domain, n = number of merges of ehr_tau<T> in that domain
  random_tau<T>  the same with random merges
--domains keeps the merges of the given domains only (domain ablation), stored as <arm>_<name>.

Usage: python -m ehrfm.tokenizers.assemble_vocab --arm ehr_tau5000
       python -m ehrfm.tokenizers.assemble_vocab --arm ehr_tau5000 --domains Drug --name drug
"""
import argparse
import json
import os

import pandas as pd

from ..paths import data

DOMAINS = {'Drug': 3, 'Measurement': 4, 'others': 7, 'Procedure': 6}


def load(order, kind, domain, name='rules'):
    with open(data('merges', order, kind, f'{domain}_{name}.json')) as f:
        return json.load(f)


def select(arm, domain):
    kind, tau = arm.split('_tau')
    freq = load('id', 'ehr', domain, 'freq')
    rules = [r for r in load('id', 'ehr', domain) if freq[r[2]] >= int(tau)]
    return rules if kind == 'ehr' else load('recorded', kind, domain)[:len(rules)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', required=True, help='ehr_tau<T> | bpe_tau<T> | random_tau<T>')
    ap.add_argument('--domains', nargs='+', choices=list(DOMAINS), default=list(DOMAINS))
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    atomic = pd.read_pickle(data('vocab', 'mimic4_vocab.pkl'))
    n = len(atomic)
    assert sorted(atomic.values) == list(range(n))
    name2id, merged, rules, count = {str(i): i for i in range(n)}, [], {}, {}
    for dom, dom_id in DOMAINS.items():
        out = []
        for x, y, new in (select(a.arm, dom) if dom in a.domains else []):
            if new not in name2id:            # two merge orders of adjacent BPE can reach the same token
                name2id[new] = n + len(merged)
                merged.append(new)
            out.append([name2id[x], name2id[y], name2id[new]])
        rules[str(dom_id)], count[dom] = out, len(out)
    vocab = pd.concat([atomic, pd.Series([name2id[m] for m in merged], index=merged, dtype='int64')])
    assert vocab.is_unique and vocab.index.is_unique
    d = data('vocab', a.arm + (f'_{a.name}' if a.name else ''))
    os.makedirs(d, exist_ok=True)
    vocab.to_pickle(os.path.join(d, 'vocab.pkl'))
    with open(os.path.join(d, 'merge_rules.json'), 'w') as f:
        json.dump({'mode': 'set' if a.arm.startswith('ehr') else 'adjacent', 'rules': rules}, f)
    print(f'{d}: {n} element + {len(merged)} merged tokens {count}')


if __name__ == '__main__':
    main()
