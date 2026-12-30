"""Patient file -> token table: time ordering, 30-minute de-duplication and merge application.

merge_rules.json = {"mode": "set" | "adjacent", "rules": {domain_id: [[a_id, b_id, new_id], ...]}}
(rules in learned order). A merge group is the set of codes of one domain in one 30-minute window.
  set      : EHR Tokenizer. The codes of a group are an unordered set; the earliest-learned rule whose two
             operands are both present is applied repeatedly.
  adjacent : BPE and random merges. The group keeps its recorded order; all occurrences of the
             earliest-learned adjacent pair are merged repeatedly.
Conditions and visit records are never merged.
"""
import heapq
import json
import os

import pandas as pd

from .paths import WINDOW, data, merges_vocab

# 0 demographic, 1 condition, 2 visit, 3 drug, 4 measurement, 6 procedure, 7 others
DOMAIN_MAP = {
    'patients': 0, 'gender': 0, 'admissions': 2,
    'diagnoses_icd': 1, 'chartevents': 4, 'labevents': 4,
    'emar': 3, 'prescriptions': 3, 'pharmacy': 3, 'ingredientevents': 3,
    'inputevents': 7, 'datetimeevents': 7, 'outputevents': 7,
    'omr': 4, 'microbiologyevents': 7, 'transfers': 2,
    'procedureevents': 6, 'procedures_icd': 6, 'services': 7, 'discharge': 2,
}
DATE_ONLY_FILES = ['procedures_icd', 'omr']      # date-only timestamps (stored at 00:00)


def effective_time(df):
    """Date-only sources sit at the end of their day, diagnoses after them."""
    t = pd.to_datetime(df['Time'], errors='coerce')
    eod = t.dt.floor('D') + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    eff = t.where(~df['FileName'].isin(DATE_ONLY_FILES), eod)
    return t, eff.where(df['FileName'] != 'diagnoses_icd', eod + pd.Timedelta(milliseconds=1))


def merge_set(items, partners):
    alive = {t: i for i, t in enumerate(items)}    # codes are unique within a group
    heap = [(rank, t, other, new) for t in items for other, rank, new in partners.get(t, ())
            if other in alive and t < other]
    heapq.heapify(heap)
    while heap:
        _, a, b, new = heapq.heappop(heap)
        if a not in alive or b not in alive:
            continue
        alive[new] = min(alive.pop(a), alive.pop(b))
        for other, rank, n2 in partners.get(new, ()):
            if other in alive:
                heapq.heappush(heap, (rank, min(new, other), max(new, other), n2))
    return sorted(alive, key=alive.get)


def merge_adjacent(items, rules):
    while len(items) >= 2:
        best = None
        for pair in zip(items, items[1:]):
            r = rules.get(pair)
            if r is not None and (best is None or r[0] < best[0]):
                best = (r[0], r[1], *pair)
        if best is None:
            break
        _, new, a, b = best
        out, i = [], 0
        while i < len(items):
            if i < len(items) - 1 and items[i] == a and items[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(items[i])
                i += 1
        items = out
    return items


class Converter:
    """row_cap: stop converting once a merged record exceeds this many tokens (pretraining keeps the first
    512 tokens only); None converts the whole record (downstream)."""

    def __init__(self, arm, row_cap=512):
        self.arm, self.row_cap, self.mode = arm, row_cap, None
        if merges_vocab(arm):
            self.vocab = pd.read_pickle(data('vocab', arm, 'vocab.pkl'))
            self._load_rules(os.path.join(data('vocab', arm), 'merge_rules.json'))
        else:
            self.vocab = pd.read_pickle(data('vocab', 'mimic4_vocab.pkl'))

    def _load_rules(self, path):
        with open(path) as f:
            spec = json.load(f)
        self.mode, self.rules = spec['mode'], {}
        for dom, rules in spec['rules'].items():
            if self.mode == 'set':
                partners = {}
                for rank, (a, b, new) in enumerate(rules):
                    partners.setdefault(a, []).append((b, rank, new))
                    partners.setdefault(b, []).append((a, rank, new))
                self.rules[int(dom)] = partners
            else:
                self.rules[int(dom)] = {(a, b): (rank, new) for rank, (a, b, new) in enumerate(rules)}

    def _merge(self, df):
        rows = []
        for _, g in df.groupby('_group', sort=True):
            items = [int(x) for x in g['Item']]
            rules = self.rules.get(int(g['Domain'].iat[0]))
            if rules and len(items) >= 2:
                items = merge_set(items, rules) if self.mode == 'set' else merge_adjacent(items, rules)
            base = {k: g[k].iat[0] for k in ('FileName', 'Time', 'Domain', 'visit_date')}
            rows.extend(dict(base, Item=it) for it in items)
            if self.row_cap is not None and len(rows) > self.row_cap:
                break
        return pd.DataFrame(rows)

    def __call__(self, patient, keep_group=False):
        """keep_group: add the merge-group id of every token (column 'group'; element arm only)."""
        df = patient.copy()
        df.at[df.index[0], 'Item'] = self.vocab.get(df['Item'].iloc[0], df['Item'].iloc[0])
        df['Time'] = df['Time'].ffill()
        df['_eff'] = effective_time(df)[1].values
        df['_row'] = range(len(df))
        df = pd.concat([df.iloc[:1], df.iloc[1:].sort_values(['_eff', '_row'], kind='stable')])
        df = df[df['Item'].notna()].reset_index(drop=True)
        df['visit_date'] = 365 * df['age'] + df['date']
        df['Domain'] = df['FileName'].map(DOMAIN_MAP).fillna(8).astype(int)
        df['_w'] = pd.to_datetime(df['Time']).dt.floor(WINDOW).values
        df = df.drop_duplicates(['_w', 'Item'], keep='first').reset_index(drop=True)
        df['_group'] = df.groupby(['Domain', '_w'], sort=False).ngroup()
        if self.mode:
            assert not keep_group, 'keep_group is defined for element tokens'
            df = self._merge(df)
        df['_order'] = df.groupby(['FileName', 'Time'], sort=False).ngroup()
        df = df.sort_values(['_order', 'Item']).reset_index(drop=True)
        cols = ['FileName', 'Time', 'Item', 'Domain', 'visit_date']
        return df[cols].assign(group=df['_group']) if keep_group else df[cols]
