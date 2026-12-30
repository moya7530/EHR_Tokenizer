"""Merge trainers, same as the MIMIC pipeline code (mimic/ehrfm/tokenizers/ehr_merge_trainer.py and
mimic/ehrfm/tokenizers/adjacent_bpe_trainer.py) with the learned merges recorded.
Algorithms and tie-breaking are unchanged.

EHRMergeTrainer      : set-aware (unordered, within-group pair) merges, stop when best freq < min_freq.
AdjacentBPETokenizer : adjacent-pair merges in recorded order; 'frequency' (BPE) or 'random' selection.
"""
import random
import time
from collections import Counter, defaultdict
from itertools import combinations

RANK_BASE = 10_000_000


class EHRMergeTrainer:
    def __init__(self, domain=None, log=print):
        self.domain = domain
        self.log = log
        self.vocab = {}                   # merged token -> frequency at merge time
        self.merge_pairs = []             # [a, b, new] in learned order
        self.token_to_idx = defaultdict(set)
        self.transactions = {}
        self.transaction_weights = {}
        self.pair_counts = Counter()

    @staticmethod
    def _clean_token(token):
        return token[:-2] if token.endswith('.0') else token

    def _initialize_stats(self, weighted_texts):
        self.token_to_idx.clear(); self.pair_counts.clear()
        self.transactions.clear(); self.transaction_weights.clear()
        for idx, (text_key, count) in enumerate(weighted_texts.items()):
            tokens = set(self._clean_token(t) for t in text_key.split())
            if len(tokens) < 2:
                continue
            self.transactions[idx] = tokens
            self.transaction_weights[idx] = count
            for token in tokens:
                self.token_to_idx[token].add(idx)
            for pair in combinations(sorted(tokens), 2):
                self.pair_counts[pair] += count

    def train(self, texts, vocab_size, min_freq):
        text_counter = Counter([t for t in texts if ' ' in t])
        self._initialize_stats(text_counter)
        start = time.time()
        for i in range(vocab_size):
            if not self.pair_counts:
                self.log(f'[{self.domain}] no more pairs at {i}')
                break
            best_pair, max_freq = self.pair_counts.most_common(1)[0]
            if max_freq < min_freq:
                self.log(f'[{self.domain}] stop: max_freq {max_freq} < {min_freq} at merge {i}')
                break
            a, b = best_pair
            new_token = f'{a}_{b}'
            self.vocab[new_token] = max_freq
            self.merge_pairs.append([a, b, new_token])
            self._merge_pair(a, b, new_token)
            if (i + 1) % 500 == 0:
                self.log(f'[{self.domain}] merge {i+1}: {new_token} ({max_freq}) {time.time()-start:.0f}s')
        return self

    def _merge_pair(self, token_a, token_b, new_token):
        affected = self.token_to_idx[token_a].intersection(self.token_to_idx[token_b])
        del self.pair_counts[(token_a, token_b)]
        changes = []
        for idx in affected:
            tokens = self.transactions[idx]
            weight = self.transaction_weights[idx]
            for t in tokens:
                if t == token_a or t == token_b:
                    continue
                pa = tuple(sorted((token_a, t)))
                pb = tuple(sorted((token_b, t)))
                self.pair_counts[pa] -= weight
                if self.pair_counts[pa] <= 0:
                    del self.pair_counts[pa]
                self.pair_counts[pb] -= weight
                if self.pair_counts[pb] <= 0:
                    del self.pair_counts[pb]
            tokens.remove(token_a)
            tokens.remove(token_b)
            tokens.add(new_token)
            changes.append(idx)
            for t in tokens:
                if t == new_token:
                    continue
                self.pair_counts[tuple(sorted((new_token, t)))] += weight
        for idx in changes:
            self.token_to_idx[token_a].discard(idx)
            self.token_to_idx[token_b].discard(idx)
            self.token_to_idx[new_token].add(idx)


class AdjacentBPETokenizer:
    def __init__(self, domain=None, selection_strategy='frequency', seed=42, log=print):
        assert selection_strategy in ('frequency', 'random')
        self.domain = domain
        self.log = log
        self.selection_strategy = selection_strategy
        self._rng = random.Random(seed)
        self.adj_vocab = {}
        self.merge_pairs = []
        self.adj_transactions = {}
        self.adj_pair_counts = Counter()
        self.adj_token_to_idx = defaultdict(set)
        self.transaction_weights = {}

    @staticmethod
    def _clean_token(token):
        return token[:-2] if token.endswith('.0') else token

    def _adj_initialize_stats(self, weighted_texts):
        self.adj_token_to_idx.clear(); self.adj_pair_counts.clear()
        self.adj_transactions.clear(); self.transaction_weights.clear()
        for idx, (text_key, count) in enumerate(weighted_texts.items()):
            tokens = [self._clean_token(t) for t in text_key.split()]
            if len(tokens) < 2:
                continue
            self.adj_transactions[idx] = tokens
            self.transaction_weights[idx] = count
            for token in tokens:
                self.adj_token_to_idx[token].add(idx)
            for i in range(len(tokens) - 1):
                self.adj_pair_counts[(tokens[i], tokens[i + 1])] += count

    def _adj_merge_pair(self, token_a, token_b, new_token):
        affected_indices = self.adj_token_to_idx[token_a].intersection(self.adj_token_to_idx[token_b])
        del self.adj_pair_counts[(token_a, token_b)]
        for idx in affected_indices:
            tokens = self.adj_transactions[idx]
            weight = self.transaction_weights[idx]
            new_tokens, merged_positions, i = [], [], 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == token_a and tokens[i + 1] == token_b:
                    pos = len(new_tokens)
                    merged_positions.append(pos)
                    if new_tokens:
                        left = new_tokens[-1]
                        self.adj_pair_counts[(left, token_a)] -= weight
                        if self.adj_pair_counts[(left, token_a)] <= 0:
                            del self.adj_pair_counts[(left, token_a)]
                    if i + 2 < len(tokens):
                        right = tokens[i + 2]
                        self.adj_pair_counts[(token_b, right)] -= weight
                        if self.adj_pair_counts[(token_b, right)] <= 0:
                            del self.adj_pair_counts[(token_b, right)]
                    new_tokens.append(new_token)
                    if pos > 0:
                        self.adj_pair_counts[(new_tokens[pos - 1], new_token)] += weight
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            for pos in merged_positions:
                if pos + 1 < len(new_tokens):
                    self.adj_pair_counts[(new_token, new_tokens[pos + 1])] += weight
            self.adj_transactions[idx] = new_tokens
            self.adj_token_to_idx[token_a].discard(idx)
            self.adj_token_to_idx[token_b].discard(idx)
            self.adj_token_to_idx[new_token].add(idx)

    def _select_pair(self):
        if self.selection_strategy == 'frequency':
            return self.adj_pair_counts.most_common(1)[0]
        keys = list(self.adj_pair_counts.keys())
        best_pair = self._rng.choice(keys)
        return best_pair, self.adj_pair_counts[best_pair]

    def train_adjacent(self, texts, target_merges, stop_reduction=None):
        """stop_reduction (compression-matched BPE): also stop once the summed pair frequency of the
        merges learned so far reaches this many tokens (None = only target_merges; unchanged behaviour)."""
        self.adj_vocab, self.merge_pairs = {}, []
        self._adj_initialize_stats(Counter([t for t in texts if ' ' in t]))
        reduced = 0
        for i in range(target_merges):
            if not self.adj_pair_counts:
                self.log(f'[{self.domain}] no more pairs to merge at {i}')
                break
            if stop_reduction is not None and reduced >= stop_reduction:
                self.log(f'[{self.domain}] reduction {reduced} >= {stop_reduction} at merge {i}')
                break
            (token_a, token_b), freq = self._select_pair()
            new_token = f'{token_a}_{token_b}'
            self.adj_vocab[new_token] = freq if self.selection_strategy == 'frequency' else RANK_BASE - i
            self.merge_pairs.append([token_a, token_b, new_token])
            self._adj_merge_pair(token_a, token_b, new_token)
            reduced += freq
        return self
