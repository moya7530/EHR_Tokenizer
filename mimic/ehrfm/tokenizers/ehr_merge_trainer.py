"""EHR Tokenizer merge trainer: unordered pairs inside a merge group.

Each group is a set of codes. The pair with the highest co-occurrence count over the groups is merged, until the
count falls below min_freq or `cap` merges are reached. Pair counts are updated incrementally with an inverted
index (code -> groups), so a merge only touches the groups that hold both codes.
`merge_pairs` keeps the learned merges in order as [a, b, new].
"""
import time
from collections import Counter, defaultdict
from itertools import combinations


class EHRMergeTrainer:
    """Combination-based (unordered) merge learner with incremental updates."""

    def __init__(self, domain=None):
        self.domain = domain
        self.merge_pairs = []
        self.vocab = {}
        self.token_to_idx = defaultdict(set)
        self.transactions = {}            # {idx: set(token, ...)}  order-independent
        self.transaction_weights = {}
        self.pair_counts = Counter()      # {(tokenA, tokenB): count}  sorted tuple

    @staticmethod
    def _clean_token(token: str) -> str:
        return token[:-2] if token.endswith('.0') else token

    def _initialize_stats(self, weighted_texts):
        print("Initializing statistics (combination mode)...", flush=True)
        self.token_to_idx.clear()
        self.pair_counts.clear()
        self.transactions.clear()
        self.transaction_weights.clear()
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

    def train(self, texts, cap, min_freq):
        print(f"[{self.domain}] counting initial texts...", flush=True)
        text_counter = Counter([t for t in texts if ' ' in t])
        self._initialize_stats(text_counter)
        start = time.time()
        for i in range(cap):
            if not self.pair_counts:
                print(f"[{self.domain}] no more pairs at {i}", flush=True)
                break
            best_pair, max_freq = self.pair_counts.most_common(1)[0]
            if max_freq < min_freq:
                print(f"[{self.domain}] stop early: max_freq {max_freq} < {min_freq} at merge {i}", flush=True)
                break
            a, b = best_pair
            new_token = f"{a}_{b}"
            self.vocab[new_token] = max_freq
            self.merge_pairs.append([a, b, new_token])
            self._merge_pair(a, b, new_token)
            if (i + 1) % 500 == 0:
                print(f"[{self.domain}] merge {i+1}/{cap}: {new_token} ({max_freq})  "
                      f"{time.time()-start:.0f}s", flush=True)
        print(f"[{self.domain}] finished {len(self.vocab)} merges in {time.time()-start:.1f}s", flush=True)

    def _merge_pair(self, token_a, token_b, new_token):
        ids_a = self.token_to_idx[token_a]
        ids_b = self.token_to_idx[token_b]
        affected = ids_a.intersection(ids_b)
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
                np_ = tuple(sorted((new_token, t)))
                self.pair_counts[np_] += weight
        for idx in changes:
            self.token_to_idx[token_a].discard(idx)
            self.token_to_idx[token_b].discard(idx)
            self.token_to_idx[new_token].add(idx)
