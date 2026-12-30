"""Adjacent-pair merge trainer for the BPE and random-merge baselines.

  selection_strategy = "frequency": merge the most frequent adjacent pair (BPE)
                       "random":    merge an adjacent pair drawn uniformly at random
Both read the codes of a group in recorded order and update the pair counts incrementally.
`merge_pairs` keeps the learned merges in order as [a, b, new].
"""
import random
from collections import Counter, defaultdict


class AdjacentBPETokenizer:
    def __init__(self, domain=None, selection_strategy="frequency", seed=42):
        assert selection_strategy in ("frequency", "random")
        self.domain = domain
        self.selection_strategy = selection_strategy
        self._rng = random.Random(seed)

        self.adj_vocab = {}
        self.merge_pairs = []               # learned order: [a, b, new]
        self.adj_transactions = {}          # {idx: [token, ...]} (order preserved)
        self.adj_pair_counts = Counter()    # {(a, b): count} (ordered tuple)
        self.adj_token_to_idx = defaultdict(set)
        self.transaction_weights = {}

    @staticmethod
    def _clean_token(token: str) -> str:
        return token[:-2] if token.endswith(".0") else token

    def _adj_initialize_stats(self, weighted_texts):
        self.adj_token_to_idx.clear()
        self.adj_pair_counts.clear()
        self.adj_transactions.clear()
        self.transaction_weights.clear()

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
        ids_a = self.adj_token_to_idx[token_a]
        ids_b = self.adj_token_to_idx[token_b]
        affected_indices = ids_a.intersection(ids_b)
        del self.adj_pair_counts[(token_a, token_b)]

        for idx in affected_indices:
            tokens = self.adj_transactions[idx]
            weight = self.transaction_weights[idx]
            new_tokens = []
            i = 0
            merged_positions = []
            while i < len(tokens):
                if (i < len(tokens) - 1
                        and tokens[i] == token_a
                        and tokens[i + 1] == token_b):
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
        if self.selection_strategy == "frequency":
            best_pair, freq = self.adj_pair_counts.most_common(1)[0]
            return best_pair, freq
        # uniform random over current candidate adjacent pairs
        keys = list(self.adj_pair_counts.keys())
        best_pair = self._rng.choice(keys)
        return best_pair, self.adj_pair_counts[best_pair]

    def train_adjacent(self, texts, target_merges):
        self.adj_vocab, self.merge_pairs = {}, []
        text_counter = Counter([t for t in texts if " " in t])
        self._adj_initialize_stats(text_counter)

        for i in range(target_merges):
            if not self.adj_pair_counts:
                print(f"[{self.domain}] No more pairs to merge at {i}.")
                break
            (token_a, token_b), freq = self._select_pair()
            new_token = f"{token_a}_{token_b}"
            self.adj_vocab[new_token] = freq
            self.merge_pairs.append([token_a, token_b, new_token])
            self._adj_merge_pair(token_a, token_b, new_token)
        return self
