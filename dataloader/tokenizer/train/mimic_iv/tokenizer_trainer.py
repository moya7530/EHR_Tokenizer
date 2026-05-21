"""
Train the per-domain merge rules for the two MIMIC-IV tokenizers.

This single trainer learns BOTH merge schemes from the same corpus; the names
match the methods consumed at inference time in
``dataloader/converter/mimic_4_converter.py``:

  * EHR Tokenizer  -> combination-based merge. Within a visit the highest global
    frequency *unordered* concept pair is merged repeatedly. Order independent.
    Produces ``<domain>_vocab.json`` (+ ``<domain>_counter.json``).

  * BPE Tokenizer  -> adjacent-only merge. Standard byte-pair encoding: only the
    most frequent *adjacent* (ordered) bigram is merged each step. Order aware.
    Produces ``<domain>_adj_vocab.json`` (+ ``<domain>_adj_counter.json``).

Inputs are the per-domain ``text_<domain>.txt`` corpus files produced by
``make_corpus.py``. Outputs land in ``RESULT_DIR``; ``<domain>_adj_vocab.json``
is the file ``dataloader/vocab/make_BPE_Tokenizer_vocab.py`` reads (its
``--bpe-result-dir`` defaults to the same ``./data/bpe/result``).

Run from the repository root:
    python dataloader/tokenizer/train/mimic_iv/tokenizer_trainer.py --mode both
"""
import argparse
import json
import re
import ast
import time
import os
from collections import Counter, defaultdict
from itertools import combinations
from tqdm import tqdm

# --- Repository-root-relative paths -----------------------------------------
CORPUS_DIR = './data/bpe/corpus'   # text_<domain>.txt inputs (make_corpus.py)
RESULT_DIR = './data/bpe/result'   # merge-rule JSON outputs

# domain -> source FileName tables (must match make_corpus.py)
COLUMNS_MAP = {
    'condition': ['diagnoses_icd'],
    'Procedure': ['procedures_icd'],
    'visit_occurrence': ['admissions', 'transfers', 'discharge'],
    'Measurement': ['chartevents', 'labevents', 'omr', 'microbiologyevents'],
    'Drug': ['emar', 'prescriptions', 'pharmacy', 'ingredientevents'],
    'others': ['inputevents', 'datetimeevents', 'outputevents', 'services'],
}


class MergeTokenizerTrainer:
    """Learns EHR Tokenizer (combination) and BPE Tokenizer (adjacent) merges."""

    def __init__(self, domain=None, result_dir=RESULT_DIR):
        self.domain = domain
        self.result_dir = result_dir

        # ── EHR Tokenizer (조합 기반) 상태 ───────────────────────
        self.vocab = {}
        self.token_to_idx = defaultdict(set)
        self.transactions = {}            # {idx: set(token, ...)}  순서 무시
        self.transaction_weights = {}
        self.pair_counts = Counter()      # {(tokenA, tokenB): count}  정렬된 tuple

        # ── BPE Tokenizer (인접 기반) 상태 ──────────────────────
        self.adj_vocab = {}
        self.adj_transactions = {}        # {idx: [token, ...]}  순서 보존 필수
        self.adj_pair_counts = Counter()  # {(tokenA, tokenB): count}  순서 있는 tuple
        self.adj_token_to_idx = defaultdict(set)

    def _clean_token(self, token: str) -> str:
        if token.endswith('.0'):
            return token[:-2]
        return token

    def load_vocab(self, vocab_path):
        """Optionally seed the EHR vocab from an existing frequency JSON."""
        with open(vocab_path, 'r') as f:
            raw_vocab = json.load(f)
        self.vocab = {}
        for k, v in raw_vocab.items():
            if v < 2000:
                continue
            if k.startswith("(") and k.endswith(")"):
                try:
                    parsed = ast.literal_eval(k)
                    if isinstance(parsed, tuple) and len(parsed) == 2:
                        k = f"{parsed[0]}_{parsed[1]}"
                except (ValueError, SyntaxError):
                    pass
            self.vocab[k] = v
        print(f'Vocab loaded: {len(self.vocab)} items')

    # ════════════════════════════════════════════════════════════
    # EHR Tokenizer : 조합 기반 (Set 트랜잭션, unordered combinations)
    # ════════════════════════════════════════════════════════════

    def _ehr_initialize_stats(self, weighted_texts):
        print("Initializing statistics (EHR Tokenizer / combination mode)...")
        self.token_to_idx.clear()
        self.pair_counts.clear()
        self.transactions.clear()
        self.transaction_weights.clear()

        for idx, (text_key, count) in enumerate(tqdm(weighted_texts.items())):
            tokens = set(self._clean_token(t) for t in text_key.split())
            if len(tokens) < 2:
                continue
            self.transactions[idx] = tokens
            self.transaction_weights[idx] = count
            for token in tokens:
                self.token_to_idx[token].add(idx)
            for pair in combinations(sorted(tokens), 2):
                self.pair_counts[pair] += count

    def train_EHR_Tokenizer(self, texts, vocab_size, min_freq=2000):
        """Train the EHR Tokenizer (combination-based) merge rules."""
        print("Counting initial texts (EHR Tokenizer / combination mode)...")
        text_counter = Counter([t for t in texts if ' ' in t])
        self._ehr_initialize_stats(text_counter)

        start_time = time.time()
        pbar = tqdm(range(vocab_size))
        for i in pbar:
            if not self.pair_counts:
                break
            best_pair, max_freq = self.pair_counts.most_common(1)[0]
            if max_freq < min_freq:
                print(f"[EHR] Stopping early: max frequency {max_freq} < {min_freq}")
                break
            token_a, token_b = best_pair
            new_token = f"{token_a}_{token_b}"
            self.vocab[new_token] = max_freq
            self._ehr_merge_pair(token_a, token_b, new_token)
            if (i + 1) % 100 == 0:
                pbar.set_description(f"[EHR] Merge: {new_token} ({max_freq})")
                self._ehr_save_checkpoint()

        print(f"[EHR Tokenizer] Training finished in {time.time() - start_time:.2f}s")
        self._ehr_save_final()

    def _ehr_merge_pair(self, token_a, token_b, new_token):
        ids_a = self.token_to_idx[token_a]
        ids_b = self.token_to_idx[token_b]
        affected_indices = ids_a.intersection(ids_b)
        del self.pair_counts[(token_a, token_b)]
        changes = []

        for idx in affected_indices:
            tokens = self.transactions[idx]
            weight = self.transaction_weights[idx]
            for t in tokens:
                if t == token_a or t == token_b:
                    continue
                pair_a = tuple(sorted((token_a, t)))
                pair_b = tuple(sorted((token_b, t)))
                self.pair_counts[pair_a] -= weight
                if self.pair_counts[pair_a] <= 0:
                    del self.pair_counts[pair_a]
                self.pair_counts[pair_b] -= weight
                if self.pair_counts[pair_b] <= 0:
                    del self.pair_counts[pair_b]
            tokens.remove(token_a)
            tokens.remove(token_b)
            tokens.add(new_token)
            changes.append(idx)
            for t in tokens:
                if t == new_token:
                    continue
                new_pair = tuple(sorted((new_token, t)))
                self.pair_counts[new_pair] += weight

        for idx in changes:
            self.token_to_idx[token_a].discard(idx)
            self.token_to_idx[token_b].discard(idx)
            self.token_to_idx[new_token].add(idx)

    def _ehr_save_checkpoint(self):
        os.makedirs(self.result_dir, exist_ok=True)
        path = os.path.join(self.result_dir, f'{self.domain}_vocab.json')
        with open(path, 'w') as f:
            json.dump(self.vocab, f)

    def _ehr_save_final(self):
        os.makedirs(self.result_dir, exist_ok=True)
        final_counts = {}
        for idx, tokens in self.transactions.items():
            text = " ".join(tokens)
            weight = self.transaction_weights[idx]
            final_counts[text] = final_counts.get(text, 0) + weight
        with open(os.path.join(self.result_dir, f'{self.domain}_counter.json'), 'w') as f:
            json.dump(final_counts, f)
        with open(os.path.join(self.result_dir, f'{self.domain}_vocab.json'), 'w') as f:
            json.dump(self.vocab, f)
        print(f"[EHR Tokenizer] Saved. vocab size: {len(self.vocab)}")

    # ════════════════════════════════════════════════════════════
    # BPE Tokenizer : 인접 기반 (List 트랜잭션, adjacent bigrams only)
    # ════════════════════════════════════════════════════════════

    def _bpe_initialize_stats(self, weighted_texts):
        """
        BPE(인접) 초기 통계 구축.
        EHR(_ehr_initialize_stats)와 달리:
        - transactions을 Set이 아닌 List로 저장 (순서 보존 필수)
        - combinations() 대신 연속된 bigram만 집계
        """
        print("Initializing statistics (BPE Tokenizer / adjacent mode)...")
        self.adj_token_to_idx.clear()
        self.adj_pair_counts.clear()
        self.adj_transactions.clear()
        self.transaction_weights.clear()  # 가중치는 두 방식 공유

        for idx, (text_key, count) in enumerate(tqdm(weighted_texts.items())):
            tokens = [self._clean_token(t) for t in text_key.split()]  # list 유지 (순서 중요)
            if len(tokens) < 2:
                continue

            self.adj_transactions[idx] = tokens
            self.transaction_weights[idx] = count

            for token in tokens:
                self.adj_token_to_idx[token].add(idx)

            for i in range(len(tokens) - 1):
                self.adj_pair_counts[(tokens[i], tokens[i + 1])] += count

    def _bpe_merge_pair(self, token_a, token_b, new_token):
        """
        BPE(인접) 병합 + Incremental Update.
        - 반드시 인접한 (token_a, token_b) 쌍만 병합
        - 병합 전후 인접 bigram 빈도만 증감 (전체 combinations 재계산 없음)
        """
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

    def train_BPE_Tokenizer(self, texts, vocab_size, min_freq=100):
        """Train the BPE Tokenizer (adjacent-only) merge rules."""
        print("Counting initial texts (BPE Tokenizer / adjacent mode)...")
        text_counter = Counter([t for t in texts if ' ' in t])
        self._bpe_initialize_stats(text_counter)

        start_time = time.time()
        pbar = tqdm(range(vocab_size))

        for i in pbar:
            if not self.adj_pair_counts:
                print("No more pairs to merge.")
                break

            best_pair, max_freq = self.adj_pair_counts.most_common(1)[0]

            if max_freq < min_freq:
                print(f"[BPE] Stopping early: max frequency {max_freq} < {min_freq}")
                break

            token_a, token_b = best_pair
            new_token = f"{token_a}_{token_b}"
            self.adj_vocab[new_token] = max_freq

            self._bpe_merge_pair(token_a, token_b, new_token)

            if (i + 1) % 100 == 0:
                pbar.set_description(f"[BPE] Merge: {new_token} ({max_freq})")
                self._bpe_save_checkpoint()

        print(f"[BPE Tokenizer] Training finished in {time.time() - start_time:.2f}s")
        self._bpe_save_final()

    def _bpe_save_checkpoint(self):
        os.makedirs(self.result_dir, exist_ok=True)
        path = os.path.join(self.result_dir, f'{self.domain}_adj_vocab.json')
        with open(path, 'w') as f:
            json.dump(self.adj_vocab, f)

    def _bpe_save_final(self):
        os.makedirs(self.result_dir, exist_ok=True)
        final_counts = {}
        for idx, tokens in self.adj_transactions.items():
            text = " ".join(tokens)
            weight = self.transaction_weights[idx]
            final_counts[text] = final_counts.get(text, 0) + weight

        with open(os.path.join(self.result_dir, f'{self.domain}_adj_counter.json'), 'w') as f:
            json.dump(final_counts, f)
        with open(os.path.join(self.result_dir, f'{self.domain}_adj_vocab.json'), 'w') as f:
            json.dump(self.adj_vocab, f)
        print(f"[BPE Tokenizer] Saved. vocab size: {len(self.adj_vocab)}")

    def tokenizer_BPE(self, token_line):
        """
        Apply the trained BPE Tokenizer to text lines.
        adj_vocab을 빈도 내림차순으로 정렬 후 인접 쌍에 greedy merge 적용.
        """
        if not self.adj_vocab:
            raise RuntimeError("adj_vocab is empty. Run train_BPE_Tokenizer() or load_BPE_vocab() first.")

        sorted_merges = sorted(self.adj_vocab.items(), key=lambda x: -x[1])

        token_lines = []
        for line in tqdm(token_line):
            visits = line.split('#')
            merged_visits = []
            for visit in visits:
                tokens = visit.split()
                for merged_token, _ in sorted_merges:
                    parts = merged_token.split('_', 1)
                    if len(parts) != 2:
                        continue
                    pair = tuple(parts)
                    new_tokens = []
                    i = 0
                    while i < len(tokens):
                        if (i < len(tokens) - 1
                                and tokens[i] == pair[0]
                                and tokens[i + 1] == pair[1]):
                            new_tokens.append(merged_token)
                            i += 2
                        else:
                            new_tokens.append(tokens[i])
                            i += 1
                    tokens = new_tokens
                merged_visits.append(' '.join(tokens))
            token_lines.append('#'.join(merged_visits))
        return token_lines

    def load_BPE_vocab(self, vocab_path):
        """Load a saved BPE (adjacent) merge vocab."""
        with open(vocab_path, 'r') as f:
            self.adj_vocab = json.load(f)
        print(f"[BPE Tokenizer] Vocab loaded: {len(self.adj_vocab)} items")


def _load_corpus(domain):
    file_path = os.path.join(CORPUS_DIR, f'text_{domain}.txt')
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    with open(file_path, 'r') as f:
        content = f.read()
    result = re.split(r'[\n#]', content)
    return [r.strip() for r in result if r.strip()]


def main():
    parser = argparse.ArgumentParser(
        description='Train per-domain EHR Tokenizer / BPE Tokenizer merge rules.',
    )
    parser.add_argument(
        '--mode', choices=['ehr', 'bpe', 'both'], default='both',
        help="Which tokenizer to train: EHR Tokenizer (combination), BPE Tokenizer (adjacent), or both.",
    )
    parser.add_argument('--vocab-size', type=int, default=3000,
                        help='Max number of merges per domain.')
    parser.add_argument('--result-dir', default=RESULT_DIR,
                        help=f'Output directory for merge-rule JSONs (default {RESULT_DIR}).')
    parser.add_argument('--domains', nargs='*', default=list(COLUMNS_MAP.keys()),
                        help='Domains to train (default: all).')
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)

    for domain in args.domains:
        print(f"\n{'=' * 50}\nProcessing domain: {domain}\n{'=' * 50}")
        try:
            result = _load_corpus(domain)
            if result is None:
                continue

            if args.mode in ('ehr', 'both'):
                print("\n[1] EHR Tokenizer (combination-based)")
                trainer = MergeTokenizerTrainer(domain=domain, result_dir=args.result_dir)
                trainer.train_EHR_Tokenizer(result, args.vocab_size)

            if args.mode in ('bpe', 'both'):
                print("\n[2] BPE Tokenizer (adjacent-based)")
                trainer = MergeTokenizerTrainer(domain=domain, result_dir=args.result_dir)
                trainer.train_BPE_Tokenizer(result, args.vocab_size)

        except Exception as e:
            print(f"Error processing {domain}: {e}")


if __name__ == '__main__':
    main()
