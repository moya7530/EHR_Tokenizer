"""
Compare token-sequence repetitiveness across the three MIMIC-IV tokenizations:

  * Element tokenizer -> raw concept tokens (no merges)
  * BPE Tokenizer     -> adjacent-only merges (<domain>_adj_vocab.json)
  * EHR Tokenizer     -> combination-based merges (<domain>_vocab.json)

Reads the merge rules trained by ``tokenizer_trainer.py`` from ``RESULT_DIR``,
applies each tokenizer to an evaluation corpus, computes 1..4-gram repetitiveness
and writes a histogram PNG + a per-step n-gram text report. Multiprocessed.

Run from the repository root:
    python dataloader/tokenizer/train/mimic_iv/read_result.py
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from itertools import islice, combinations
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# --- Repository-root-relative paths -----------------------------------------
RESULT_DIR = './data/bpe/result'                         # trained merge rules
EVAL_CORPUS = './data/bpe/corpus/text_test.txt'          # corpus to evaluate
HIST_PNG = './data/bpe/result/multiple_gram_histograms.png'
NGRAM_TXT = './data/bpe/result/result_ngram.txt'

DOMAINS = ['condition', 'Drug', 'Measurement', 'Procedure', 'visit_occurrence', 'others']


def read_text_file(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file.readlines()]


def generate_n_grams(words, n):
    n_grams = zip(*(islice(words, i, None) for i in range(n)))
    return [' '.join(gram) for gram in n_grams]


def calculate_repetitiveness(text, n):
    n_grams = generate_n_grams(text, n)
    total_ngrams = len(n_grams)
    if total_ngrams == 0:
        return 0
    ngram_counts = Counter(n_grams)
    repeated_ngrams = sum(count - 1 for count in ngram_counts.values() if count > 1)
    return repeated_ngrams / total_ngrams


def plot_multiple_repetitiveness_histograms(*repetitiveness_data_list):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    colors = ['blue', 'orange', 'green']
    labels = ['Element tokenizer', 'BPE Tokenizer', 'EHR Tokenizer']
    for idx, repetitiveness_data in enumerate(repetitiveness_data_list):
        for i, ngram in enumerate(range(1, 5)):
            axs[i // 2, i % 2].hist(
                repetitiveness_data[ngram], bins=200,
                color=colors[idx], alpha=0.3, label=labels[idx],
            )
            axs[i // 2, i % 2].set_title(f'{ngram}-gram Repetitiveness')
            axs[i // 2, i % 2].set_xlabel('Repetitiveness')
            axs[i // 2, i % 2].set_ylabel('Frequency')
            axs[i // 2, i % 2].legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(HIST_PNG), exist_ok=True)
    plt.savefig(HIST_PNG)
    plt.close()


def find_max_frequency_pair(lst, vocab):
    max_freq = -1
    max_key = None
    max_pair = None
    for pair in lst:
        key = f"{pair[0]}_{pair[1]}"
        if key in vocab:
            freq = vocab[key]
            if freq > max_freq:
                max_freq = freq
                max_key = key
                max_pair = pair
    return max_key, max_freq, max_pair


# ---------- multiprocessing globals ----------
_MP_VOCAB = None
_MP_PARSED_MERGES = None
_MP_PAIR_LOOKUP = None  # (left, right) -> (merged_token, priority)


def _init_tokenizer_worker(vocab, parsed_merges):
    global _MP_VOCAB, _MP_PARSED_MERGES, _MP_PAIR_LOOKUP
    _MP_VOCAB = vocab
    _MP_PARSED_MERGES = parsed_merges
    if parsed_merges:
        _MP_PAIR_LOOKUP = {}
        for priority, (merged_token, left, right) in enumerate(parsed_merges):
            key = (left, right)
            if key not in _MP_PAIR_LOOKUP:  # first = highest priority
                _MP_PAIR_LOOKUP[key] = (merged_token, priority)
    else:
        _MP_PAIR_LOOKUP = {}


def _process_line_ehr(line):
    """EHR Tokenizer (combination-based) applied to one line."""
    line = line.split('#')
    lines = []
    for visit in line:
        visit = visit.split(' ')
        visit = [t.rstrip('.0') for t in visit]
        while True:
            combi_visit = list(combinations(visit, 2))
            max_key, max_freq, max_pair = find_max_frequency_pair(combi_visit, _MP_VOCAB)
            if max_key is not None:
                visit.remove(max_pair[0])
                visit.remove(max_pair[1])
                visit.append(max_key)
            else:
                break
        lines.append(" ".join(visit))
    return " ".join(lines)


def _process_line_bpe(line):
    """BPE Tokenizer (adjacent-based) applied to one line, lookup-optimized."""
    visits = line.split('#')
    merged_visits = []
    for visit in visits:
        tokens = [t.rstrip('.0') for t in visit.split()]
        changed = True
        while changed:
            changed = False
            best_idx = -1
            best_priority = len(_MP_PARSED_MERGES)  # lower = higher priority
            best_merged = None
            for i in range(len(tokens) - 1):
                pair_key = (tokens[i], tokens[i + 1])
                p = _MP_PAIR_LOOKUP.get(pair_key)
                if p is not None and p[1] < best_priority:
                    best_priority = p[1]
                    best_merged = p[0]
                    best_idx = i
            if best_idx >= 0:
                tokens = tokens[:best_idx] + [best_merged] + tokens[best_idx + 2:]
                changed = True
        merged_visits.append(' '.join(tokens))
    return ' '.join(merged_visits)


def _process_line_repetitiveness(line):
    words = [word for word in line.replace("#", " ").split() if word]
    return {n: calculate_repetitiveness(words, n) for n in range(1, 5)}


def tokenizer_ehr_multiprocess(token_line, vocab, num_workers=None, chunksize=50):
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    with Pool(processes=num_workers, initializer=_init_tokenizer_worker,
              initargs=(vocab, None)) as pool:
        return list(tqdm(pool.imap(_process_line_ehr, token_line, chunksize=chunksize),
                         total=len(token_line)))


def tokenizer_bpe_multiprocess(token_line, adj_vocab, num_workers=None, chunksize=50):
    sorted_merges = sorted(adj_vocab.items(), key=lambda x: -x[1])
    parsed_merges = []
    for merged_token, _ in sorted_merges:
        parts = merged_token.split('_', 1)
        if len(parts) != 2:
            continue
        parsed_merges.append((merged_token, parts[0], parts[1]))

    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    with Pool(processes=num_workers, initializer=_init_tokenizer_worker,
              initargs=(None, parsed_merges)) as pool:
        return list(tqdm(pool.imap(_process_line_bpe, token_line, chunksize=chunksize),
                         total=len(token_line)))


def line_calculate_repetitiveness_multiprocess(lines, step_name="", out_filepath="",
                                               num_workers=None, chunksize=200):
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    repetitiveness_data = {1: [], 2: [], 3: [], 4: []}

    with Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(_process_line_repetitiveness, lines, chunksize=chunksize),
                            total=len(lines)))

    for row in results:
        for n in range(1, 5):
            repetitiveness_data[n].append(row[n])

    def _summarize(write=None):
        for n in range(1, 5):
            repetitive = [value for value in repetitiveness_data[n] if value != 0]
            repetitiveness_data[n] = repetitive
            mean_val = np.mean(repetitive) if repetitive else 0
            print(f"{n}-gram: {mean_val}")
            if write:
                write(f"{n}-gram: {mean_val}\n")

    if out_filepath:
        with open(out_filepath, "a", encoding="utf-8") as f:
            if step_name:
                f.write(f"[{step_name}]\n")
            _summarize(write=f.write)
            f.write("\n")
    else:
        _summarize()

    return repetitiveness_data


def main(file_path):
    os.makedirs(os.path.dirname(NGRAM_TXT), exist_ok=True)
    with open(NGRAM_TXT, "w", encoding="utf-8") as f:
        f.write("=== Repetitiveness Results ===\n\n")

    # EHR Tokenizer (combination) merge rules
    vocab = {}
    for domain in DOMAINS:
        path = os.path.join(RESULT_DIR, f'{domain}_vocab.json')
        if os.path.exists(path):
            with open(path, 'r') as f:
                vocab.update(json.load(f))
        else:
            print(f"[warn] {path} not found; skipping domain for EHR vocab.")

    # BPE Tokenizer (adjacent) merge rules
    adj_vocab = {}
    for domain in DOMAINS:
        adj_path = os.path.join(RESULT_DIR, f'{domain}_adj_vocab.json')
        if os.path.exists(adj_path):
            with open(adj_path, 'r') as f:
                adj_vocab.update(json.load(f))
        else:
            print(f"[warn] {adj_path} not found; skipping domain for BPE vocab.")

    lines = read_text_file(file_path)

    print("Computing Element tokenizer repetitiveness...")
    data1 = line_calculate_repetitiveness_multiprocess(
        lines, step_name="Element tokenizer", out_filepath=NGRAM_TXT, num_workers=4)

    print("Applying EHR Tokenizer...")
    token_line_ehr = tokenizer_ehr_multiprocess(lines, vocab, num_workers=4)
    data_ehr = line_calculate_repetitiveness_multiprocess(
        token_line_ehr, step_name="EHR Tokenizer", out_filepath=NGRAM_TXT, num_workers=4)

    print("Applying BPE Tokenizer...")
    token_line_bpe = tokenizer_bpe_multiprocess(lines, adj_vocab, num_workers=4)
    data_bpe = line_calculate_repetitiveness_multiprocess(
        token_line_bpe, step_name="BPE Tokenizer", out_filepath=NGRAM_TXT, num_workers=4)

    # plot order matches labels: Element, BPE, EHR
    plot_multiple_repetitiveness_histograms(data1, data_bpe, data_ehr)


if __name__ == "__main__":
    main(EVAL_CORPUS)
