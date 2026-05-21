"""
Legacy OMOP-CDM repetitiveness analysis.

Compares 1..4-gram repetitiveness of the raw corpus vs the combination-based
(EHR Tokenizer style) tokenized corpus, plus an optional Wikipedia baseline.
OMOP counterpart of the MIMIC-IV ``read_result.py``.

Requires KUMC OMOP CDM artifacts not distributed with this repo. Paths are
repo-root-relative placeholders under ``./data/omop/``.
"""
import os
import json
import matplotlib.pyplot as plt
from collections import Counter
from itertools import islice, combinations
from tqdm import tqdm
import pandas as pd

VOCAB_JSON = './data/omop/counter.json'
EVAL_CORPUS = './data/omop/text.txt'
WIKI_PARQUET = './data/omop/train-00000-of-00002.parquet'
HIST_PNG = './data/omop/png/multiple_gram_histograms_with_wiki.png'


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
    colors = ['blue', 'green', 'orange', 'red']
    labels = ['Original', 'EHR Tokenized', 'Wikipedia_data']
    for idx, repetitiveness_data in enumerate(repetitiveness_data_list):
        for i, ngram in enumerate(range(1, 5)):
            axs[i // 2, i % 2].hist(repetitiveness_data[ngram], bins=200,
                                    color=colors[idx], alpha=0.3, label=labels[idx])
            axs[i // 2, i % 2].set_title(f'{ngram}-gram Repetitiveness')
            axs[i // 2, i % 2].set_xlabel('Repetitiveness')
            axs[i // 2, i % 2].set_ylabel('Frequency')
            axs[i // 2, i % 2].legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(HIST_PNG), exist_ok=True)
    plt.savefig(HIST_PNG)
    plt.close()


def line_calculate_repetitiveness(lines):
    repetitiveness_data = {1: [], 2: [], 3: [], 4: []}
    for line in tqdm(lines):
        line = [word for word in line.replace("#", " ").split() if word]
        for n in range(1, 5):
            repetitiveness_data[n].append(calculate_repetitiveness(line, n))
    for n in range(1, 5):
        repetitiveness_data[n] = [value for value in repetitiveness_data[n] if value != 0]
    return repetitiveness_data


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


def tokenizer(token_line, vocab):
    """Combination-based (EHR Tokenizer style) tokenizer."""
    token_lines = []
    for line in tqdm(token_line):
        line = line.split('#')
        lines = []
        for visit in line:
            visit = visit.split(' ')
            while True:
                combi_visit = list(combinations(visit, 2))
                max_key, max_freq, max_pair = find_max_frequency_pair(combi_visit, vocab)
                if max_key is not None:
                    visit.remove(max_pair[0])
                    visit.remove(max_pair[1])
                    visit.append(max_key)
                else:
                    break
            lines.append(" ".join(visit))
        token_lines.append(" ".join(lines))
    return token_lines


def main(file_path):
    with open(VOCAB_JSON, "r", encoding="utf-8") as file:
        vocab = json.loads(file.read())

    dataset = pd.read_parquet(WIKI_PARQUET)
    texts = dataset['text'].tolist()
    sentences = []
    for text in texts:
        if len(text) > 300:
            sentences.extend(text.split(". ")[:-1])
        if len(sentences) >= 90000:
            break
    sentences = sentences[:90000]
    data3 = line_calculate_repetitiveness(sentences)

    lines = read_text_file(file_path)
    data1 = line_calculate_repetitiveness(lines)
    token_line = tokenizer(lines, vocab)
    data2 = line_calculate_repetitiveness(token_line)

    plot_multiple_repetitiveness_histograms(data1, data2, data3)


if __name__ == '__main__':
    main(EVAL_CORPUS)
