"""
Legacy OMOP-CDM tokenizer trainer (combination-based / EHR Tokenizer style).

This is the KUMC OMOP-CDM precursor of the MIMIC-IV EHR Tokenizer: within each
visit it repeatedly merges the highest global-frequency *unordered* concept pair
(combinations), i.e. the EHR Tokenizer scheme (no adjacent/BPE mode here).

Requires KUMC OMOP CDM artifacts not distributed with this repo. Paths are
repo-root-relative placeholders under ``./data/omop/``.
"""
import os
import re
from collections import Counter
from itertools import combinations
import json
import ast
import pandas as pd
from tqdm import tqdm

TEXT_PATH = './data/omop/text.txt'
FREQUENCY_PATH = './data/omop/frequency.pkl'
VOCAB_PATH = './data/omop/vocab.json'
VOCAB_OUT_PATH = './data/omop/vocab2.json'
COUNTER_OUT_PATH = './data/omop/counter2.json'
TEST_OUT_PATH = './data/omop/test.json'
RESULT_DIR = './data/omop/result'


class Tokenizer:
    """Combination-based (EHR Tokenizer style) merge trainer for OMOP CDM."""

    def __init__(self):
        self.top_n = 1000000
        self.vocab = pd.read_pickle(FREQUENCY_PATH).to_dict()

    def load_vocab(self, vocab_path):
        with open(vocab_path, 'r') as f:
            self.vocab = json.load(f)
        self.vocab = {key: value for key, value in self.vocab.items() if value >= 2000}
        renamed_data = {}
        for k, v in self.vocab.items():
            if isinstance(k, str) and k.startswith("(") and k.endswith(")"):
                try:
                    parsed_tuple = ast.literal_eval(k)
                    if isinstance(parsed_tuple, tuple) and len(parsed_tuple) == 2:
                        renamed_data[f"{parsed_tuple[0]}_{parsed_tuple[1]}"] = v
                        continue
                except (SyntaxError, ValueError):
                    pass
            renamed_data[k] = v
        self.vocab = renamed_data

    def count_tokens(self):
        self.token_counts = Counter(self.text)

    def mute(self):
        self._progress_bar = iter

    def unmute(self):
        self._progress_bar = tqdm

    def byte_pair_counts(self, words, count):
        bp_counts = Counter()
        words = words.split(' ')
        for ngram in list(combinations(words, 2)):
            bp_counts[ngram] += count
        yield bp_counts

    def counter_update(self, counter, max_key):
        new_counter = Counter()
        for key, value in counter.items():
            parts = key.split()
            if all(k in parts for k in max_key):
                parts = [p for p in parts if p not in max_key]
                parts.append('_'.join(max_key))
                new_key = ' '.join(parts)
                new_counter[new_key] += value
            else:
                new_counter[key] = value
        return new_counter

    def find_max_frequency_pair(self, lst):
        max_freq = -1
        max_key = None
        max_pair = None
        for pair in lst:
            key = f"{pair[0]}_{pair[1]}"
            if key in self.vocab:
                freq = self.vocab[key]
                if freq > max_freq:
                    max_freq = freq
                    max_key = key
                    max_pair = pair
        return max_key, max_freq, max_pair

    def tokenizer(self, token_line):
        token_lines = []
        for line in tqdm(token_line):
            line = line.split('#')
            lines = []
            for visit in line:
                visit = visit.split(' ')
                while True:
                    combi_visit = list(combinations(visit, 2))
                    max_key, max_freq, max_pair = self.find_max_frequency_pair(combi_visit)
                    if max_key is not None:
                        visit.remove(max_pair[0])
                        visit.remove(max_pair[1])
                        visit.append(max_key)
                    else:
                        break
                lines.append(" ".join(visit))
            token_lines.append("#".join(lines))
        return token_lines

    def train(self, texts, vocab_size):
        self.text = [text for text in texts if ' ' in text]
        self.vocab_size = vocab_size
        self.count_tokens()
        token_counts = self.token_counts
        for i in self._progress_bar(range(500)):
            token_counts = Counter(dict(token_counts.most_common(self.top_n)))
            total_bp_counts = Counter()
            for key, count in tqdm(token_counts.items(), total=len(token_counts)):
                for bp_count in self.byte_pair_counts(key, count):
                    total_bp_counts.update(bp_count)
            max_key, max_value = max(total_bp_counts.items(), key=lambda x: x[1])
            print(max_key, max_value)
            self.vocab[max_key] = max_value
            token_counts = self.counter_update(token_counts, max_key)
            if (i + 1) % 100 == 0:
                with open(VOCAB_OUT_PATH, 'w') as f:
                    json.dump({str(k): v for k, v in self.vocab.items()}, f)
        with open(COUNTER_OUT_PATH, 'w') as f:
            json.dump(token_counts, f)
        with open(VOCAB_OUT_PATH, 'w') as f:
            json.dump({str(k): v for k, v in self.vocab.items()}, f)

    def count_text(self, text):
        os.makedirs(RESULT_DIR, exist_ok=True)
        BPE_df = pd.DataFrame(columns=["concept_id", "token_sum", "visit_count"])
        BPE_text = self.tokenizer(text)
        for line in tqdm(BPE_text):
            visits = line.split('#')
            visit_list = [len(visit.split(' ')) for visit in visits]
            BPE_df.loc[len(BPE_df)] = [visit_list, sum(visit_list), len(visit_list)]
        BPE_df.to_csv(os.path.join(RESULT_DIR, 'BPE_visit_count.csv'), index=False)

    def count_token(self, text):
        BPE_text = self.tokenizer(text)
        token_counts = Counter()
        for line in tqdm(BPE_text):
            visits = line.split('#')
            for visit in visits:
                for token in visit.split(' '):
                    token_counts[token] += 1
        with open(TEST_OUT_PATH, 'w') as f:
            json.dump(token_counts, f)


if __name__ == '__main__':
    with open(TEXT_PATH, 'r') as file:
        text = file.read()
    result = re.split(r'[\n#]', text)

    a = Tokenizer()
    # a.unmute(); a.train(result, 1000)
    a.load_vocab(VOCAB_PATH)
    lines = text.split('\n')
    # a.count_text(lines)
    a.count_token(lines)
