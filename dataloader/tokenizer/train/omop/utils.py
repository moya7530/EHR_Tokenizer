"""
Legacy OMOP-CDM helper utilities: concept-id translation and a vocab frequency
bar plot (base concepts vs merge tokens).

Requires KUMC OMOP CDM artifacts not distributed with this repo. Paths are
repo-root-relative placeholders under ``./data/omop/``.
"""
import os
import json
import ast
import pandas as pd
import matplotlib.pyplot as plt

FREQUENCY_PATH = './data/omop/frequency.pkl'
VOCAB_JSON = './data/omop/vocab.json'
PLOT_PNG = './data/omop/png/vocab_plot.png'


def translate(pid):
    vocab = pd.read_pickle(FREQUENCY_PATH).to_dict()
    for key, value in vocab.items():
        if value == pid:
            return key


def text2conceptid(text):
    text = text.split('_')
    for i in range(len(text)):
        text[i] = int(text[i])
        print(f'{text[i]} : {translate(text[i])}')
    return text


def plot_data():
    with open(VOCAB_JSON, 'r') as f:
        vocab = json.load(f)
    vocab = {key: value for key, value in vocab.items() if value >= 2000}
    renamed_data = {}
    for k, v in vocab.items():
        if isinstance(k, str) and k.startswith("(") and k.endswith(")"):
            try:
                parsed_tuple = ast.literal_eval(k)
                if isinstance(parsed_tuple, tuple) and len(parsed_tuple) == 2:
                    renamed_data[f"{parsed_tuple[0]}_{parsed_tuple[1]}"] = v
                    continue
            except (SyntaxError, ValueError):
                pass
        renamed_data[k] = v

    data = renamed_data
    sorted_items = sorted(data.items(), key=lambda item: item[1], reverse=True)
    keys, values = zip(*sorted_items)

    colors = ['blue' if '_' in key else 'orange' for key in keys]
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(keys)), values, color=colors)
    plt.xticks([])
    plt.ylim(0, 100000)
    plt.ylabel("Value")
    plt.title("Dictionary Values by Key Type")

    os.makedirs(os.path.dirname(PLOT_PNG), exist_ok=True)
    plt.savefig(PLOT_PNG)


if __name__ == '__main__':
    plot_data()
