"""
Legacy OMOP-CDM vocab filter: load a concept-count JSON and keep concepts whose
count is >= 2000 (sorted by frequency).

Requires KUMC OMOP CDM artifacts not distributed with this repo.
"""
import json
import pandas as pd

VOCAB_JSON = './data/omop/test.json'

if __name__ == '__main__':
    with open(VOCAB_JSON, "r", encoding="utf-8") as file:
        vocab = json.loads(file.read())

    vocab = pd.DataFrame(vocab.items(), columns=['concept_id', 'count'])
    df = vocab[vocab['count'] >= 2000].sort_values(by='count', ascending=False)
    print(df)
