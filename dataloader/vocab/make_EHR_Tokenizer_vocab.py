import pandas as pd
import json
import os

# vocab = pd.read_pickle('./dataloader/vocab/mimic4_vocab.pkl')

# base_vocab_dir = './dataloader/vocab/mimic_iv_EHR_vocab'

# def load_json(fname):
#             with open(os.path.join(base_vocab_dir, fname), 'r') as f:
#                 return json.load(f)

# condition_vocab = load_json('condition_vocab.json')
# drug_vocab = load_json('Drug_vocab.json')
# measurement_vocab = load_json('Measurement_vocab.json')
# other_vocab = load_json('others_vocab.json')
# procedure_vocab = load_json('Procedure_vocab.json')
# visit_occurrence = load_json('visit_occurrence_vocab.json')

# def append_new_keys(existing_s, keys):
#     start_val = existing_s.max() + 1
#     new_series = pd.Series(range(start_val, start_val + len(keys)), index=keys)
#     return pd.concat([existing_s, new_series])

# for vocab_dict in [condition_vocab, drug_vocab, measurement_vocab, other_vocab, procedure_vocab, visit_occurrence]:
#     print('Current vocab size:', len(list(vocab_dict.keys())))
#     vocab = append_new_keys(vocab, list(vocab_dict.keys()))


# vocab.to_pickle('./dataloader/vocab/mimic4_EHR_vocab.pkl')
# print('Updated vocab size:', len(vocab))



cherbert_vocab = pd.read_pickle('./dataloader/vocab/cherbert_vocab_with_special_tokens.pkl')
ehr_vocab = pd.read_pickle('./dataloader/vocab/mimic4_EHR_vocab.pkl')
new_s = pd.Series(ehr_vocab.index, index=ehr_vocab.values)

admit_list = [8643.0, 8644.0, 8645, 8646.0, 8647.0, 8648.0, 8649.0, 8650.0, 8651.0, 8652.0, 8653.0, 8654.0, 8655.0, 
              8656.0, 8657.0, 8658.0, 8659.0, 8660.0, 8661.0, 8662.0, 8663.0, 8664.0, 8665.0, 8666.0, 8667.0, 8668.0, 
              8669.0, 8670.0, 8671.0, 8672.0, 8673.0, 8674.0, 8675.0, 8676.0, 8677.0, 8678.0, 8679.0, 8680.0, 8681.0, 
              8682.0, 8683.0, 8684.0, 8685.0, 8686.0]

for i in admit_list:
    print(f"Admit {i}: EHR vocab idx = {new_s[int(i)]}")