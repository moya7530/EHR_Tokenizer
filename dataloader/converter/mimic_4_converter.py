import os
import sys
sys.path.append(os.getcwd())

import json
from itertools import combinations, chain, groupby
import pandas as pd
import numpy as np
import dateutil.parser
from glob import glob
from dataloader.converter.utils import str2date, ensure_list, unique_list, id_check, date_to_day_of_year, Kmi_code_vocab, interval

class MIMIC_4_Converter:
    def __init__(self, ehr_tokenizer=False, cehrbert_mode=False, bpe_tokenizer=False):
        assert not (ehr_tokenizer and bpe_tokenizer), \
            "ehr_tokenizer and bpe_tokenizer are mutually exclusive"
        self.visit_date = pd.Series(dtype='int64')
        self.vocab = pd.Series(dtype='int64')
        self.normalize_vocab = pd.read_pickle('./dataloader/vocab/mimic4_normalized_vocab.pkl')
        self.kmi_vocab = Kmi_code_vocab
        self.ehr_tokenizer = ehr_tokenizer
        self.bpe_tokenizer = bpe_tokenizer
        self.cehrbert_mode = cehrbert_mode
        self.sorted_merges = {}   # populated in load() when bpe_tokenizer=True
        self._vocab_index_set = set()
        self.domain_dict = {
            'patients': 0,
            'gender': 0,
            'admissions': 2,
            'diagnoses_icd': 1,
            'chartevents': 4,
            'labevents': 4,
            'emar': 3,
            'prescriptions': 3,
            'pharmacy': 3,
            'ingredientevents': 3,
            'inputevents': 7,
            'datetimeevents': 7,
            'outputevents': 7,
            'omr': 4,
            'microbiologyevents': 7,
            'transfers': 2,
            'procedureevents': 6,
            'procedures_icd': 6,
            'services': 7,
            'discharge':2} ## 0: Demo, 1 : Condition, 2: visit_occurence, 3: Drug, 4: Measurement, 5: Observation, 6: Procedure, 7: others
        
    def find_max_frequency_pair(self, lst, vocab):
        max_freq = -1  
        max_key = None  
        max_pair  = None
        for pair in lst:
            key = f"{int(pair[0])}_{int(pair[1])}" 
            if key in vocab:  
                freq = vocab[key]  
                if freq > max_freq:  
                    max_freq = freq
                    max_key = key  
                    max_pair = pair
        if max_key is not None:
            return self.vocab[max_key], max_freq, max_pair
        return None, max_freq, max_pair
    
    def EHR_Tokenizer(self, vdata):
        new_rows = []
        has_value = 'Value' in vdata.columns

        for group_id, group_df in vdata.groupby('group_order'):
            domain_id = group_df['Domain'].iat[0]
            filename = group_df['FileName'].iat[0]
            time_val = group_df['Time'].iat[0]
            visit_date = group_df['visit_date'].iat[0]

            current_concept = group_df['Item'].tolist()
            if has_value:
                current_value = group_df['Value'].tolist()
            
            while len(current_concept) >= 2:
                unique_pairs = list(set(combinations(current_concept, 2)))
                if self.vocab_dict[domain_id] is None:
                    break
                max_key, max_freq, max_pair = self.find_max_frequency_pair(unique_pairs, self.vocab_dict[domain_id])
                
                
                if max_key is None:
                    break
                    
                try:
                    index1 = current_concept.index(max_pair[0])
                    if max_pair[0] == max_pair[1]:
                        index2 = current_concept.index(max_pair[1], index1 + 1)
                    else:
                        index2 = current_concept.index(max_pair[1])
                except ValueError:
                    break 

                idx_high, idx_low = max(index1, index2), min(index1, index2)

                current_concept.append(max_key)
                del current_concept[idx_high]
                del current_concept[idx_low]

                if has_value:
                    merged_value = current_value[idx_high] + current_value[idx_low]
                    current_value.append(merged_value)
                    del current_value[idx_high]
                    del current_value[idx_low]

            for i, concept in enumerate(current_concept):
                row = {
                    'FileName': filename,
                    'Time': time_val,
                    'Item': concept,
                    'group_order': group_id,
                    'Domain': domain_id,
                    'visit_date': visit_date
                }
                if has_value:
                    row['Value'] = current_value[i]
                new_rows.append(row)
                if domain_id == 2:
                    row['Text'] = group_df['Text'].iloc[i]
            if len(new_rows) > 512:
                break 

        vdata = pd.DataFrame(new_rows)
        return vdata

    def BPE_Tokenizer(self, vdata):
        """
        Apply BPE adjacent merges per (Domain, visit_date) group, preserving
        acquisition order. Operates in integer-ID space (same as EHR_Tokenizer).
        """
        new_rows = []
        has_value = 'Value' in vdata.columns

        vocab_set = self._vocab_index_set

        for group_id, group_df in vdata.groupby('group_order'):
            domain_id  = group_df['Domain'].iat[0]
            filename   = group_df['FileName'].iat[0]
            time_val   = group_df['Time'].iat[0]
            visit_date = group_df['visit_date'].iat[0]

            raw_items = group_df['Item'].tolist()
            current_concept = [int(x) for x in raw_items]
            current_value = group_df['Value'].tolist() if has_value else None

            merges = self.sorted_merges.get(domain_id) or []
            for merged_token, _freq in merges:
                if merged_token not in vocab_set:
                    continue
                parts = merged_token.split('_', 1)
                if len(parts) != 2:
                    continue
                # parts[0] cannot contain '_' (split('_', 1) guarantees that).
                # parts[1] may be a compound key like '200_300' that was created by an
                # earlier (higher-freq) merge and has an entry in self.vocab.
                try:
                    left_id = int(parts[0])
                except ValueError:
                    continue
                if parts[1].isdigit():
                    right_id = int(parts[1])
                else:
                    right_vid = self.vocab.get(parts[1])
                    if right_vid is None:
                        continue
                    right_id = int(right_vid)
                merged_id = int(self.vocab[merged_token])

                i = 0
                new_concept = []
                new_value = [] if has_value else None
                while i < len(current_concept):
                    if (i < len(current_concept) - 1
                            and current_concept[i] == left_id
                            and current_concept[i + 1] == right_id):
                        new_concept.append(merged_id)
                        if has_value:
                            v_l = 0 if pd.isna(current_value[i]) else current_value[i]
                            v_r = 0 if pd.isna(current_value[i + 1]) else current_value[i + 1]
                            new_value.append(v_l + v_r)
                        i += 2
                    else:
                        new_concept.append(current_concept[i])
                        if has_value:
                            new_value.append(current_value[i])
                        i += 1
                current_concept = new_concept
                if has_value:
                    current_value = new_value

            for i, concept in enumerate(current_concept):
                row = {
                    'FileName':   filename,
                    'Time':       time_val,
                    'Item':       concept,
                    'group_order': group_id,
                    'Domain':     domain_id,
                    'visit_date': visit_date,
                }
                if has_value:
                    row['Value'] = current_value[i]
                if domain_id == 2 and 'Text' in group_df.columns:
                    row['Text'] = group_df['Text'].iloc[min(i, len(group_df) - 1)]
                new_rows.append(row)

            if len(new_rows) > 512:
                break

        return pd.DataFrame(new_rows)

    def load(self, directory):
        if self.ehr_tokenizer:
            # 추후 추가 예정
            vocab_path = os.path.join(directory, 'mimic4_EHR_vocab.pkl')
            assert os.path.isfile(vocab_path), f"File not found: {vocab_path}"
            self.vocab = pd.read_pickle(vocab_path)
            
            base_vocab_dir = os.path.join(directory, 'mimic_iv_EHR_vocab')
            
            def load_json(fname):
                with open(os.path.join(base_vocab_dir, fname), 'r') as f:
                    return json.load(f)

            self.condition_vocab = load_json('condition_vocab.json')
            self.drug_vocab = load_json('Drug_vocab.json')
            self.measurement_vocab = load_json('Measurement_vocab.json')
            self.other_vocab = load_json('others_vocab.json')
            self.procedure_vocab = load_json('Procedure_vocab.json')
            self.visit_occurrence = load_json('visit_occurrence_vocab.json')
            self.vocab_dict = {
                1: None,
                3: self.drug_vocab,
                4: self.measurement_vocab,
                7: self.other_vocab,
                6: self.procedure_vocab,
                2: None
            }


        elif self.bpe_tokenizer:
            vocab_path = os.path.join(directory, 'mimic4_BPE_vocab.pkl')
            assert os.path.isfile(vocab_path), f"File not found: {vocab_path}"
            self.vocab = pd.read_pickle(vocab_path)

            base_vocab_dir = os.path.join(directory, 'mimic_iv_BPE_vocab')

            def load_json(fname):
                with open(os.path.join(base_vocab_dir, fname), 'r') as f:
                    return json.load(f)

            self.condition_vocab   = load_json('condition_vocab.json')
            self.drug_vocab        = load_json('Drug_vocab.json')
            self.measurement_vocab = load_json('Measurement_vocab.json')
            self.other_vocab       = load_json('others_vocab.json')
            self.procedure_vocab   = load_json('Procedure_vocab.json')
            self.visit_occurrence  = load_json('visit_occurrence_vocab.json')
            self.vocab_dict = {
                1: self.condition_vocab,
                2: self.visit_occurrence,
                3: self.drug_vocab,
                4: self.measurement_vocab,
                6: self.procedure_vocab,
                7: self.other_vocab,
            }
            self.sorted_merges = {
                dom: sorted(rules.items(), key=lambda x: -x[1])
                for dom, rules in self.vocab_dict.items() if rules is not None
            }
            # Materialize vocab index as a set once for O(1) membership checks in BPE_Tokenizer
            self._vocab_index_set = set(self.vocab.index)

        else:
            vocab_path = os.path.join(directory, 'mimic4_vocab.pkl')
            assert os.path.isfile(vocab_path), f"File not found: {vocab_path}"
            self.vocab = pd.read_pickle(vocab_path)
            
        return self
    
    def safe_convert(x):
        try:
            return str(int(float(x)))
        except (ValueError, TypeError):
            return str(x)
        
    def normalize(self, value, concept_id):
        if pd.isna(value):
            return np.nan
        
        row = self.normalize_vocab[self.normalize_vocab['ID']==concept_id]
        if row.empty:
            return np.nan
        try:
            value = float(value)
        except:
            return np.nan
        row = row.iloc[0]
        mean = row['Mean']
        std = row['Std']
        if std != 0:
            value = (value-mean)/std 
        else :
            value = value-mean
        value = np.clip(value, -5, 5)
        return value
    
    def interval_token(self, inp):
        records = inp.to_dict('records')
        n = len(records)
        new_rows = []
        visit_start_check = False
        
        for i in range(n):
            current_row = records[i]
            curr_text = current_row.get('Text')
            
            next_text = records[i + 1].get('Text') if i + 1 < n else None
            prev_text = records[i - 1].get('Text') if i - 1 >= 0 else None
            
            if curr_text == 'eventtype: discharge' and next_text == 'eventtype: admit':
                new_rows.append(current_row.copy())
                continue
                
            if curr_text == 'eventtype: admit' and prev_text == 'eventtype: discharge':
                new_rows.append(current_row.copy())
                continue
                
            if curr_text == 'eventtype: admit':
                if visit_start_check:
                    visit_end_row = current_row.copy()
                    visit_end_row['Item'] = self.vocab['VE']
                    visit_end_row['Text'] = 'Visit_End'
                    
                    visit_interval_row = current_row.copy()
                    visit_interval_row['Item'] = interval(records[i - 1]['Time'], current_row['Time'], self.vocab)
                    visit_interval_row['Text'] = 'Interval_from_Previous_Visit'
                    
                    new_rows.extend([visit_end_row, visit_interval_row])
                else:
                    visit_start_check = True
                    
                visit_start_row = current_row.copy()
                visit_start_row['Item'] = self.vocab['VS']
                visit_start_row['Text'] = 'Visit_Start'
                new_rows.append(visit_start_row)
                
            new_rows.append(current_row.copy())
            
            if curr_text == 'eventtype: discharge':
                visit_end_row = current_row.copy()
                visit_end_row['Item'] = self.vocab['VE']
                visit_end_row['Text'] = 'Visit_End'
                new_rows.append(visit_end_row)
                
                if i < n - 1:
                    next_row = records[i + 1]
                    interval_row = current_row.copy()
                    interval_row['Item'] = interval(current_row['Time'], next_row['Time'], self.vocab)
                    interval_row['Text'] = 'Interval_to_Next_Visit'        
                    
                    visit_start_row = current_row.copy()
                    visit_start_row['Item'] = self.vocab['VS']
                    visit_start_row['Text'] = 'Visit_Start'
                                
                    new_rows.extend([interval_row, visit_start_row])

        # 2. 리스트를 한 번에 DataFrame으로 변환
        new_transfer = pd.DataFrame(new_rows)
        return new_transfer            
        
            

    def __call__(self, inp: pd.DataFrame):
        vdata = inp.iloc[0:].copy()
        #vdata['Item'].iloc[0] = self.vocab[vdata['Item'].iloc[0]]
        try:
            vdata.at[vdata.index[0], 'Item'] = self.vocab[vdata['Item'].iloc[0]]
        except :
            pass
        
        ## diagnoses_icd 우선순위 정렬
        priority_map = {'diagnoses_icd': 1,'discharge': 2,'transfers': 2}
        vdata['Time'] = vdata['Time'].ffill()
        vdata['temp_priority'] = vdata['FileName'].map(priority_map).fillna(0)
        vdata = vdata.sort_values(
            by=['age', 'date', 'temp_priority'], 
            ascending=[True, True, True]
        ).reset_index(drop=True)
        vdata = vdata.drop(columns=['temp_priority'])

        ## None 값 제거
        vdata = vdata[vdata['Item'].notna()].reset_index(drop=True)

        ## Normalize
        vdata['Value'] = vdata.apply(lambda x: self.normalize(x['Value'],x['Item']) if x['Value'] is not None else None, axis=1)
        vdata['visit_date'] = vdata.apply(lambda x: 365 * x['age'] +x['date'], axis=1)
        vdata['Domain'] = vdata['FileName'].map(self.domain_dict).fillna(8).astype(int)

        ## duplicated visit_date
        vdata['Value'] = vdata.groupby(['visit_date', 'Item'])['Value'].transform('mean')
        vdata = vdata.drop_duplicates(subset=['visit_date', 'Item'], keep='first').reset_index(drop=True)

        ## EHR Tokenizer
        if self.ehr_tokenizer:
            vdata['group_order'] = vdata.groupby(['Domain', 'visit_date'], sort=False).ngroup()
            vdata = self.EHR_Tokenizer(vdata)
        elif self.bpe_tokenizer:
            vdata['group_order'] = vdata.groupby(['Domain', 'visit_date'], sort=False).ngroup()
            vdata = self.BPE_Tokenizer(vdata)


        ## sort by vocab index
        vdata['group_order'] = vdata.groupby(['FileName', 'Time'], sort=False).ngroup()
        vdata = vdata.sort_values(by=['group_order', 'Item']).drop(columns='group_order')
        vdata = vdata.reset_index(drop=True)
        
        ## cehrbert_mode visit interval
        if self.cehrbert_mode:
            vdata = self.interval_token(vdata)
            ## dedoder_special token 
            SOS_token = vdata.iloc[0].copy()
            SOS_token['Item'] = self.vocab['SOS']
            SOS_token['Text'] = 'Start_of_Sequence'
            EOS_token = vdata.iloc[-1].copy()
            EOS_token['Item'] = self.vocab['EOS']
            EOS_token['Text'] = 'End_of_Sequence'
            vdata = pd.concat([pd.DataFrame([SOS_token]), vdata, pd.DataFrame([EOS_token])], ignore_index=True)    
        if 'Text' in vdata.columns:
            vdata = vdata.drop(columns=['Text'])
        
        return vdata

if __name__ == '__main__':
    from glob import glob
    # 1. 일반 Converter 모드
    print("--- Normal Mode ---")
    converter = MIMIC_4_Converter(ehr_tokenizer=False)
    converter.load('dataloader/vocab') 
    
    # 2. EHR Tokenizer 모드
    print("--- EHR Tokenizer Mode ---")
    ehr_converter = MIMIC_4_Converter(ehr_tokenizer=True)
    ehr_converter.load('dataloader/vocab')
    
    #result = converter(pd.read_pickle('./10000032.pkl'))
    
    path = glob('./data/mimic_4/Sample/pkl/*.pkl')
    
    for p in path[:30]:
        #print(f"Processing file: {p}")
        df = pd.read_pickle(p)
        
        # 일반 Converter 적용
        # result = converter(df)
        # print("Normal Converter Result:", result)
        
        # EHR Tokenizer 적용
        ehr_result = ehr_converter(df)
        #print("EHR Tokenizer Result:", ehr_result)
        
