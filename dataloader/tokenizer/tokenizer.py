import os
import sys
sys.path.append(os.getcwd())

import pickle
import torch
import numpy as np
import pandas as pd
import random
import time
from sklearn.feature_extraction.text import TfidfVectorizer

from dataloader.converter.converter import Converter
from dataloader.converter.cehrbert_converter import cehrbert_Converter
from dataloader.converter.mimic_4_converter import MIMIC_4_Converter
from dataloader.tokenizer.utils import pad, value_mask, range_set, interval 
from dataloader.tokenizer.tf_idf import tf_idf_extract_keywords

class Tokenizer():
    def __init__(self, vocab_path, max_len=512, kmi=False, value_predict=False,
                 prompt=False, generate=False, generate_ratio=0.5,
                 mode='standard', use_EHR_tokenizer=False, use_BPE_tokenizer=False,
                 add_vs_ve=True, apply_random_mask=True):
        """
        Args:
            mode (str): 'standard' (기존 tokenizer/EHR_tokenizer) 또는 'cehrbert' (CehrBERT 계열) , 'mimiciv' (MIMIC-IV 전용)
            use_EHR_tokenizer (bool): True일 경우 EHR_Converter 사용, False면 기본 Converter 사용
            use_BPE_tokenizer (bool): True일 경우 BPE Converter 사용 (mimiciv 모드에서만)
            add_vs_ve (bool): CehrBERT 모드에서 VS, VE 토큰 추가 여부
        """
        assert not (use_EHR_tokenizer and use_BPE_tokenizer), \
            "use_EHR_tokenizer and use_BPE_tokenizer are mutually exclusive"
        self.vocab_path = vocab_path
        self.max_len = max_len
        self.kmi = kmi
        self.value_predict = value_predict
        self.prompt = prompt
        self.generate = generate
        self.generate_ratio = generate_ratio

        self.mode = mode
        self.use_EHR_tokenizer = use_EHR_tokenizer
        self.use_BPE_tokenizer = use_BPE_tokenizer
        self.add_vs_ve = add_vs_ve
        self.apply_random_mask = apply_random_mask

        if self.mode == 'cehr_bert':
            self.converter = cehrbert_Converter().load(vocab_path)
            if use_EHR_tokenizer:
                pass 
        elif self.mode == 'mimiciv':
            if self.use_EHR_tokenizer:
                self.converter = MIMIC_4_Converter(ehr_tokenizer=True).load(vocab_path)
            elif self.use_BPE_tokenizer:
                self.converter = MIMIC_4_Converter(bpe_tokenizer=True).load(vocab_path)
            else:
                self.converter = MIMIC_4_Converter().load(vocab_path)
        elif self.mode == 'mimiciv_cehrbert':
            if self.use_EHR_tokenizer:
                self.converter = MIMIC_4_Converter(ehr_tokenizer=True, cehrbert_mode=True).load(vocab_path)
            else:
                self.converter = MIMIC_4_Converter(cehrbert_mode=True).load(vocab_path)
        else:
            # Standard Mode
            if self.use_EHR_tokenizer:
                self.converter = Converter(kmi=kmi,ehr_tokenizer=True).load(vocab_path)
            else:
                self.converter = Converter(kmi=kmi).load(vocab_path)

        self.visit_type_dic = {
            0: 0, 9202: 2, 9203: 2, 9201: 1, 32693: 2, 
            262: 1, 38004217: 2, 8883: 2, 32037: 1
        }
        self.vectorizer = TfidfVectorizer()
        if prompt:
            self.tf_idf_matrix_load()

    def tf_idf_matrix_load(self):
        pass

    def random_mask(self, tokens, converter=None, mask_prob=0.15):
        if converter is None: converter = self.converter
        label = []
        output_token = []
        for token in tokens:
            prob = random.random()
            if prob < mask_prob:
                prob /= mask_prob
                if prob < 0.8:
                    output_token.append(converter.vocab["MASK"])
                elif prob < 0.9:
                    output_token.append(converter.vocab.sample(1).iloc[0])
                else:
                    output_token.append(token)
                label.append(token)
            else:
                label.append(-1)
                output_token.append(token)
        return output_token, label

    def _extract_visit_concepts(self, visit, date):
        visit_token = (visit['condition'] + visit['measurement'] + visit['device'] + 
                       visit['observation'] + visit['procedure'] + visit['drug'])
        
        domain_token = ([2] * len(visit['condition']) + [3] * len(visit['measurement']) + 
                        [4] * len(visit['device']) + [5] * len(visit['observation']) + 
                        [6] * len(visit['procedure']) + [7] * len(visit['drug']))
        
        date_token = (date['condition'] + date['measurement'] + date['device'] + 
                      date['observation'] + date['procedure'] + date['drug'])
        
        meas_vals = [-1 if np.isnan(x) else x for x in visit.get('measurement_value', [])]
        meas_masks = [0 if np.isnan(x) else 1 for x in visit.get('measurement_value', [])]
        
        if self.mode == 'standard':
            default_val = -np.inf
            val_mapper = lambda x: -np.inf if np.isnan(x) else x
        else:
            default_val = -1
            val_mapper = lambda x: -1 if np.isnan(x) else x
            meas_vals = [val_mapper(x) for x in visit.get('measurement_value', [])]

        value = ([default_val]*len(visit['condition']) + meas_vals + 
                 [default_val]*(len(visit['device']) + len(visit['observation']) + 
                                len(visit['procedure']) + len(visit['drug'])))
        
        value_masked = ([0]*len(visit['condition']) + meas_masks + 
                        [0]*(len(visit['device']) + len(visit['observation']) + 
                             len(visit['procedure']) + len(visit['drug'])))

        age = [visit.get('age', 0)] * len(visit_token)
        real_date = [visit.get('date', 0)] * len(visit_token)

        sorted_zip = sorted(zip(date_token, visit_token, domain_token, value, value_masked, age, real_date))
        if not sorted_zip:
            return [], [], [], [], [], [], []
            
        date_t, visit_t, domain_t, val_t, mask_t, age_t, real_d_t = zip(*sorted_zip)
        
        return list(visit_t), list(date_t), list(domain_t), list(val_t), list(mask_t), list(age_t), list(real_d_t)


    def __call__(self, df, label=None):
        df = self.converter(df) 
        if self.mode == 'standard':
            return self._process_standard(df, label)
        elif self.mode == 'cehrbert':
            return self._process_cehrbert(df, label)
        elif self.mode == 'mimiciv':
            return self._process_mimiciv(df, label)
        elif self.mode == 'mimiciv_cehrbert':
            return self._process_mimiciv_cehrbert(df, label)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _process_standard(self, df, label=None):
        tokens = [self.converter.vocab['CLS']] + df['person']
        visits = df['visits']
        visit_dates = df['visit_dates']

        domain = [0] * len(tokens)
        visit_date_seq = [0] * len(tokens)
        values = [-np.inf] * len(tokens)
        value_masks = [0] * len(tokens)

        for i, (visit, date) in enumerate(zip(visits, visit_dates)):
            v_t, d_t, dom_t, val_t, msk_t, _, _ = self._extract_visit_concepts(visit, date)
            tokens += [self.converter.vocab[visit['visit_occurence_type'][0]]] + v_t
            domain += [0] + dom_t
            values += [-np.inf] + val_t
            value_masks += [0] + msk_t
            visit_date_seq += visit['visit_occurence'] + d_t

        if self.value_predict:
            values[-1] = -np.inf
            value_masks[-1] = 2
        
        visit_date_seq = list(map(range_set, visit_date_seq))

        # Masking & Padding
        mask = np.ones(self.max_len)
        mask[min(self.max_len, len(tokens)):] = 0
        input_ids = pad(tokens, symbol=self.converter.vocab['PAD'])
        
        masked_tokens, final_label = None, None
        value_label = None

        if label is None and self.apply_random_mask:
            masked_tokens, final_label = self.random_mask(tokens, converter=self.converter)
            values, value_masks, value_label = value_mask(values, value_masks)
            
            input_ids = pad(masked_tokens, symbol=self.converter.vocab['PAD'])
            final_label = pad(final_label, symbol=-1)
            value_label = pad(value_label, symbol=0)
        elif label is None:
            # 디코더 계열은 random mask 없이 원본 토큰 사용
            final_label = pad(tokens.copy(), symbol=-1)
        else:
            # Label이 제공된 경우 (Generation 등)
            final_label = label

        tokens = pad(tokens, symbol=self.converter.vocab['PAD'])
        domain, value_masks, visit_date_seq = pad(domain, value_masks, visit_date_seq, symbol=0)
        values = pad(values, symbol=-np.inf)

        data = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            'visit_date': torch.tensor(visit_date_seq, dtype=torch.long),
            "labels": torch.tensor(final_label, dtype=torch.long),
            "original_token": torch.tensor(tokens, dtype=torch.long),
            "concept_values": torch.tensor(values, dtype=torch.float),
            "concept_value_masks": torch.tensor(value_masks, dtype=torch.float),
            "domain": torch.tensor(domain, dtype=torch.long)
        }

        if value_label is not None:
            data["value_labels"] = torch.tensor(value_label, dtype=torch.float)
            
        return data

    def _process_cehrbert(self, df, label=None):
        """
        기존 cehrbert_tokenizer 및 decoder용 로직 통합
        - add_vs_ve 옵션 처리
        - generate 옵션 처리
        """
        visits = df['visits']
        visit_dates = df['visit_dates']
        
        tokens, domain, visit_seg, visit_orders = [], [], [], []
        values, value_masks, visit_concept = [], [], []
        ages, dates = [], []
        
        # Init with 0/Empty (loop logic handles appends)
        # Note: CehrBERT logic starts clean, no CLS usually (handled by VS or manually added)
        
        for i, (visit, date) in enumerate(zip(visits, visit_dates)):
            v_t, _, dom_t, val_t, msk_t, age_t, real_d_t = self._extract_visit_concepts(visit, date)
            
            # Prepare special tokens based on option
            vs_token = [self.converter.vocab['VS']] if self.add_vs_ve else []
            ve_token = [self.converter.vocab['VE']] if self.add_vs_ve else []
            
            # Interval Token (except for first visit)
            interval_token = []
            if i > 0:
                interval_token = [interval(visits[i-1]['visit_occurence'], visit['visit_occurence'], self.converter)]

            # Construct sequence components for this visit
            current_tokens = interval_token + vs_token + v_t + ve_token
            
            # Calculate lengths for padding other features
            seg_len = len(current_tokens)
            
            # Append to main lists
            tokens += current_tokens
            
            # Domains: 0 for special/interval, specific for concepts
            # VS/VE/Interval are domain 0
            pad_len_front = len(interval_token) + len(vs_token)
            pad_len_back = len(ve_token)
            domain += [0]*pad_len_front + dom_t + [0]*pad_len_back
            
            ages += [0]*pad_len_front + age_t + [0]*pad_len_back
            dates += [0]*pad_len_front + real_d_t + [0]*pad_len_back
            values += [-1]*pad_len_front + val_t + [-1]*pad_len_back
            value_masks += [0]*pad_len_front + msk_t + [0]*pad_len_back
            
            # Visit Orders & Concepts
            visit_orders += [i] * seg_len
            
            # Visit Type (Concept) - 0 for Interval, Type for VS/Concepts/VE
            v_type = self.visit_type_dic[visit['visit_occurence_type'][0]]
            # Interval is type 0
            visit_concept += [0]*len(interval_token) + [v_type]*(len(vs_token) + len(v_t) + len(ve_token))

            # Segments (Odd/Even visits)
            seg_val = 1 if i % 2 != 0 else 2
            # Interval has segment 0
            visit_seg += [0]*len(interval_token) + [seg_val]*(len(vs_token) + len(v_t) + len(ve_token))

        # End of Sequence
        tokens += [self.converter.vocab['EOS']]
        domain += [0]
        ages += [0]
        dates += [0]
        values += [-1]
        value_masks += [0]
        visit_seg += [0]
        visit_orders += [0]
        visit_concept += [0]

        original_tokens = tokens.copy()

        # Generate Option (Decoder Model splitting)
        if self.generate:
            # Fixed split or ratio
            split_index = 20 # or int(len(tokens) * self.generate_ratio)
            # Label becomes the 'future' tokens
            label = tokens[split_index:] 
            
            # Truncate inputs
            tokens = tokens[:split_index]
            domain = domain[:split_index]
            ages = ages[:split_index]
            dates = dates[:split_index]
            values = values[:split_index]
            value_masks = value_masks[:split_index]
            visit_seg = visit_seg[:split_index]
            visit_orders = visit_orders[:split_index]
            # visit_concept logic if needed for output

        # Prompt Option (TF-IDF)
        if self.prompt:
            str_token = [str(t) for t in original_tokens]
            str_token = " ".join(str_token)
            keywords = tf_idf_extract_keywords(str_token, top_n=5, extract_option='poisson')
            keywords = [int(k) for k in keywords]
            
            prefix = [self.converter.vocab['SOP']] + keywords + [self.converter.vocab['EOP']]
            pad_len = len(prefix)
            
            tokens = prefix + tokens
            domain = [0]*pad_len + domain
            ages = [0]*pad_len + ages
            dates = [0]*pad_len + dates
            values = [-1]*pad_len + values
            value_masks = [0]*pad_len + value_masks
            visit_seg = [0]*pad_len + visit_seg
            visit_orders = [0]*pad_len + visit_orders

        # Padding & Masking
        mask = np.ones(self.max_len)
        mask[min(self.max_len, len(tokens)):] = 0
        
        input_ids = pad(tokens, symbol=self.converter.vocab['PAD'])
        
        # Determine Labels
        if label is None and self.apply_random_mask:
            # Pre-training mode: Masking
            masked_tokens, label_ids = self.random_mask(tokens, converter=self.converter)
            masked_tokens = pad(masked_tokens, symbol=self.converter.vocab['PAD'])
            label_ids = pad(label_ids, symbol=-1)
            input_ids = masked_tokens
        elif label is None:
            # 디코더 계열은 random mask 없이 원본 토큰 사용
            label_ids = pad(tokens.copy(), symbol=-1)
        else:
            # Generation/Provided Label mode
            label_ids = pad(label, symbol=-1) # Or whatever padding logic for labels

        # Pad other features
        ages, dates, domain, values, value_masks, visit_orders, visit_seg = pad(
            ages, dates, domain, values, value_masks, visit_orders, visit_seg, symbol=0
        )

        data = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.float if self.generate else torch.long),
            "age_at_index": torch.tensor([ages[0]], dtype=torch.float), # Start age
            "ages": torch.tensor(ages, dtype=torch.long),
            "dates": torch.tensor(dates, dtype=torch.long),
            "visit_concept_orders": torch.tensor(visit_orders, dtype=torch.long),
            "concept_values": torch.tensor(values, dtype=torch.float),
            "concept_value_masks": torch.tensor(value_masks, dtype=torch.float),
            "visit_segments": torch.tensor(visit_seg, dtype=torch.long)
        }
        
        return data


    def _process_mimiciv(self, df, label=None):
        #df = self.converter(df)
        input_ids = df['Item'].tolist()
        domain = df['Domain'].tolist()
        values = df['Value'].tolist()
        visit_date = df['visit_date'].tolist()
        value_masks = [0 if pd.isna(x) else 1 for x in values]
        value_label = None
        masked_tokens = input_ids.copy()
        
        mask = np.ones(self.max_len)
        mask[min(self.max_len, len(input_ids)):] = 0
        
        
        if label is None and self.apply_random_mask:
            masked_tokens, label = self.random_mask(input_ids, converter=self.converter)
            values, value_masks, value_label = value_mask(values, value_masks)
        elif label is None:
            # 디코더 계열은 random mask 없이 원본 토큰 사용
            label = input_ids.copy()
            value_label = values.copy()

        tokens = pad(input_ids.copy(), symbol=self.converter.vocab['PAD'])
        input_ids = pad(masked_tokens, symbol=self.converter.vocab['PAD'])
        label = pad(label, symbol=-1)
        values, value_label = pad(values, value_label, symbol=0)
        domain, value_masks, visit_date = pad(domain, value_masks, visit_date, symbol=0)
            
        
        data = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            'visit_date': torch.clamp(torch.tensor(visit_date, dtype=torch.long), min=0, max=43799),
            "labels": torch.tensor(label, dtype=torch.long),
            "original_token": torch.tensor(tokens, dtype=torch.long),
            "concept_values": torch.tensor(values, dtype=torch.float),
            "concept_value_masks": torch.tensor(value_masks, dtype=torch.float),
            "domain": torch.tensor(domain, dtype=torch.long)
        }

        if value_label is not None:
            data["value_labels"] = torch.tensor(value_label, dtype=torch.float)
            
        return data

    def _process_mimiciv_cehrbert(self, df, label=None):
        """
        MIMIC_4_Converter(cehrbert_mode=True) 출력(DataFrame)을
        cehrbert와 동일한 key 구조의 output으로 변환.
        """
        tokens = df['Item'].tolist()
        domain = df['Domain'].tolist() if 'Domain' in df.columns else [0] * len(tokens)

        raw_values = df['Value'].tolist() if 'Value' in df.columns else [np.nan] * len(tokens)
        values = [-1 if pd.isna(x) else float(x) for x in raw_values]
        value_masks = [0 if pd.isna(x) else 1 for x in raw_values]

        raw_dates = df['visit_date'].tolist() if 'visit_date' in df.columns else [0] * len(tokens)
        dates = [0 if pd.isna(x) else int(x) for x in raw_dates]
        ages = [0] * len(tokens)

        # visit order/segment 추정 (VS를 기준으로 방문 시작)
        vocab = self.converter.vocab
        vs_id = vocab['VS'] if 'VS' in vocab.index else None
        ve_id = vocab['VE'] if 'VE' in vocab.index else None
        special_keys = ['SOS', 'EOS', 'SOP', 'EOP', 'PAD', 'MASK', 'CLS']
        special_ids = {vocab[k] for k in special_keys if k in vocab.index}
        if vs_id is not None:
            special_ids.add(vs_id)
        if ve_id is not None:
            special_ids.add(ve_id)

        visit_orders = []
        visit_seg = []
        current_visit = -1

        for t, d in zip(tokens, domain):
            if vs_id is not None and t == vs_id:
                current_visit += 1

            # VS가 등장하기 전 구간은 0 처리
            order_val = max(current_visit, 0)
            visit_orders.append(order_val)

            # cehrbert 로직과 유사하게 interval/special(domain=0)은 segment 0
            if d == 0 and t not in {vs_id, ve_id}:
                seg_val = 0
            elif t in special_ids and t not in {vs_id, ve_id}:
                seg_val = 0
            else:
                seg_val = 1 if (order_val % 2 != 0) else 2
            visit_seg.append(seg_val)

        original_tokens = tokens.copy()

        # Generate Option (cehrbert와 동일한 분기)
        if self.generate:
            split_index = 20
            label = tokens[split_index:]

            tokens = tokens[:split_index]
            domain = domain[:split_index]
            ages = ages[:split_index]
            dates = dates[:split_index]
            values = values[:split_index]
            value_masks = value_masks[:split_index]
            visit_seg = visit_seg[:split_index]
            visit_orders = visit_orders[:split_index]

        # Prompt Option (cehrbert와 동일한 분기)
        if self.prompt:
            str_token = [str(t) for t in original_tokens]
            str_token = " ".join(str_token)
            keywords = tf_idf_extract_keywords(str_token, top_n=5, extract_option='poisson')
            keywords = [int(k) for k in keywords]

            prefix = [self.converter.vocab['SOP']] + keywords + [self.converter.vocab['EOP']]
            pad_len = len(prefix)

            tokens = prefix + tokens
            domain = [0] * pad_len + domain
            ages = [0] * pad_len + ages
            dates = [0] * pad_len + dates
            values = [-1] * pad_len + values
            value_masks = [0] * pad_len + value_masks
            visit_seg = [0] * pad_len + visit_seg
            visit_orders = [0] * pad_len + visit_orders

        # Padding & Masking
        mask = np.ones(self.max_len)
        mask[min(self.max_len, len(tokens)):] = 0

        input_ids = pad(tokens, symbol=self.converter.vocab['PAD'])

        if label is None and self.apply_random_mask:
            masked_tokens, label_ids = self.random_mask(tokens, converter=self.converter)
            masked_tokens = pad(masked_tokens, symbol=self.converter.vocab['PAD'])
            label_ids = pad(label_ids, symbol=-1)
            input_ids = masked_tokens
        elif label is None:
            # 디코더 계열은 random mask 없이 원본 토큰 사용
            label_ids = pad(tokens.copy(), symbol=-1)
        else:
            label_ids = pad(label, symbol=-1)

        ages, dates, domain, values, value_masks, visit_orders, visit_seg = pad(
            ages, dates, domain, values, value_masks, visit_orders, visit_seg, symbol=0
        )

        data = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.float if self.generate else torch.long),
            "age_at_index": torch.tensor([ages[0]], dtype=torch.float),
            "ages": torch.tensor(ages, dtype=torch.long),
            "dates": torch.clamp(torch.tensor(dates, dtype=torch.long), min=0, max=43799),
            "visit_concept_orders": torch.tensor(visit_orders, dtype=torch.long),
            "concept_values": torch.tensor(values, dtype=torch.float),
            "concept_value_masks": torch.tensor(value_masks, dtype=torch.float),
            "visit_segments": torch.tensor(visit_seg, dtype=torch.long)
        }

        return data




if __name__ == '__main__':
    from glob import glob
    #path = ['./10000032.pkl']

    path = glob('./data/mimic_4/train/*.pkl')
    mimic_tokenizer = Tokenizer(vocab_path='./dataloader/vocab/', mode='mimiciv', use_EHR_tokenizer=True,apply_random_mask=False)
    df = pd.read_pickle(path[0])
    data = mimic_tokenizer(df)
    for p in path[:5]:
        df = pd.read_pickle(p)
        data = mimic_tokenizer(df)
        print(data)

    

