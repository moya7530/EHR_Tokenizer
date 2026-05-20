import os
import sys
sys.path.append(os.getcwd())

import json
from itertools import combinations, chain, groupby
import pandas as pd
import numpy as np
import dateutil.parser
from glob import glob
from dataloader.converter.utils import str2date, ensure_list, unique_list, id_check, date_to_day_of_year, normalize, Kmi_code_vocab

class Converter:
    def __init__(self, kmi=False, ehr_tokenizer=False):
        """
        Args:
            kmi (bool): KMI 코드 필터링 여부
            ehr_tokenizer (bool): True면 EHR_Converter, False면 기본 Converter 동작
        """
        self.visit_date = pd.Series(dtype='int64')
        self.vocab = pd.Series(dtype='int64')
        self.normalize_vocab = pd.read_csv('./dataloader/vocab/normalize_dropna.csv')
        self.kmi = kmi
        self.kmi_vocab = Kmi_code_vocab
        self.ehr_tokenizer = ehr_tokenizer
        
        self.condition_vocab = None
        self.device_vocab = None
        self.drug_vocab = None
        self.measurement_vocab = None
        self.observation_vocab = None
        self.procedure_vocab = None

    def find_max_frequency_pair(self, lst, vocab):
        max_freq = -1  
        max_key = None  
        max_pair  = None
        for pair in lst:
            key = f"{pair[0]}_{pair[1]}" 
            if key in vocab:  
                freq = vocab[key]  
                if freq > max_freq:  
                    max_freq = freq
                    max_key = key  
                    max_pair = pair
        return max_key, max_freq, max_pair
    
    def bpe(self, concept, date, value=None, measurement=False, vocab=None):
        """BPE 알고리즘 차용 함수"""
        if len(concept) == 0:
            if measurement:
                return [], [], []
            return [], []
        
        sorted_list = sorted(zip(concept, date))
        concept, date = zip(*sorted_list)
        
        if measurement:
            sorted_list = groupby(sorted(zip(date, concept, value), key=lambda x: x[0], reverse=True), key=lambda x: x[0])
        else:
            sorted_list = groupby(sorted(zip(date, concept), key=lambda x: x[0], reverse=True), key=lambda x: x[0])
        
        result_concept = []
        result_date = []
        result_values = []

        for date_key, group in sorted_list:
            group = list(group)
            current_date = group[0][0]
            current_concept = [x[1] for x in group]
            
            if measurement:
                current_value = [x[2] for x in group]
            
            while True:
                combi_visit = list(combinations(current_concept, 2))
                max_key, max_freq, max_pair = self.find_max_frequency_pair(combi_visit, vocab)
                
                if max_key is not None:
                    index1 = current_concept.index(max_pair[0])
                    index2 = current_concept.index(max_pair[1])

                    if index1 > index2:
                        index1, index2 = index2, index1

                    current_concept.append(max_key)
                    
                    del current_concept[index2]
                    del current_concept[index1] 

                    if measurement:
                        current_value.append(current_value[index1] + current_value[index2])
                        del current_value[index2]
                        del current_value[index1]
                else:
                    break
            
            expanded_date = [current_date] * len(current_concept)
            result_date.append(expanded_date)
            result_concept.append(current_concept)
            if measurement:
                result_values.append(current_value)
        
        concept = list(chain(*result_concept))
        date = list(chain(*result_date))
        
        if measurement:
            value = list(chain(*result_values))
            return [self.vocab[x] for x in concept], date, value
        
        return [self.vocab[x] for x in concept], date

    def load(self, directory):
        """옵션에 따라 로드하는 Vocab 파일 분기"""
        if self.ehr_tokenizer:
            vocab_path = os.path.join(directory, 'EHR_vocab.pkl')
            assert os.path.isfile(vocab_path), f"File not found: {vocab_path}"
            self.vocab = pd.read_pickle(vocab_path)
            
            base_vocab_dir = os.path.join(directory, 'EHR_vocab')
            
            def load_json(fname):
                with open(os.path.join(base_vocab_dir, fname), 'r') as f:
                    return json.load(f)

            self.condition_vocab = load_json('condition_vocab.json')
            self.device_vocab = load_json('device_vocab.json')
            self.drug_vocab = load_json('drug_vocab.json')
            self.measurement_vocab = load_json('measurement_vocab.json')
            self.observation_vocab = load_json('observation_vocab.json')
            self.procedure_vocab = load_json('procedure_vocab.json')
        else:
            vocab_path = os.path.join(directory, 'KU_vocab.pkl')
            assert os.path.isfile(vocab_path), f"File not found: {vocab_path}"
            self.vocab = pd.read_pickle(vocab_path)
            
            if self.kmi:
                self.vocab = self.vocab.loc[self.kmi_vocab]

        ## 보험 청구 코드 제거  
        if 4087273 in self.vocab.index:
            self.vocab = self.vocab.drop([4087273])
            
        return self

    def __call__(self, inp: pd.DataFrame):
        pdata = inp.iloc[0]
        vdata = inp.iloc[1:]
        
        if not isinstance(pdata["birth_datetime"], str):
            pdata["birth_datetime"] = '1900-01-01'
        self.birth = dateutil.parser.parse(pdata["birth_datetime"])
        
        if pdata['gender_concept_id'] != 8532 and pdata['gender_concept_id'] != 8507:
            pdata['gender_concept_id'] = 8532
            
        person = [self.vocab[int(pdata['gender_concept_id'])]]
        
        visits = []
        visits_date = []
        
        for _, row in vdata.iterrows():
            if isinstance(row['visit_concept_id'], float):
                continue
            
            visit = {}
            visit_date = {}
            
            visit['date'], visit['age'] = date_to_day_of_year(row['visit_start_date'][0], self.birth)
            visit['visit_occurence'] = str2date(row['visit_start_date'], self.birth)
            visit['visit_occurence_end'] = str2date(row['visit_end_date'], self.birth)
            visit['visit_occurence_type'] = [row['visit_concept_id'][0]]
            if visit['visit_occurence_type'][0] == 0:
                visit['visit_occurence_type'][0] = 9201
            if self.ehr_tokenizer:
                
                visit['condition'], visit_date['condition'] = id_check(self, row['condition_concept_id'], row['condition_start_date'], BPE=False)
                
                m_res = id_check(self, row['measurement_concept_id'], row['measurement_date'], value=row['value_as_number'], measurement=True, BPE=True)
                visit['measurement'], visit_date['measurement'], visit['measurement_value'] = self.bpe(*m_res, measurement=True, vocab=self.measurement_vocab)
                
                # Device
                d_res = id_check(self, row['device_concept_id'], row['device_exposure_start_date'], BPE=True)
                visit['device'], visit_date['device'] = self.bpe(*d_res, vocab=self.device_vocab)
                
                # Observation
                o_res = id_check(self, row['observation_concept_id'], row['observation_date'], BPE=True)
                visit['observation'], visit_date['observation'] = self.bpe(*o_res, vocab=self.observation_vocab)
                
                # Procedure
                p_res = id_check(self, row['procedure_concept_id'], row['procedure_date'], BPE=True)
                visit['procedure'], visit_date['procedure'] = self.bpe(*p_res, vocab=self.procedure_vocab)
                
                # Drug
                dr_res = id_check(self, row['drug_concept_id'], row['drug_exposure_start_date'], BPE=True)
                visit['drug'], visit_date['drug'] = self.bpe(*dr_res, vocab=self.drug_vocab)

            else:
                visit['condition'], visit_date['condition'] = id_check(self, row['condition_concept_id'], row['condition_start_date'])
                visit['measurement'], visit_date['measurement'], visit['measurement_value'] = id_check(self, row['measurement_concept_id'], row['measurement_date'], value=row['value_as_number'], measurement=True)
                visit['device'], visit_date['device'] = id_check(self, row['device_concept_id'], row['device_exposure_start_date'])
                visit['observation'], visit_date['observation'] = id_check(self, row['observation_concept_id'], row['observation_date'])
                visit['procedure'], visit_date['procedure'] = id_check(self, row['procedure_concept_id'], row['procedure_date']) 
                visit['drug'], visit_date['drug'] = id_check(self, row['drug_concept_id'], row['drug_exposure_start_date'])

            total_items = (len(visit['condition']) + len(visit['measurement']) + 
                           len(visit['device']) + len(visit['observation']) + 
                           len(visit['procedure']) + len(visit['drug']))
            
            if total_items >= 1:
                visits.append(visit)
                visits_date.append(visit_date)

        zipped_visit = sorted(zip(visits, visits_date), key=lambda x: x[0]['visit_occurence'][0])
        if zipped_visit:
            visits, visits_date = zip(*zipped_visit)
            visits, visits_date = list(visits), list(visits_date)
        else:
            visits, visits_date = [], []

        res = dict(person=person, visits=visits, visit_dates=visits_date)
        return res

if __name__ == '__main__':
    from glob import glob
    # 1. 일반 Converter 모드
    print("--- Normal Mode ---")
    converter = Converter(ehr_tokenizer=False)
    converter.load('dataloader/vocab') 

    # 2. EHR Tokenizer 모드
    print("--- EHR Tokenizer Mode ---")
    ehr_converter = Converter(ehr_tokenizer=True)
    ehr_converter.load('dataloader/vocab')
    
    path = glob('./data/mimic_4/train/*.pkl')
    
    for p in path[:5]:
        print(f"Processing file: {p}")
        df = pd.read_pickle(p)
        
        # 일반 Converter 적용
        result = converter(df)
        print("Normal Converter Result:", result)
        
        # EHR Tokenizer 적용
        ehr_result = ehr_converter(df)
        print("EHR Tokenizer Result:", ehr_result)