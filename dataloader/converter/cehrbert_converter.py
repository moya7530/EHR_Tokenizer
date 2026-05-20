import os
import sys
sys.path.append(os.getcwd())
import pandas as pd
import numpy as np
import dateutil.parser
from glob import glob
from dateutil.parser import parse
from dataloader.converter.utils import str2date,  ensure_list,  unique_list, id_check,date_to_day_of_year, normalize

libpath = os.path.join(os.path.abspath(os.path.dirname(__file__)), '..')


class cehrbert_Converter:
    def __init__(self):
        self.visit_date = pd.Series()
        self.vocab = pd.Series()
        self.normalize_vocab = pd.read_csv('./dataloader/vocab/normalize_dropna.csv')

    def __call__(self, inp: pd.DataFrame):
        pdata = inp.iloc[0]
        vdata = inp.iloc[1:]
        if not isinstance(pdata["birth_datetime"],str):
            pdata["birth_datetime"] = '1900-01-01'
        self.birth = dateutil.parser.parse(pdata["birth_datetime"])
        if pdata['gender_concept_id'] !=8532 and pdata['gender_concept_id'] != 8507:
            pdata['gender_concept_id'] = 8532
        person = []
        el = ensure_list
        ul = unique_list

        visits = []
        visits_date = []
        for _, row in vdata.iterrows():
            if isinstance(row['visit_concept_id'],float):
                continue
            visit = {}
            visit_date={}
            visit['date'], visit['age'] = date_to_day_of_year(row['visit_start_date'][0],self.birth)
            visit['visit_occurence'] = str2date(row['visit_start_date'],self.birth)
            visit['visit_occurence_end'] = str2date(row['visit_end_date'],self.birth)
            visit['visit_occurence_type'] = [row['visit_concept_id'][0]]
            visit['condition'], visit_date['condition'] = id_check(self,row['condition_concept_id'],row['condition_start_date'])
            visit['measurement'], visit_date['measurement'], visit['measurement_value'] = id_check(self,row['measurement_concept_id'],row['measurement_date'], value = row['value_as_number'],measurement =True)
            visit['device'], visit_date['device'] = id_check(self,row['device_concept_id'],row['device_exposure_start_date'])
            visit['observation'], visit_date['observation'] = id_check(self,row['observation_concept_id'],row['observation_date'])
            visit['procedure'], visit_date['procedure'] = id_check(self,row['procedure_concept_id'],row['procedure_date']) 
            visit['drug'] , visit_date['drug']= id_check(self,row['drug_concept_id'],row['drug_exposure_start_date'])  # drugs are used
            if len(visit['condition'])+len(visit['measurement'])+len(visit['device'])+len(visit['observation'])+len(visit['procedure'])+len(visit['drug']) >=1:
                visits.append(visit)
                visits_date.append(visit_date)

        res = dict(person=person,
                   visits=visits,visit_dates =visits_date)
        return res

    def load(self,directory):
        """assert os.path.isfile(os.path.join(directory, 'cherbert_vocab.pkl'))
        self.vocab = pd.read_pickle(os.path.join(directory, 'cherbert_vocab.pkl'))"""
        assert os.path.isfile(os.path.join(directory, 'cherbert_vocab_with_special_tokens.pkl'))
        self.vocab = pd.read_pickle(os.path.join(directory, 'cherbert_vocab_with_special_tokens.pkl'))
        self.vocab = self.vocab.drop([4087273])

        return self


if __name__ == '__main__':
    converter = cehrbert_Converter()
    converter.load('./dataloader/vocab/')

    path = './data/mimic_4/train'
    for i in glob(os.path.join(path, '*.pkl')):
        example_data = pd.read_pickle(i)
        res = converter(example_data)
        print(res['person'])
