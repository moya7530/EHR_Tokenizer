import os
import sys
from typing import Optional, List, Dict, Any
import torch.nn as nn
import torch
from dataloader.KU_Dataset import KU_Dataset
from torch.utils.data import DataLoader

from Model.our.Model import ContinuousBertForMaskedLM
from Model.our.bert_config import cdm_bert_config_contituous
from glob import glob
import pandas as pd


class EHR_Encoder(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.model = self.load_model(config)

    def forward(self, input):
        output = self.model(**input, return_output=True)
        return output

    def load_model(self, config: Dict[str, Any]) -> nn.Module:
        if config.get('vocab_size') is not None:
            cdm_bert_config_contituous.vocab_size = config['vocab_size']
        if config.get('value_vocab_path') is not None:
            cdm_bert_config_contituous.value_vocab_path = config['value_vocab_path']
        model = ContinuousBertForMaskedLM(
            cdm_bert_config_contituous, 
            share_weight=False, 
            condition_predict=False, 
        )
        if config.get('pretrained_model_path') is not None:
            model.load_state_dict(torch.load(config['pretrained_model_path']), strict=False)
        return model
    
    
if __name__ == "__main__":
    path = glob('./data/mimic_4/patients_ehr/*.pkl')

    
    dataset = KU_Dataset(path, model = 'our', inference = False, prompt = False, generate = False, EHR_tokenizer= False, mode = 'mimiciv')

    train_dataloader = DataLoader(
    dataset=dataset,
    batch_size=1,
    shuffle=True,
    drop_last=True,
    num_workers=1,
    prefetch_factor=4,
    )

    config = {
        'vocab_size' : len(dataset.tokenizer.converter.vocab),
        'pretrained_model_path': './Results/pretrain/our/20260209_173451/checkpoint-56670/pytorch_model.bin',
        'value_vocab_path' : './dataloader/vocab/mimic4_normalized_vocab.pkl'
    }
    model = EHR_Encoder(config)


    for step, batch in enumerate(train_dataloader):
        output = model(batch)
        print(model)
    




