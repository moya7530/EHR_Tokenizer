import torch
import pandas as pd
import os
from glob import glob
from torch.utils.data import random_split
from dataloader.KU_Dataset import KU_Dataset
from typing import Dict, Any
import yaml
import json

# Model Imports
from Model.hf_model.gpt import GPTLanguageModel
from Model.hf_model.hyena import HyenaForCausalLM
from Model.hf_model.llama import LlamaLanguageModel
from Model.hf_model.mamba import MambaLanguageModel

from transformers import (
    AutoConfig, 
    LlamaConfig, 
    GPT2Config, 
    TrainerCallback
)


# BERT Family Imports
from Model.Behrt.MLM import BertForMaskedLM, BertForMaskedLM_finetuning
from Model.Behrt.config import behrt_BertConfig, behrt_config
from Model.our.Model import ContinuousBertForMaskedLM, FinetuneContinuousBertForMaskedLM
from Model.our.bert_config import cdm_bert_config_contituous, cdm_bert_config_EHR_tokenizer
from Model.our_discrete.MLM import discrete_BertForMaskedLM
from Model.cherbert.hf_cehrbert import CehrBertForPreTraining, CehrBertForClassification
from Model.cherbert.config import CehrBertConfig


def _to_python_scalar(value):
    """np.int64/torch scalar 등을 파이썬 기본 스칼라로 변환."""
    if value is None:
        return None

    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass

    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return value.item()
            return value
    except Exception:
        pass

    return value


def balance_classes(config,positive,negative):
    eval_size = int((len(positive)+len(negative)) * config['hyperparameters']['validation_rate'])
    if config['class_balance']:
        if len(positive) > len(negative):
            positive = positive.sample(len(negative))
        else:
            negative = negative.sample(len(positive))
        eval_size = int(len(positive)* config['hyperparameters']['validation_rate'])
        if config['task']=='Data_efficiency':
            eval_size = 128
        pos_eval = positive.sample(n=eval_size, random_state=42)
        pos_train = positive.drop(pos_eval.index)
        neg_eval = negative.sample(n=eval_size, random_state=42)
        neg_train = negative.drop(neg_eval.index)

        eval_size = len(pos_eval)+len(neg_eval)   
        train_size = len(pos_train)+len(neg_train)
        trainset = [pos_train,neg_train]
        evalset = [pos_eval,neg_eval]
    else:
        train_size = len(positive)+len(negative) - eval_size
        train, eval  = random_split(negative+positive, [train_size, eval_size])
        trainset = [train.dataset]
        evalset = [eval.dataset]

    train_dataset = KU_Dataset(trainset,model=config['model'])
    eval_dataset = KU_Dataset(evalset,model=config['model'])

    return train_dataset, eval_dataset

# def load_model(config: Dict[str, Any]):
#     assert config['model'] in ['our','cehr_bert','behrt']
#     if config['model'] == 'our':
#         model = FinetuneContinuousBertForMaskedLM(cdm_bert_config_contituous)
#     if config['model'] == 'cehr_bert':
#         cher_config = CehrBertConfig()
#         model = CehrBertForClassification(cher_config)
#     if config['model'] == 'behrt':
#         model = BertForMaskedLM_finetuning(behrt_BertConfig(behrt_config))
    
#     return model


def initialize_model(config: Dict[str, Any], dataset_vocab: Any):
    model_name = config['model']
    
    vocab_size = _to_python_scalar(config.get('vocab_size', None))
    pad_token_id = _to_python_scalar(dataset_vocab.get('PAD', 1))
    EOS_token_id = _to_python_scalar(dataset_vocab.get('EOS', None))
    SOS_token_id = _to_python_scalar(dataset_vocab.get('SOS', None))
    # dataset.tokenizer 
    # if hasattr(dataset, 'tokenizer'):
    #     pad_token_id = int(dataset.tokenizer.cehrbert_Converter.vocab.get('PAD', 1))
    
    model = None
    model_config = None

    # --- Generative Models ---
    if model_name in ['gpt', 'EHR_tokenizer_gpt']:
        hf_name = "gpt2"
        # Config 로드 우선순위: YAML 파일 -> AutoConfig
        if config.get('model_config_path'):
             with open(config['model_config_path'], "r") as f:
                yaml_config = yaml.safe_load(f)
                model_config = GPT2Config(**yaml_config)
        else:
            model_config = AutoConfig.from_pretrained(hf_name)
            
        model_config.vocab_size = vocab_size
        model_config.n_positions = 512
        model_config.pad_token_id = pad_token_id
        model_config.use_cache = False
        model = GPTLanguageModel(model_config, vocab_size=vocab_size, pad_token_id=pad_token_id, eos_token_id=EOS_token_id)

    elif model_name == 'hyena':
        hf_name = 'LongSafari/hyenadna-large-1m-seqlen-hf'
        model_config = AutoConfig.from_pretrained(hf_name, trust_remote_code=True)
        model_config.vocab_size = vocab_size
        model_config.n_positions = 512
        model_config.use_cache = False
        model = HyenaForCausalLM(model_config, vocab_size=vocab_size, pad_token_id=pad_token_id)

    elif model_name in ['llama', 'EHR_tokenizer_llama']:
        config_path = config.get('llama_config_path', "./Model/hf_model/configs/model/llama_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config_dict = json.load(f)
            model_config = LlamaConfig.from_dict(config_dict)
        else:
             # Fallback or error handling
             model_config = LlamaConfig() 
        model_config.vocab_size = vocab_size
        model_config.n_positions = 512
        model_config.pad_token_id = pad_token_id
        model_config.use_cache = False
        model = LlamaLanguageModel(model_config, vocab_size=vocab_size, pad_token_id=pad_token_id)

    elif model_name == 'mamba':
        hf_name = 'state-spaces/mamba-130m-hf'
        model_config = AutoConfig.from_pretrained(hf_name, trust_remote_code=True)
        model_config.vocab_size = vocab_size
        model_config.n_positions = 512
        model_config.pad_token_id = pad_token_id
        model_config.use_cache = False
        # Mamba Specific Overrides
        model_config.d_model = 768
        model_config.n_layer = 24
        model_config.num_hidden_layers = 24
        model_config.state_size = 16
        model_config.max_length = 1024
        model = MambaLanguageModel(model_config, vocab_size=vocab_size)

    # --- BERT / Encoder Models ---
    elif model_name == 'our':
        task = config.get('train_task', 'MLM')
        if config['value_vocab_path'] is not None:
            cdm_bert_config_contituous.value_vocab_path = config['value_vocab_path']
        cdm_bert_config_contituous.vocab_size = vocab_size
        condition_predict = (task == 'condition_prediction')
        model = ContinuousBertForMaskedLM(
            cdm_bert_config_contituous, 
            share_weight=False, 
            condition_predict=condition_predict, 
        )

    elif model_name == 'cehr_bert':
        cher_config = CehrBertConfig(vocab_size=vocab_size)
        model = CehrBertForPreTraining(cher_config)

    elif model_name == 'behrt':
        model = BertForMaskedLM(behrt_BertConfig(behrt_config))

    elif model_name == 'our_discrete':
        cdm_bert_config_contituous.vocab_size = vocab_size
        model = discrete_BertForMaskedLM(cdm_bert_config_contituous)

    elif model_name == 'EHR_tokenizer':
        model = discrete_BertForMaskedLM(cdm_bert_config_EHR_tokenizer)

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model



def pretrained_model(model, config):
    model.load_state_dict(torch.load(config['pretrain_model_path']), strict=False)
    if config['train_task']=='linear_probing':
        assert config['model'] in ['our','behrt','cehr_bert']
        if config['model'] == 'our':
            for param in model.cls_head.parameters():
                param.requires_grad = True
        if config['model'] == 'behrt' or config['model'] == 'cehr_bert':
            for param in model.bert.parameters():
                param.requires_grad = False

    return model

def load_parquet_files(file_paths):
    data_frames = [pd.read_parquet(path) for path in file_paths]
    return pd.concat(data_frames, ignore_index=True)

def load_diagnosis_dataset(config,value,step):
    positive_files, negative_files, negative_label_files = [], [], []
    task = config['task']
    if config['task'] == 'Data_efficiency':
        task = 'diagnosis'
    for cohort in config['data_cohort']:
        base_path = os.path.join('./data', cohort, task, config['model'])
        positive_files += glob(os.path.join(base_path, value, '*_train_*.parquet'))
        negative_files += glob(os.path.join(base_path, 'normal', '*_train_*.parquet'))
        negative_label_files += glob(os.path.join(base_path, 'normal_label', '*_train_*.parquet'))
        if config['test']:
            test_positive_files = glob(os.path.join(base_path, value, '*_test_*.parquet'))
            test_negative_files = glob(os.path.join(base_path, 'normal', '*_test_*.parquet'))
            test_negative_label_files = glob(os.path.join(base_path, 'normal_label', '*_test_*.parquet'))
        
    if len(positive_files) == 0:
        return [],[],[]
    positive = load_parquet_files(positive_files)
    if len(positive)<100:
        return [],[],[]
    negative = load_parquet_files(negative_files)
    negative_label = load_parquet_files(negative_label_files)
    negative = negative[negative_label.iloc[:, step] == 0]

    test_dataset = []
    if config['test']:
        test_positive = load_parquet_files(test_positive_files)
        test_negative = load_parquet_files(test_negative_files)
        test_negative_label = load_parquet_files(test_negative_label_files)
        test_negative = test_negative[test_negative_label.iloc[:, step] == 0]
        test_dataset = KU_Dataset([test_positive,test_negative],model=config['model'])

    return positive, negative, test_dataset

def load_binary_dataset(config):
    positive_files, negative_files = [], []
    for cohort in config['data_cohort']:
        base_path = os.path.join('./data', cohort, config['task'], config['model'])
        for value in config['task']:
            positive_files += glob(os.path.join(base_path, 'positive', '*_train_*.parquet'))
            negative_files += glob(os.path.join(base_path, 'negative', '*_train_*.parquet'))
            if config['test']:
                test_positive_files = glob(os.path.join(base_path, 'positive', '*_test_*.parquet'))
                test_negative_files = glob(os.path.join(base_path, 'negative', '*_test_*.parquet'))
        
    positive = load_parquet_files(positive_files)
    negative = load_parquet_files(negative_files)
    if len(positive_files)==0:
        return [],[],[]
    if config['test']:
        test_positive = load_parquet_files(test_positive_files)
        test_negative = load_parquet_files(test_negative_files)
        test_dataset = KU_Dataset([test_positive,test_negative],model=config['model'])

    return positive, negative, test_dataset