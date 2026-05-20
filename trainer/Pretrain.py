import os
import sys
import yaml
import json
import random
import pandas as pd
from glob import glob
from datetime import datetime
from typing import Optional, List, Dict, Any
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import random_split
from transformers import TrainingArguments

sys.path.append(os.getcwd())
from trainer.utils.utils import setup_logger, seed_everything
from trainer.utils.trainer import CustomTrainer
from trainer.utils.loader import pretrained_model, initialize_model
from dataloader.KU_Dataset import KU_Dataset
from setting import data_path_dict


seed_everything(seed=42)

def get_data_paths(config: Dict[str, Any]) -> List[str]:
    paths = []
    if 'mimiciv' in config.get('data_cohort', []):
        mimiciv_paths = glob(data_path_dict['mimiciv_train'])
        train_paths, test_paths = train_test_split(mimiciv_paths, test_size=0.2, random_state=42)

        with open("./data/mimiciv_test_paths.txt", "w", encoding="utf-8") as f:
            for path in test_paths:
                f.write(path + "\n")
        paths.extend(train_paths)
    
    if 'anam' in config.get('data_cohort', []):
        anam_paths = glob(data_path_dict['train'])
        paths.extend(anam_paths)    
    
    #paths = paths[:10000]
    return paths

def pretrain(config: Dict[str, Any], test: bool = True):
    # 1. Training Arguments 설정
    train_args = TrainingArguments(
        output_dir=config['output_dir'],
        do_train=True,
        do_eval=True,
        eval_strategy="steps",
        eval_steps=config['hyperparameters']['eval_steps'],
        per_device_train_batch_size=config['hyperparameters']['batch_size'],
        per_device_eval_batch_size=config['hyperparameters'].get('eval_batch_size', config['hyperparameters'].get('eval_bath_size')), # 오타 호환
        learning_rate=config['hyperparameters']['learning_rate'],
        num_train_epochs=config['hyperparameters']['epochs'],
        logging_dir=os.path.join(config['output_dir'], 'logs'),
        logging_strategy="steps",
        logging_steps=config['hyperparameters']['logging_steps'],
        log_level='info',
        save_strategy="steps",
        save_steps=config['hyperparameters']['save_steps'],
        dataloader_num_workers=config.get('num_workers', 12),
        #save_safetensors=False,
        report_to=['tensorboard'],
        include_for_metrics=['loss'],
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
    )

    # 2. Logger & Seed 설정
    logger = setup_logger(
        log_dir=train_args.output_dir,
        log_filename='transformers.trainer',
        use_console=False,
        use_filehandler=True
    )
    logger.info("Seed everything ...")
    seed_everything(seed=42)

    # 3. 데이터 로드
    logger.info("Load Dataset ...")
    paths = get_data_paths(config)
    
    if not paths:
        logger.error("No data files found. Please check paths in config.")
        return []
    dataset = KU_Dataset(
        paths, 
        model=config['model'], 
        prompt=config.get('prompt',False),
        EHR_tokenizer=config.get('EHR_Tokenizer', False),
        BPE_tokenizer=config.get('BPE_Tokenizer', False),
        mode = 'mimiciv' if 'mimiciv' in config.get('data_cohort', []) else 'standard'
    )
    if 'mimiciv' in config.get('data_cohort', []):
        config['value_vocab_path'] = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'dataloader', 'vocab', 'mimic4_normalized_vocab.pkl')
    
    config['vocab_size'] = int(dataset.tokenizer.converter.vocab.max()) + 1
    test_size = config['hyperparameters']['test_size']
    eval_size = int(len(dataset) * config['hyperparameters']['validation_rate'])
    train_size = len(dataset) - eval_size - test_size
    train_dataset, eval_dataset, test_dataset = random_split(dataset, [train_size, eval_size, test_size])
    
    logger.info(f"Split Dataset : Train {train_size} | Eval {eval_size} | Test {test_size}")

    # 4. 모델 로드
    logger.info("Load Model ...")
    model = initialize_model(config, dataset.tokenizer.converter.vocab)
    logger.info(f"Model Initialized : {config['model']}")

    # Pretrained Weight 로드
    if config.get('pretrain_model_path'):
        if config['pretrain_model_path'].lower() == 'none':
            logger.info("No Pretrained Model Path Provided. Skipping Pretrained Weights Loading.")
        else:    
            logger.info(f"Load Pretrained Model from {config['pretrain_model_path']} ...")
            try:
                model = pretrained_model(model, config)
            except:
                print("Pretrained Model Load Failed. Check the model path and configuration.")
            
    # 5. Trainer 초기화
    decoder_models = ['gpt', 'hyena', 'mamba', 'llama', 'EHR_tokenizer_gpt', 'EHR_tokenizer_llama']
    model_type = 'decoder' if config['model'] in decoder_models else 'encoder'
    
    trainer = CustomTrainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        eval_list=config.get('metric', []),
        pred_type=config.get('train_metric', 'multiclass'),
        model_type=model_type
    )

    # 6. 학습 시작
    logger.info("Train ...")
    if config.get('continue_training', False):
        logger.info("Continue Training from Checkpoint ...")
        trainer.train(config['save_dir'])
    else:
        trainer.train()

    # 7. 테스트 (Evaluation)
    if test:
        logger.info("Test ...")
        best_metrics = trainer.evaluate(test_dataset)
        return best_metrics
    else:
        return []

if __name__ == '__main__':
    print('Start Pretraining...')
