# utils.py
import os
import random
import logging
import pandas as pd
import numpy as np
import torch
from datetime import datetime
from typing import Dict

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_logger(log_dir: str = './', log_filename: str = "log", level: str = "INFO", 
                 use_console: bool = True, use_filehandler: bool = True) -> logging.Logger:
    level_mapping = {
        "DEBUG": logging.DEBUG, "INFO": logging.INFO,
        "WARNING": logging.WARNING, "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL
    }
    numeric_level = level_mapping.get(level.upper(), logging.INFO)
    logger = logging.getLogger(log_filename)
    logger.setLevel(numeric_level)
    
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    if use_filehandler:
        os.makedirs(log_dir, exist_ok=True)
        current_datetime = datetime.now()
        filename = f"{log_filename}_{current_datetime.strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(os.path.join(log_dir, filename))
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if use_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console_handler)
        
    return logger

def open_pickle(file_path: str):
    data = pd.read_pickle(file_path)
    print(f"Loaded pickle from {file_path}, shape: {getattr(data, 'shape', 'Unknown')}")
    return data

def translate_path(path: str, target_path: str) -> str:
    ptid = os.path.basename(path).replace('.pkl', '')
    if len(ptid) > 8:
        ptid = ptid[8:]
    return os.path.join(target_path, f'{ptid}.pkl')

def datacheck(config: Dict):
    allowed_models = ['our', 'cehr_bert', 'behrt', 'gpt', 'hyena', 'mamba', 'llama', 'our_discrete']
    allowed_cohorts = ['anam', 'guro', 'ansan', 'synfup','mimiciv']
    allowed_tasks = ['diagnosis', 'N_visit', 'pretrain', 'SCN', 'Data_efficiency', 'readmission']
    allowed_train_tasks = ['linear_probing', 'MLM', 'finetune']
    allowed_metrics = ['accuracy', 'precision', 'recall', 'f1', 'AUROC', 'AUPRC', 'loss', 'Top5', 'mAP_sample', 'mAP_class']

    assert config['model'] in allowed_models, f"Invalid model: {config['model']}"
    assert all(item in allowed_cohorts for item in config['data_cohort']), "Invalid cohort"
    assert config['task'] in allowed_tasks, f"Invalid task: {config['task']}"
    assert config['train_task'] in allowed_train_tasks, f"Invalid train task: {config['train_task']}"
    assert all(item in allowed_metrics for item in config['metric']), "Invalid metric in list"
    assert config['train_metric'] in allowed_metrics, "Invalid train metric"
    #assert isinstance(config['class_balance'], bool)
    assert isinstance(config['test'], bool)
    print("Config check passed.")