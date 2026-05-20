import os 
import sys
sys.path.append(os.getcwd())
from trainer.Pretrain import pretrain
#from trainer.finetune import finetune
#from trainer.feature_extract_linearprobing import linear_probing
from trainer.utils.utils import datacheck
import json
import yaml
from pathlib import Path


def _to_serializable(obj):
    """json.dump가 처리하지 못하는 타입(np.int64 등)을 기본 파이썬 타입으로 변환."""
    # numpy 스칼라/배열 처리
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    # torch 텐서 처리
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 1:
                return obj.item()
            return obj.detach().cpu().tolist()
    except Exception:
        pass

    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_serializable(v) for v in obj]
    return obj



def save_yaml(config, task):
    file_name = f"{task.replace('_', ' ').title().replace(' ', '_')}.yaml"
    config_path = Path(config['output_dir']) / file_name
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open('w') as f:
        yaml.dump(config, f)


def load_yaml(task):
    file_name = f"{task.replace('_', ' ').title().replace(' ', '_')}.yaml"
    config_path = Path('trainer/config') / file_name

    if not config_path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    with config_path.open('r') as f:
        return yaml.safe_load(f)

def pretrain_run(train_config, formatted_date):
    datacheck(train_config)
    best_metric = pretrain(train_config)
    train_config['best_metric'] = best_metric
    edit_json(os.path.join('./Results/',train_config["task"],'train_log.json'),train_config,formatted_date)


# def finetune_run(train_config):
#     best_metrics, values = finetune(train_config)
#     for best_metrics, value in zip(best_metrics, values):
#         del best_metrics['eval_runtime']
#         del best_metrics['eval_samples_per_second']
#         del best_metrics['eval_steps_per_second']

#         train_config[f'{value}_best_metric'] = best_metrics
        
#     edit_json(os.path.join('./Results/',train_config["task"],'train_log.json'),train_config)
    
    
# def linear_probing_run(train_config):
#     best_metrics, values = linear_probing(train_config)
#     for best_metrics, value in zip(best_metrics, values):
#         train_config[f'{value}_best_metric'] = best_metrics
        
#     edit_json(os.path.join('./Results/',train_config["task"],'linear_probing_train_log.json'),train_config)


def edit_json(json_file_path,train_config,formatted_date):
    os.makedirs(os.path.dirname(json_file_path), exist_ok=True)
    if os.path.exists(json_file_path):
        with open(json_file_path, 'r') as json_file:
            existing_data = json.load(json_file)
    else:
        existing_data = []
    json_dict = {}
    json_dict[f"{train_config['model']}_{formatted_date}"] = train_config
    existing_data.append(json_dict)
    with open(json_file_path, 'w') as json_file:
        json.dump(_to_serializable(existing_data), json_file, indent=4, ensure_ascii=False)
