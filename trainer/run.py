import os
import sys
sys.path.append(os.getcwd())
from trainer.utils.load_run_yaml import load_yaml,save_yaml ,pretrain_run#, finetune_run, linear_probing_run
from datetime import datetime
import yaml


os.environ["CUDA_VISIBLE_DEVICES"] = "0,3"
today = datetime.now()
formatted_date = today.strftime('%Y%m%d_%H%M%S')


task  = 'Pretrain_BPE'
#task = 'Pretrain'
#task = 'Finetune'
#task = 'Generate'
#task = 'Linear_probing'



if __name__ == '__main__':
    config = load_yaml(task)
    config['output_dir'] = os.path.join('./Results/',config["task"],config['model'],formatted_date)
    print(f"Loaded configuration for task: {task}")
    print(yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True))
    if task.startswith('Pretrain'):
        pretrain_run(config, formatted_date)
    save_yaml(config, task)
    # elif task == 'Finetune':
    #     finetune_run(config)
    # elif task == 'Linear_probing':
    #     linear_probing_run(config)