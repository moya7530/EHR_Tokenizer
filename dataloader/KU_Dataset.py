import os
import sys
os.sys.path.append(os.getcwd())
import torch
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset
from dataloader.tokenizer.tokenizer import Tokenizer

class KU_Dataset(Dataset):
    def __init__(self, inp, model='our', inference=False, prompt=False, generate=False, generate_ratio=0.5, EHR_tokenizer=False, BPE_tokenizer=False, mode = 'standard'):
        assert not (EHR_tokenizer and BPE_tokenizer), \
            "EHR_tokenizer and BPE_tokenizer are mutually exclusive"
        self.model = model
        self.inference = inference
        self.generate = generate
        self.prompt = prompt

        vocab_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vocab') + os.sep

        add_vs_ve = True
        use_EHR_tokenizer = EHR_tokenizer
        use_BPE_tokenizer = BPE_tokenizer
        apply_random_mask = True
        
        decoder_models = ['gpt', 'llama', 'mamba', 'hyena', 'EHR_tokenizer_gpt', 'EHR_tokenizer_llama']
        if model == 'cehr_bert':
            if mode == 'mimiciv':
                mode = 'mimiciv_cehrbert'
            else:
                mode = 'cehr_bert'
                add_vs_ve = True

        elif model in decoder_models:
            if mode != 'mimiciv':
                mode = 'cehr_bert'
                add_vs_ve = False
            apply_random_mask = False

        elif model in ['our', 'our_discrete']:
            if mode != 'mimiciv':
                mode = 'standard'
            
            
        self.tokenizer = Tokenizer(
            vocab_path=vocab_path,
            prompt=prompt,
            generate=generate,
            generate_ratio=generate_ratio,
            mode=mode,
            use_EHR_tokenizer=use_EHR_tokenizer,
            use_BPE_tokenizer=use_BPE_tokenizer,
            add_vs_ve=add_vs_ve,
            apply_random_mask=apply_random_mask,
        )

        if isinstance(inp, list) and isinstance(inp[0], str) and inp[0].endswith(".parquet"):
            self.df = pd.concat([pd.read_parquet(f) for f in inp], ignore_index=True)
            self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)
        elif isinstance(inp, list) and isinstance(inp[0], pd.DataFrame):
            self.df = pd.concat(inp, ignore_index=True)
            if not self.inference:
                self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            self.df = inp

        self.columns_to_keep = self._get_columns_to_keep()

    def _get_columns_to_keep(self):
        if self.generate:
            return ['input_ids', 'concept_values', 'concept_value_masks']
            
        if self.model in ['gpt', 'llama', 'mamba', 'EHR_tokenizer_gpt', 'EHR_tokenizer_llama']:
            return ['input_ids', 'attention_mask']
        elif self.model == 'hyena':
            return ['input_ids']

        return None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        if isinstance(self.df, pd.DataFrame):
            row = self.df.iloc[index]
            result = {}
            
            for key, value in row.items():
                #if self.inference and key == 'ptid':
                #    continue 
                if isinstance(value, (int, np.integer)):
                    result[key] = torch.tensor(value, dtype=torch.long)
                elif isinstance(value, (float, np.floating)):
                    result[key] = torch.tensor(value, dtype=torch.float)
                elif isinstance(value, (list, np.ndarray)):
                    val_arr = np.array(value)
                    if np.issubdtype(val_arr.dtype, np.integer):
                        dtype = torch.long
                    else:
                        dtype = torch.float
                    result[key] = torch.tensor(val_arr, dtype=dtype)
            
            data = result

        else:
            raw_data = pd.read_pickle(self.df[index])
            data = self.tokenizer(raw_data)

        final_result = {}
        

        columns = self.columns_to_keep if self.columns_to_keep else data.keys()
        
        for k in columns:
            if k in data:
                val = data[k]
                if isinstance(val, torch.Tensor):
                    final_result[k] = val
                else:
                    dtype = torch.float if isinstance(val, float) or (isinstance(val, list) and isinstance(val[0], float)) else torch.long
                    final_result[k] = torch.tensor(val, dtype=dtype)
        
        if not self.generate and 'labels' not in final_result and 'input_ids' in final_result:
             final_result['labels'] = final_result['input_ids'].clone()
        
        return final_result
    
    

if __name__ == '__main__':
    import random
    from glob import glob
    from setting import data_path_dict
    from torch.utils.data import DataLoader
    import time
    from tqdm import tqdm
    
    #path = glob('./data/synfup/diagnosis/our/Chest pain/*.parquet')
    #path = glob('./data/mimic_4/train/*.pkl')
    path = []
    anam_path = glob(data_path_dict['train'])
    #guro_path = glob(os.path.join(data_path_dict['test'], '*.pkl'))
    path = anam_path #+ guro_path
    
    path = glob('./data/mimic_4/train/*.pkl')

    print(f"data_len : {len(path)}")

    dataset = KU_Dataset(path, model = 'gpt', inference = False, prompt = False, generate = False, EHR_tokenizer= True, mode = 'mimiciv')
    train_dataloader = DataLoader(
    dataset=dataset,
    batch_size=64,
    shuffle=True,
    drop_last=True,
    num_workers=1,
    prefetch_factor=4,
    )
    start = time.time()
    data_path = []
    input_ids = []
    values = []
    times  = time.time() - start
    for step, batch in enumerate(tqdm(train_dataloader)):
        times  = time.time() - start
        print(times)
        start = time.time()
        # input_id = batch['input_ids'][0]
        # value = batch['concept_values'][0]
        # input_ids.append(input_id.tolist())
        # values.append(value.tolist())
        # if (step+1) % 50000 ==0:
        #     df = pd.DataFrame({'input_ids' : input_ids, 'values' : values})
        #     df.to_parquet(f'./Results/generated_data/train_dataset{step}.parquet')
        #     input_ids = []
        #     values = []