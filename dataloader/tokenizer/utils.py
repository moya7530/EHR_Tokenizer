import os
import random
import torch
import logging
import pandas as pd
from datetime import datetime
import numpy as np

    
def split_list_on_value(lst, key, dates):
        sorted_indices = sorted(range(len(lst)), key=lambda i: lst[i][key][0])
        sorted_list = [lst[i] for i in sorted_indices]
        sorted_dates = [dates[i] for i in sorted_indices]
        return sorted_list,sorted_dates

def pad(*inp, symbol=-1, max_len=512):
    if len(inp) == 1:
        i = inp[0]
        return i[:min(max_len, len(i))] + [symbol] * max(0, max_len - len(i))
    return (i[:min(max_len, len(i))] + [symbol] * max(0, max_len - len(i)) for i in inp)


def value_mask(value, value_masks):
    
    value_label = [0] * len(value)
    for i in range(len(value)):
        if random.random() <0.30:
            if value_masks[i]==1:
                value_masks[i] = 2
                value_label[i] = value[i]
                value[i] = -np.inf        
    
    return value , value_masks, value_label

def range_set(x):
    if isinstance(x,int):
        if x>43800:
            x= 43799
        if x<0:
            x = 0
        return x
    else:
        return 0

def sort_and_check(self, lst, key, dates):
    sorted_indices = sorted(range(len(lst)), key=lambda i: lst[i][key][0])
    sorted_list = [lst[i] for i in sorted_indices]
    if dates is not None:
        sorted_dates = [dates[i] for i in sorted_indices]
    else:
        sorted_dates = None
        return sorted_list, sorted_dates, [], None
    label = np.zeros(len(sorted_list))
    for i in range(len(sorted_list)):
        if any(code in self.target_concept for code in sorted_list[i]['condition']):
            label[i] = 1
    occurence_list = [sorted_list[i][key][0] for i in range(len(sorted_list))]
    return sorted_list, sorted_dates, label, occurence_list

def interval(visit_date_end, visit_date_start, converter):
        time_interval = visit_date_end[0] - visit_date_start[0]
        if time_interval < 7:
            return converter.vocab['W0']
        elif time_interval < 14:
            return converter.vocab['W1']
        elif time_interval < 21:
            return converter.vocab['W2']
        elif time_interval < 28:
            return converter.vocab['W3']
        elif time_interval < 60:
            return converter.vocab['M1']
        elif time_interval < 90:
            return converter.vocab['M2']
        elif time_interval < 120:
            return converter.vocab['M3']
        elif time_interval < 150:
            return converter.vocab['M4']
        elif time_interval < 180:
            return converter.vocab['M5']
        elif time_interval < 210:
            return converter.vocab['M6']
        elif time_interval < 240:
            return converter.vocab['M7']
        elif time_interval < 270:
            return converter.vocab['M8']
        elif time_interval < 300:
            return converter.vocab['M9']
        elif time_interval < 330:
            return converter.vocab['M10']
        elif time_interval < 365:
            return converter.vocab['M11']
        else:
            return converter.vocab['LT']



def index_seg(tokens, symbol='SEP'):
    flag = 0
    seg = []

    for token in tokens:
        if token == symbol:
            seg.append(flag)
            if flag == 0:
                flag = 1
            else:
                flag = 0
        else:
            seg.append(flag)
    return seg


def position_idx(tokens, symbol='SEP'):
    pos = []
    flag = 0

    for token in tokens:
        if token == symbol:
            pos.append(flag)
            flag += 1
        else:
            pos.append(flag)
    return pos


def seq_padding(tokens, max_len, token2idx=None, symbol=None, unkown=True):
    if symbol is None:
        symbol = 'PAD'

    seq = []
    token_len = len(tokens)
    for i in range(max_len):
        if token2idx is None:
            if i < token_len:
                seq.append(tokens[i])
            else:
                seq.append(symbol)
        else:
            if i < token_len:
                # 1 indicate UNK
                if unkown:
                    seq.append(token2idx.get(tokens[i], token2idx['UNK']))
                else:
                    seq.append(token2idx.get(tokens[i]))
            else:
                seq.append(token2idx.get(symbol))
    return seq

