import dateutil.parser
import pandas as pd
import numpy as np

def calculate_day(date, birth):
        dt = dateutil.parser.parse(date)
        days = (dt - birth).days
        return days

def str2date(date_list,birth):
    if not isinstance(date_list, list):
        # Returns vocab index for PAD token
        return None
    # Calculate day if x is not NaN
    days_since_birth = [calculate_day(x,birth) for x in date_list if not x != x]
    return days_since_birth

def age_check(data):
    if data>2023:
        data = 2023
    if data<1900:
        data = 1900
    return data

def ensure_list(inp):
    if isinstance(inp, pd.Series):
        return inp.tolist()
    elif isinstance(inp, list):
        return inp
    elif isinstance(inp, float):
        return []
    else:
        return [inp]

def most_frequent(data):
    if len(data)==0:
        return []
    return max(data, key=data.count)

def unique_list(inp):
    return inp.unique().tolist() if isinstance(inp, pd.Series) else [inp]

def id_check(self,concept, date, value = None, measurement = False, BPE = False):
    if isinstance(concept,float):
        if measurement:
            return [],[],[]
        return [],[]
    if isinstance(concept,list):
        filtered_date = str2date([date[i] for i,x in enumerate(concept) if x in self.vocab.index], self.birth)
        filtered_concept =[x for x in concept if x in self.vocab.index]
        if BPE:
            filtered_index = filtered_concept
        else:
            filtered_index = [self.vocab[x] for x in concept if x in self.vocab.index]
        filtered_value = None
        if measurement:
            filtered_value = [value[i] for i, x in enumerate(concept) if x in self.vocab.index]
        value = []
        date_concept = []
        pair_list = list(zip(filtered_date,filtered_index))

        if filtered_value is not None:
            for i ,x in enumerate(pair_list):
                if x not in date_concept:
                    date_concept.append(x)
                    #concept.append(self.vocab[x])
                    #date.append(filtered_date[i])
                    value.append(normalize(self,filtered_value[i],filtered_concept[i]))
                    
            if len(date_concept) != 0:
                date, concept =zip(*date_concept)
                date, concept = list(date), list(concept)
            else:
                date,concept = [],[]
            return concept, date, value
        for i ,x in enumerate(pair_list):
            if x not in date_concept:
                date_concept.append(x)
                #date.append(filtered_date[i])
        if len(date_concept) != 0:
            date, concept =zip(*date_concept)
            date, concept = list(date),list(concept)
        else:
            date,concept = [],[]
        return concept, date
    if measurement:
        return [],[],[]
    return [],[]


def normalize(self, value, concept_id):
    row = self.normalize_vocab[self.normalize_vocab['concept_id']==concept_id]
    if row.empty:
        return np.nan
    row = row.iloc[0]
    mean = row['mean']
    std = row['std']
    if std != 0:
        value = (value-mean)/std 
    else :
        value = value-mean
    value = np.clip(value, -5, 5)
    return value
        
def date_to_day_of_year(date, birth):
    date = dateutil.parser.parse(date)
    age = date.year - birth.year
    date = (date - date.replace(month=1, day=1)).days + 1
    return date, age

def interval(visit_date_end, visit_date_start, vocab):
        time_interval = visit_date_end - visit_date_start
        time_interval = time_interval.days
        if time_interval < 7:
            return vocab['W0']
        elif time_interval < 14:
            return vocab['W1']
        elif time_interval < 21:
            return vocab['W2']
        elif time_interval < 28:
            return vocab['W3']
        elif time_interval < 60:
            return vocab['M1']
        elif time_interval < 90:
            return vocab['M2']
        elif time_interval < 120:
            return vocab['M3']
        elif time_interval < 150:
            return vocab['M4']
        elif time_interval < 180:
            return vocab['M5']
        elif time_interval < 210:
            return vocab['M6']
        elif time_interval < 240:
            return vocab['M7']
        elif time_interval < 270:
            return vocab['M8']
        elif time_interval < 300:
            return vocab['M9']
        elif time_interval < 330:
            return vocab['M10']
        elif time_interval < 365:
            return vocab['M11']
        else:
            return vocab['LT']

Kmi_code_vocab =['CLS', 'PAD', 'SEP', np.nan, 'MASK'] \
            + [378419, 4297400]\
            + [8532, 8507] \
            + [9202,9203,9201,32693,262,38004217,8883,32037]\
            + [4152194, 4154790, 3027018, 3013721, 3026910, 3037110, 3011424, 3004501, 3027114, 3022192, 3028437, 3020630, 3024128, 3024561, 3027597, 
         3035995, 3016436, 3021044, 3002400, 3007220, 3016771, 3006906, 3008364, 3033561, 3014791, 3013682, 3016723, 3051825, 3023103, 3005456, 
         3014576, 40765040, 3011904, 3025776, 3019550, 3000285, 3001122, 3011961, 3013861, 3012095, 3016724, 3004905, 3000963, 3009542, 3002736, 
         3024731, 3035941, 3003338, 3001123, 3039417, 3015183, 3018010, 3019069, 3006504, 3046279, 42529229, 3003785, 3022914, 3037551, 
         3006588, 3005785, 3049164, 3016244, 3010340, 3008598, 3007498, 3010156, 3032721, 3028531, 3013201, 3015736, 3033543, 44783982] 