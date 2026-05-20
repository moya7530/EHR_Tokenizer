import torch
import torch.nn as nn
import pytorch_pretrained_bert as Bert
import pandas as pd
import numpy as np
import math
from Model.our.bert_config import BertConfig, cdm_bert_config

class BertEmbeddings(nn.Module):

    def __init__(self, config):
        super(BertEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=1
        )
        self.domain_embeddings = nn.Embedding(
            config.domain_vocab_size, config.hidden_size, padding_idx=1
        )
        #self.visit_type_embeddings = nn.Embedding(3, config.hidden_size, padding_idx=1)
        self.LayerNorm = Bert.modeling.BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.register_buffer(
            "visit_embed_lookup", self._visit_time_encoding(43800, config.hidden_size)
        )
        self.register_buffer(
            "pos_embeddings",
            self._init_posi_embedding(
                config.max_position_embeddings, config.hidden_size
            ),
        )

    def forward(self, word, visit, domain):
        word_embed = self.word_embeddings(word)
        visit_embed = self.visit_embed_lookup[visit]
        domain_embed = self.domain_embeddings(domain)
        #visit_type_embed = self.visit_type_embeddings(visit_type)
        pos = self.pos_embeddings[torch.arange(word.size(1))]

        embeddings = (
            word_embed + domain_embed + pos[None, :] + visit_embed #+ visit_type_embed
        )
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def _init_posi_embedding(self, max_position_embedding, hidden_size):
        def even_code(pos, idx):
            return np.sin(pos / (10000 ** (2 * idx / hidden_size)))

        def odd_code(pos, idx):
            return np.cos(pos / (10000 ** (2 * idx / hidden_size)))

        # initialize position embedding table
        lookup_table = np.zeros((max_position_embedding, hidden_size), dtype=np.float32)

        # reset table parameters with hard encoding
        # set even dimension
        for pos in range(max_position_embedding):
            for idx in np.arange(0, hidden_size, step=2):
                lookup_table[pos, idx] = even_code(pos, idx)
        # set odd dimension
        for pos in range(max_position_embedding):
            for idx in np.arange(1, hidden_size, step=2):
                lookup_table[pos, idx] = odd_code(pos, idx)

        return torch.tensor(lookup_table)

    def _visit_time_encoding(self, max_visit_time, hidden_size):
        def even_code(pos, idx):
            return np.sin(pos / (2000 ** (2 * idx / hidden_size)))

        def odd_code(pos, idx):
            return np.cos(pos / (2000 ** (2 * idx / hidden_size)))

        # initialize position embedding table
        lookup_table = np.zeros((max_visit_time, hidden_size), dtype=np.float32)

        # reset table parameters with hard encoding
        # set even dimension
        for pos in range(max_visit_time):
            for idx in np.arange(0, hidden_size, step=2):
                lookup_table[pos, idx] = even_code(pos, idx)
        # set odd dimension
        for pos in range(max_visit_time):
            for idx in np.arange(1, hidden_size, step=2):
                lookup_table[pos, idx] = odd_code(pos, idx)

        return torch.tensor(lookup_table)



def reset_weights_for_bmm(weight, gain: float = 1.0, generator=None) -> None:
        assert weight.dim() == 3
        fan_in = weight.size(1)
        fan_out = weight.size(2)
        std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            return nn.init.uniform_(weight, -bound, bound, generator=generator)

class UnifiedLinearLayer(nn.Module):
    def __init__(self, num_indices, input_dim, hidden_size):
        super(UnifiedLinearLayer, self).__init__()
        self.num_indices = num_indices
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        
        self.weight = nn.Parameter(torch.empty(num_indices, input_dim, hidden_size)) # [647(continuous concept num), 1, hidden size]
        self.bias = nn.Parameter(torch.zeros(num_indices, hidden_size))
        reset_weights_for_bmm(self.weight)
        
    def forward(self, indices, inputs):
        selected_weights = self.weight[indices] 
        selected_bias = self.bias[indices]
        # input (selected num, 1, 1) & selected_weight (selected num, 1, hidden_size)
        # outputs (selected num, 1, hidden size)
        outputs = torch.bmm(inputs.unsqueeze(-1), selected_weights).squeeze(1) + selected_bias
        return outputs    
    

class CDMBertEmbeddings(nn.Module):

    def __init__(self, config):
        super(CDMBertEmbeddings, self).__init__()
        #self.concept_vocab = pd.read_pickle('data/concept_vocab.pkl')
        #self.value_vocab = pd.read_pickle('data/value_vocab.pkl')
        self.value_vocab = pd.read_pickle(config.value_vocab_path)
        unique_list = self.value_vocab['ID'].unique().tolist()
        self.value_vocab = {val: i for i, val in enumerate(unique_list)}
        self.concept_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.value_embedding = UnifiedLinearLayer(num_indices=len(self.value_vocab), 
                                                  input_dim=1, 
                                                  hidden_size=config.hidden_size)
        self.value_mask_embedding = nn.Embedding(1, config.hidden_size)
        self.domain_embeddings = nn.Embedding(config.domain_vocab_size, config.hidden_size)
        self.LayerNorm = Bert.modeling.BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.register_buffer(
            "visit_embed_lookup", self._visit_time_encoding(43800, config.hidden_size)
        )
        self.register_buffer(
            "pos_embeddings",
            self._init_posi_embedding(
                config.max_position_embeddings, config.hidden_size
            ),
        )

    def forward(self, input_ids, visit_date, domain, concept_values, concept_value_masks):
        
        # 컨셉 토큰 임베딩 
        concept_embed = self.concept_embedding(input_ids)
        
        # value 값 및 value 마스킹 토큰 임베딩 
        concept_value = concept_values.unsqueeze(-1)
        value_batch_indices, value_seq_indices = torch.where(concept_value_masks == 1)
        masked_value_batch_indices, masked_value_seq_indices = torch.where(concept_value_masks == 2)
        
        value_tokens = list(map(self.value_vocab.get, input_ids[value_batch_indices, value_seq_indices].tolist()))
        value_datas = concept_value[value_batch_indices, value_seq_indices]
        
        if value_tokens:
            # value_tokens = torch.tensor(value_tokens, dtype=torch.long, device=concept_embed.device)
            value_embed = torch.zeros_like(concept_embed, device=concept_embed.device)
            value_embed[value_batch_indices, value_seq_indices] = self.value_embedding(value_tokens, value_datas)
            value_embed[masked_value_batch_indices, masked_value_seq_indices] = self.value_mask_embedding(
                torch.tensor([0], dtype=torch.long, device=concept_embed.device))
            contextual_embed = concept_embed + value_embed
        else:
            contextual_embed = concept_embed
    
        visit_embed = self.visit_embed_lookup[visit_date]
        domain_embed = self.domain_embeddings(domain)
        #visit_type_embed = self.visit_type_embeddings(visit_type)
        pos = self.pos_embeddings[torch.arange(input_ids.size(1))]

        embeddings = (
            contextual_embed + domain_embed + pos[None, :] + visit_embed #+ visit_type_embed
        )
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def _init_posi_embedding(self, max_position_embedding, hidden_size):
        def even_code(pos, idx):
            return np.sin(pos / (10000 ** (2 * idx / hidden_size)))

        def odd_code(pos, idx):
            return np.cos(pos / (10000 ** (2 * idx / hidden_size)))

        # initialize position embedding table
        lookup_table = np.zeros((max_position_embedding, hidden_size), dtype=np.float32)

        # reset table parameters with hard encoding
        # set even dimension
        for pos in range(max_position_embedding):
            for idx in np.arange(0, hidden_size, step=2):
                lookup_table[pos, idx] = even_code(pos, idx)
        # set odd dimension
        for pos in range(max_position_embedding):
            for idx in np.arange(1, hidden_size, step=2):
                lookup_table[pos, idx] = odd_code(pos, idx)

        return torch.tensor(lookup_table)

    def _visit_time_encoding(self, max_visit_time, hidden_size):
        def even_code(pos, idx):
            return np.sin(pos / (2000 ** (2 * idx / hidden_size)))

        def odd_code(pos, idx):
            return np.cos(pos / (2000 ** (2 * idx / hidden_size)))

        # initialize position embedding table
        lookup_table = np.zeros((max_visit_time, hidden_size), dtype=np.float32)

        # reset table parameters with hard encoding
        # set even dimension
        for pos in range(max_visit_time):
            for idx in np.arange(0, hidden_size, step=2):
                lookup_table[pos, idx] = even_code(pos, idx)
        # set odd dimension
        for pos in range(max_visit_time):
            for idx in np.arange(1, hidden_size, step=2):
                lookup_table[pos, idx] = odd_code(pos, idx)

        return torch.tensor(lookup_table)


    
if __name__ =='__main__':
    embedding = CDMBertEmbeddings(cdm_bert_config)