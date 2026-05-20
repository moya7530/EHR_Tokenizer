import torch
import torch.nn as nn
import pytorch_pretrained_bert as Bert
import math
import numpy as np
import time
import torch.nn.functional as F
from Model.our.embedding import BertEmbeddings, CDMBertEmbeddings, reset_weights_for_bmm
from typing import Optional
from transformers.activations import gelu_new


class FocalLoss(nn.Module):
    def __init__(self, gamma=0, alpha=None, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1 - alpha])
        self.size_average = size_average

    def forward(self, input, target):
        # Input shape [B], Target shape [B]
        input = input.view(-1)  # Flatten input
        target = target.view(-1)

        logpt = F.logsigmoid(input)  # Log sigmoid for log(pt)
        pt = torch.exp(logpt)

        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha[1] * target + self.alpha[0] * (1 - target)  # Assign alpha to each element
            logpt = logpt * at

        loss = -1 * torch.pow((1 - pt), self.gamma) * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


class BertModel(Bert.modeling.BertPreTrainedModel):
    def __init__(self, config):
        super(BertModel, self).__init__(config)
        self.embeddings = BertEmbeddings(config=config)
        self.encoder = Bert.modeling.BertEncoder(config=config)
        self.pooler = Bert.modeling.BertPooler(config)
        # self.apply(self.init_bert_weights)

    def forward(
        self,
        word,
        visit=None,
        domain=None,
        attention_mask=None,
        #visit_type=None,
        output_all_encoded_layers=True,
    ):
        if attention_mask is None:
            attention_mask = torch.ones_like(word)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        embedding_output = self.embeddings(word, visit, domain)
        encoded_layers = self.encoder(
            embedding_output,
            extended_attention_mask,
            output_all_encoded_layers=output_all_encoded_layers,
        )
        sequence_output = encoded_layers[-1]
        pooled_output = self.pooler(sequence_output)
        if not output_all_encoded_layers:
            encoded_layers = encoded_layers[-1]
        return encoded_layers, pooled_output



class ConceptValuePredictionLayer(nn.Module):
    def __init__(self, config, value_vocab, value_embedding_weights):
        super(ConceptValuePredictionLayer, self).__init__()
        self.embedding_size = config.hidden_size
        self.value_vocab = value_vocab
        
        self.transform = Bert.modeling.BertPredictionHeadTransform(config)
        self.decoder = nn.Parameter(torch.empty(value_embedding_weights.size(0), value_embedding_weights.size(2), value_embedding_weights.size(1)))
        self.decoder.weight = value_embedding_weights.permute(0, 2, 1) # [647(continuous concept num), hidden_size, 1]
        self.bias = nn.Parameter(torch.zeros(value_embedding_weights.size(0), 1))

    def forward(self, hidden_states, concept_value_masks, input_ids):
        hidden_states = self.transform(hidden_states)
        masked_value_batch_indices, masked_value_seq_indices = torch.where(concept_value_masks == 2)
        value_tokens = list(map(self.value_vocab.get, input_ids[masked_value_batch_indices, masked_value_seq_indices].tolist()))

        selected_hidden_states = hidden_states[masked_value_batch_indices, masked_value_seq_indices] # (selected num, hidden_size)
        selected_weights = self.decoder[value_tokens]  # (selected num, hidden_size, 1)
        selected_bias = self.bias[value_tokens]
        
        # selected_hidden_states (selected num, 1, hidden_size) & selected_weights (selected num, hidden_size, 1)
        # products_value (selected num, 1, 1)
        products_value = torch.bmm(selected_hidden_states.unsqueeze(1), selected_weights.to(input_ids.device)).squeeze(1) + selected_bias.to(input_ids.device)
        predict_values = torch.full_like(input=input_ids, fill_value=-np.inf, dtype=torch.float, device=input_ids.device) 
        predict_values[masked_value_batch_indices, masked_value_seq_indices] = products_value.squeeze()
        return predict_values  

class ContinuousBertForMaskedLM(Bert.modeling.BertPreTrainedModel):
    def __init__(self, config, output_all_encoded_layers=False, share_weight=False, condition_predict = False):
        super(ContinuousBertForMaskedLM, self).__init__(config)
        self.embeddings = CDMBertEmbeddings(config=config)
        self.encoder = Bert.modeling.BertEncoder(config=config)
        self.pooler = Bert.modeling.BertPooler(config)
        self.cls = Bert.modeling.BertOnlyMLMHead(config, self.embeddings.concept_embedding.weight)
        self.value_predict_decoder = ConceptValuePredictionLayer(config, self.embeddings.value_vocab, self.embeddings.value_embedding.weight)
        if not share_weight:
            self.cls.predictions.decoder = nn.Linear(self.embeddings.concept_embedding.weight.size(1),
                                                    self.embeddings.concept_embedding.weight.size(0),
                                                    bias=False)
            nn.init.xavier_uniform_(self.cls.predictions.decoder.weight)
            self.value_predict_decoder.decoder = nn.Parameter(torch.empty(self.embeddings.value_embedding.weight.size(0), 
                                                                    self.embeddings.value_embedding.weight.size(2), 
                                                                    self.embeddings.value_embedding.weight.size(1)))
            reset_weights_for_bmm(self.value_predict_decoder.decoder)
        self.output_all_encoded_layers=output_all_encoded_layers
        self.vocab_idx = self.embeddings.value_vocab.keys()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.mse_loss = nn.MSELoss()
        self.condition_predict = condition_predict  

    def forward(self, input_ids, attention_mask, visit_date, concept_values, 
                concept_value_masks, domain, labels, value_labels=None, original_token=None, return_output=False):
        
        if self.condition_predict:
            input_ids = original_token
            mask_idx = self.embeddings.concept_vocab['MASK']
            input_ids[domain==3] = mask_idx
            labels = torch.full_like(input_ids, -1)
            labels[domain == 3] = original_token[domain == 3]
            value = torch.where(concept_value_masks==2, value_labels,value)

        '''
        batch = {
            "input_ids": torch.tensor(masked_tokens, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            'visit_date': torch.tensor(visit_date, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "original_token": torch.tensor(tokens, dtype=torch.long),
            "concept_values" : torch.tensor(values, dtype=torch.float),
            "concept_value_masks" : torch.tensor(value_masks, dtype=torch.float)
        }
        '''   

        # Set attention mask
        if attention_mask is None:
            attention_mask = (input_ids != 1).int()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        # Set concept_value_mask
        continuous_index = concept_value_masks.nonzero(as_tuple=True)
        for batch_idx, seq_pos in zip(*continuous_index):
            value_idx = input_ids[batch_idx, seq_pos].item()
            if not value_idx in self.vocab_idx:
                concept_value_masks[batch_idx, seq_pos] = 0.0
        
        # Get token embedding
        embedding_output = self.embeddings(input_ids, visit_date, domain, concept_values, concept_value_masks)
        outputs = self.encoder(
            embedding_output,
            extended_attention_mask,
            output_all_encoded_layers=self.output_all_encoded_layers,
        )
        if not self.output_all_encoded_layers:
            outputs = outputs[-1]
        if return_output:
            return outputs
            
        prediction_scores = self.cls(outputs)
        
        if labels is not None:
            masked_lm_loss =self.ce_loss(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
            """if concept_values is not None and condition_predict is not True:
                mlm_masks = concept_value_masks == 2
                predicted_values = self.value_predict_decoder(outputs, concept_value_masks, input_ids)
                value_masked_loss = self.mse_loss(predicted_values[mlm_masks], value_labels[mlm_masks])  
                total_loss = masked_lm_loss + value_masked_loss
            return {"loss": total_loss, 'masked_lm_loss' : masked_lm_loss, 'value_masked_loss' : value_masked_loss} """
            return{"loss": masked_lm_loss, "logits": prediction_scores.view(-1,input_ids.size(1) ,self.config.vocab_size), "labels": labels.view(-1)}
        else:
            return prediction_scores
        
class FinetuneContinuousBertForMaskedLM(ContinuousBertForMaskedLM):
    def __init__(self, config,  n_class: int = 2, fl_alpha: float = 0.25, fl_gamma: float = 2 ,output_all_encoded_layers=False):
        super().__init__(config)
        
        self.cls_head = nn.Linear(config.hidden_size, n_class)
        self.fl_alpha = fl_alpha
        self.fl_gamma = fl_gamma
        self.n_class = n_class
        self.loss_fct = nn.CrossEntropyLoss()
        
    def forward(self, input_ids, attention_mask, 
                visit_date, concept_values, concept_value_masks, domain,
                labels=None, original_token=None,return_cls_embedding=False):
        '''
        batch = {
            "input_ids": torch.tensor(masked_tokens, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            'visit_date': torch.tensor(visit_date, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "original_token": torch.tensor(tokens, dtype=torch.long),
            "concept_values" : torch.tensor(values, dtype=torch.float),
            "concept_value_masks" : torch.tensor(value_masks, dtype=torch.float)
        }
        '''
        #if input_ids.dim() > 2:
        #    input_ids = torch.squeeze(input_ids, dim=1)
        #    attention_mask = torch.squeeze(attention_mask, dim=1)
        #    visit_date = torch.squeeze(visit_date, dim=1)
        #    concept_values = torch.squeeze(concept_values, dim=1)
        #    concept_value_masks = torch.squeeze(concept_value_masks, dim=1)
        #    domain = torch.squeeze(domain, dim=1)
        #    labels = torch.squeeze(labels, dim=1)

        # Set attention mask
        if attention_mask is None:
            attention_mask = (input_ids != 1).int()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        # Set concept_value_mask
        continuous_index = concept_value_masks.nonzero(as_tuple=True)
        for batch_idx, seq_pos in zip(*continuous_index):
            value_idx = str(input_ids[batch_idx, seq_pos].item())
            if not value_idx in self.vocab_idx:
                concept_value_masks[batch_idx, seq_pos] = 0.0
        
        # Get token embedding
        embedding_output = self.embeddings(input_ids, visit_date, domain, concept_values, concept_value_masks)
        outputs = self.encoder(
            embedding_output,
            extended_attention_mask,
            output_all_encoded_layers=self.output_all_encoded_layers,
        )
        if not self.output_all_encoded_layers:
            outputs = outputs[-1]
        if return_cls_embedding:
            return outputs[:, 0, :]
         # B P H -> [B, n_class] 
        logits = self.cls_head(outputs[:, 0, :]) 

        # label shape => [B, n_class]
        if labels is not None:
            labels = labels.view(-1)#.float()
            logits = logits.view(-1, self.n_class)
            indices = (labels != -1)
            filtered_label = labels[indices]
            filtered_logits = logits[indices]
            prediction_loss = self.loss_fct(filtered_logits, filtered_label)
            if torch.isnan(prediction_loss):
                print("Has Nan value")
                print(logits)
                print(labels)
            return {"loss": prediction_loss.view(-1, 1), "logits": logits.view(-1, self.n_class), "labels": labels.view(-1)}
        else:
            return outputs[:, 0, :]
        
        
        

class discrete_BertForMaskedLM(Bert.modeling.BertPreTrainedModel):
    def __init__(
        self,
        config,
    ):
        super(discrete_BertForMaskedLM, self).__init__(config)
        self.bert = BertModel(config)
        self.cls = Bert.modeling.BertOnlyMLMHead(
            config, self.bert.embeddings.word_embeddings.weight
        )
        # self.apply(self.init_bert_weights)

    def forward(
        self,
        word,
        visit=None,
        domain=None,
        mask=None,
        label=None,
        #visit_type=None,
    ):

        # Save only the hidden states of the last layer
        sequence_output, _ = self.bert(
            word, visit, domain, mask, output_all_encoded_layers=False
        )

        # tuple: (loss / pred [batch * len(seq), vocab] / label [batch * len(seq)])
        prediction_scores = self.cls(sequence_output)

        if label is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size), label.view(-1)
            )
            return (
                masked_lm_loss,
                prediction_scores.view(-1, self.config.vocab_size),
                label.view(-1),
            )
        else:
            return prediction_scores



class BertForMaskedLM_finetuning(Bert.modeling.BertPreTrainedModel):
    def __init__(
        self, config, n_class: int = 1, fl_alpha: float = 0.25, fl_gamma: float = 2
    ):
        super(BertForMaskedLM_finetuning, self).__init__(config)
        self.bert = BertModel(config)
        self.mlm_head = nn.Linear(config.hidden_size, n_class)
        self.fl_alpha = fl_alpha
        self.fl_gamma = fl_gamma
        self.n_class = n_class
    def forward(
        self,
        word,
        visit=None,
        domain=None,
        mask=None,
        label=None,
    ):
        sequence_output, _ = self.bert(
            word=word,
            visit=visit,
            domain=domain,
            attention_mask=mask,
            output_all_encoded_layers=False,
        )

        # B P H -> [B, n_class] 
        logits = self.mlm_head(sequence_output[:, 0, :])

        # label shape => [B, n_class]
        if label is not None:
            label = label.view(-1).float()
            logits = logits.view(-1)
            indices = (label != -1)
            filtered_label = label[indices]
            filtered_logits = logits[indices]
            #loss_fct = FocalLoss(alpha=self.fl_alpha, gamma=self.fl_gamma)
            loss_fct = nn.BCEWithLogitsLoss()
            prediction_loss = loss_fct(filtered_logits, filtered_label)
            return prediction_loss, logits.view(-1, self.n_class), label.view(-1,self.n_class)
        else:
            return logits.view(-1, self.n_class)


class BertForVisit_seqeunce_predict(Bert.modeling.BertPreTrainedModel):
    def __init__(self, config):
        super(BertForVisit_seqeunce_predict, self).__init__(config)
        self.bert = BertModel(config)
        self.sequence_predict = nn.Linear(config.hidden_size, 1)

    def forward(
        self,
        word,
        visit=None,
        domain=None,
        mask=None,
        label=None,
    ):
        sequence_output, _ = self.bert(
            word, visit, domain, mask, output_all_encoded_layers=False
        )
        sequence_output = sequence_output[:, 0, :]
        pred = self.sequence_predict(sequence_output)

        pred = pred.view(-1)
        label = label.view(-1)
        indices = torch.nonzero(label != -1)

        pred = pred[indices]
        label = label[indices]

        if len(label) == 0:
            return torch.FloatTensor([0]), pred, label
        loss_fct = nn.BCEWithLogitsLoss()
        masked_lm_loss = loss_fct(pred, label.float())
        return masked_lm_loss, pred, label


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from KU_Bert.Dataset.MLMDataset import MLMDataset
    import os

    data = MLMDataset((os.path.join('/mnt/cdm_data/pkl/kumc_anam/train', "*.pkl")))
    dataloader = DataLoader(dataset=data, batch_size=2, shuffle=True)

    class BertConfig(Bert.modeling.BertConfig):
        def __init__(self, config):
            super(BertConfig, self).__init__(
                vocab_size_or_config_json_file=config.get("vocab_size"),
                hidden_size=config["hidden_size"],
                num_hidden_layers=config.get("num_hidden_layers"),
                num_attention_heads=config.get("num_attention_heads"),
                intermediate_size=config.get("intermediate_size"),
                hidden_act=config.get("hidden_act"),
                hidden_dropout_prob=config.get("hidden_dropout_prob"),
                attention_probs_dropout_prob=config.get("attention_probs_dropout_prob"),
                max_position_embeddings=config.get("max_position_embedding"),
                initializer_range=config.get("initializer_range"),
            )
            self.domain_vocab_size = config.get("domain_vocab_size")

    model_config = {
        "vocab_size": 8373,  # number of disease + symbols for word embedding
        "hidden_size": 768,  # word embedding and seg embedding hidden size
        "domain_vocab_size": 7,  # number of vocab for age embedding
        "max_position_embedding": 512,  # 1119,  # maximum number of tokens
        "hidden_dropout_prob": 0.1,  # dropout rate
        "num_hidden_layers": 6,  # number of multi-head attention layers required
        "num_attention_heads": 12,  # number of attention heads
        "attention_probs_dropout_prob": 0.1,  # multi-head attention dropout rate
        "intermediate_size": 3072,  # the size of the "intermediate" layer in the transformer encoder
        "hidden_act": "gelu",
        # The non-linear activation function in the encoder and the pooler "gelu", 'relu', 'swish' are supported
        "initializer_range": 0.02,  # parameter weight initializer range
    }
    DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(DEFAULT_DEVICE)
    model = BertForMaskedLM(BertConfig(model_config)).to(DEFAULT_DEVICE)
    print('ok')
    

    start = time.time()
    for batch in dataloader:
        a = time.time()
        batch = tuple(t.to(DEFAULT_DEVICE) for t in batch)
        visit, domain, mask, code, label, token = batch
        print("++++tokens++++")
        print(f"word: {token[0][:20]}")
        print(f"visit: {visit[0][:20]}")
        print(f"domain: {domain[0][:20]}")
        loss, pred, label = model(token, visit, domain, mask, label)
        if loss.item() != 0:
           loss.backward()
        b = time.time()

        c = b-a
        print(c)
        print(loss)

        break
