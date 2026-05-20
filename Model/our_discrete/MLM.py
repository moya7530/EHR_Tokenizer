import torch.nn as nn
import pytorch_pretrained_bert as Bert
import math
import numpy as np
import torch
import time
import torch.nn.functional as F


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


class BertModel(Bert.modeling.BertPreTrainedModel):
    def __init__(self, config):
        super(BertModel, self).__init__(config)
        self.embeddings = BertEmbeddings(config=config)
        self.encoder = Bert.modeling.BertEncoder(config=config)
        self.pooler = Bert.modeling.BertPooler(config)
        # self.apply(self.init_bert_weights)
    def forward(
        self,
        input_ids,
        visit_date=None,
        domain=None,
        attention_mask=None,
        concept_values=None,
        concept_value_masks=None,
        labels=None,
        value_labels=None,
        original_token=None,
        #visit_type=None,
        output_all_encoded_layers=True,
    ):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        embedding_output = self.embeddings(input_ids, visit_date, domain)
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
        input_ids,
        attention_mask=None,
        visit_date=None,
        concept_values=None,
        concept_value_masks=None,
        domain=None,
        labels=None,
        value_labels=None,
        original_token=None,
        #visit_type=None,
    ):

        # Save only the hidden states of the last layer
        sequence_output, _ = self.bert(
            input_ids, visit_date, domain, attention_mask, output_all_encoded_layers=False
        )

        # tuple: (loss / pred [batch * len(seq), vocab] / label [batch * len(seq)])
        prediction_scores = self.cls(sequence_output)

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size), labels.view(-1)
            )
            return {"loss": masked_lm_loss, "logits": prediction_scores.view(-1,input_ids.size(1) ,self.config.vocab_size), "labels": labels.view(-1)}
        else:
            return prediction_scores


class BertForMaskedLM_finetuning(Bert.modeling.BertPreTrainedModel):
    def __init__(
        self, config, n_class: int = 2, fl_alpha: float = 0.25, fl_gamma: float = 2
    ):
        super(BertForMaskedLM_finetuning, self).__init__(config)
        self.bert = BertModel(config)
        self.mlm_head = nn.Linear(config.hidden_size, n_class)
        self.fl_alpha = fl_alpha
        self.fl_gamma = fl_gamma
        self.n_class = n_class
    def forward(
        self,
        input_ids,
        attention_mask=None,
        visit_date=None,
        concept_values=None,
        concept_value_masks=None,
        domain=None,
        labels=None,
        value_labels=None,
        original_token=None,
    ):
        sequence_output, _ = self.bert(
            word=input_ids,
            visit=visit_date,
            domain=domain,
            attention_mask=attention_mask,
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
            loss_fct = nn.CrossEntropyLoss()
            prediction_loss = loss_fct(filtered_logits, filtered_label)
            return {"loss": prediction_loss.view(-1, 1), "logits": logits.view(-1, self.n_class), "labels": labels.view(-1)}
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
    #from KU_Bert.Dataset.MLMDataset import MLMDataset
    import os

    #data = MLMDataset((os.path.join('/mnt/cdm_data/pkl/kumc_anam/train', "*.pkl")))
    #dataloader = DataLoader(dataset=data, batch_size=2, shuffle=True)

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
    

