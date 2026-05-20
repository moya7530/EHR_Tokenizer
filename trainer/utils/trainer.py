# trainer.py
import numpy as np
import torch
from tqdm import tqdm
from typing import List, Optional
from transformers import Trainer, EvalPrediction
from transformers.utils import WEIGHTS_NAME
from transformers.trainer_utils import EvalLoopOutput
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, average_precision_score
)

import os
import sys
sys.path.append(os.getcwd())
from trainer.utils.metrics import mAP, TwoWayLoss

class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        self.eval_list = kwargs.pop("eval_list", [])
        self.pred_type = kwargs.pop("pred_type", None)
        self.model_type = kwargs.pop("model_type", None)
        self.multi_token = kwargs.pop('multi_token', False)
        
        kwargs['compute_metrics'] = self.compute_metrics
        super().__init__(*args, **kwargs)
        
        if self.multi_token:
            self.loss_fct = TwoWayLoss(Tp=4.0, Tn=1.0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.multi_token:
            labels = inputs.pop('labels')
            outputs = model(**inputs)
            logits = outputs.get("logits")
            
            num_classes = logits.shape[-1]
            flat_logits = logits.reshape(-1, num_classes)
            flat_labels = labels.reshape(-1, labels.shape[-1])

            mask = flat_labels[:, 0] != -1
            valid_logits = flat_logits[mask]
            valid_labels = flat_labels[mask]

            if valid_labels.shape[0] == 0:
                loss = torch.tensor(0.0, device=logits.device)
            else:
                multi_hot_labels = torch.zeros_like(valid_logits)
                src_mask = valid_labels != -1
                multi_hot_labels.scatter_(dim=1, index=valid_labels.clamp(min=0), src=src_mask.float())
                loss = self.loss_fct(valid_logits, multi_hot_labels)
            total_loss = loss

        else:
            outputs = model(**inputs)
            main_loss = outputs.get('loss_cls', torch.tensor(0.0))
            value_masked_loss = outputs.get('loss_mse', torch.tensor(0.0))
            total_loss = outputs.get('loss', main_loss + value_masked_loss)
            
            step = self.state.global_step
            if step > 0 and step % 100 == 0:
                self.log({
                    "CE_Loss(Concept)": main_loss.mean().item() if hasattr(main_loss, 'mean') else main_loss,
                    "MSE_Loss(Value)": value_masked_loss.mean().item() if hasattr(value_masked_loss, 'mean') else value_masked_loss,
                    "Total_Loss": total_loss.mean().item() if hasattr(total_loss, 'mean') else total_loss
                })

        return (total_loss, outputs) if return_outputs else total_loss

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """Checkpoint를 항상 .bin으로 직접 저장(safetensors 우회)."""
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        if state_dict is None:
            state_dict = self.model.state_dict()

        torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

        if hasattr(self, "processing_class") and self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(output_dir)

    def compute_metrics(self, eval_pred: EvalPrediction):
        logits, labels, loss = eval_pred.predictions, eval_pred.label_ids, eval_pred.losses
        
        if isinstance(logits, tuple): logits = logits[0]
        if isinstance(labels, tuple): labels = labels[0]

        metrics_dict = {}
        if loss is not None:
            metrics_dict['loss'] = np.mean(loss) if isinstance(loss, (list, np.ndarray)) else loss

        if self.multi_token:
            if 'mAP_sample' in self.eval_list:
                metrics_dict['mAP_sample'] = mAP(np.transpose(labels), np.transpose(logits))
            if 'mAP_class' in self.eval_list:
                metrics_dict['mAP_class'] = mAP(labels, logits)
            return metrics_dict

        logits = np.reshape(logits, (-1, logits.shape[-1]))
        labels = np.reshape(labels, (-1))

        if self.pred_type == 'multiclass':
            indices = np.where(labels != -1)
            if self.model_type=='decoder':
                indices = np.where(labels != 1) ## remove cehrgpt special token
            labels = labels[indices]
            logits = logits[indices]

        if logits.size == 0:
            return metrics_dict

        pred = np.argmax(logits, axis=1)
        probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
        prob_pos = probs[:, 1] if probs.shape[1] > 1 else np.zeros_like(pred, dtype=float)
        prob_pos = np.nan_to_num(prob_pos, nan=0.0)

        if 'accuracy' in self.eval_list:
            metrics_dict['accuracy'] = accuracy_score(labels, pred)
        if 'precision' in self.eval_list:
            metrics_dict['precision'] = precision_score(labels, pred, average='macro', zero_division=0)
        if 'recall' in self.eval_list:
            metrics_dict['recall'] = recall_score(labels, pred, average='macro', zero_division=0)
        if 'f1' in self.eval_list:
            metrics_dict['f1'] = f1_score(labels, pred, average='macro', zero_division=0)

        num_unique_labels = len(np.unique(labels))
        if 'AUROC' in self.eval_list:
            metrics_dict['AUROC'] = roc_auc_score(labels, prob_pos, average='macro', multi_class='ovr') if num_unique_labels > 1 else 0.5
        if 'AUPRC' in self.eval_list:
            metrics_dict['AUPRC'] = average_precision_score(labels, prob_pos, average='macro') if num_unique_labels > 1 else 0.0

        if 'Top5' in self.eval_list:
            if logits.shape[1] >= 5:
                topk = np.argsort(logits, axis=1)[:, -5:]
                correct = (topk == labels[:, None])
                metrics_dict['Top5'] = np.mean(np.any(correct, axis=1))
            else:
                metrics_dict['Top5'] = 1.0 if metrics_dict.get('accuracy', 0) == 1 else 0.0

        return metrics_dict

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        if not self.multi_token:
            return super().evaluation_loop(dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)

        model = self.model
        model.eval()
        all_losses, multi_hot_labels_list, logits_list = [], [], []
        
        with torch.no_grad():
            for inputs in tqdm(dataloader, desc=description):
                inputs = self._prepare_inputs(inputs)
                loss, logit, label = self.prediction_step(model, inputs, False, ignore_keys)
                
                if loss is not None: all_losses.append(loss.item())
                if prediction_loss_only: continue

                logit = logit.reshape(-1, logit.shape[-1])
                label = label.reshape(-1, label.shape[-1])
                mask = label[:, 0] != -1
                logit, label = logit[mask], label[mask]
                
                if label.shape[0] == 0: continue

                multi_hot_label = torch.zeros_like(logit)
                src_mask = label != -1
                multi_hot_label.scatter_(dim=1, index=label.clamp(min=0), src=src_mask.float())
                
                multi_hot_labels_list.append(multi_hot_label.cpu())
                logits_list.append(logit.cpu())

        if not multi_hot_labels_list:
            return EvalLoopOutput(predictions=None, label_ids=None, metrics={}, num_samples=len(dataloader.dataset))

        multi_hot_labels_cat = torch.cat(multi_hot_labels_list, dim=0).numpy()
        logits_cat = torch.cat(logits_list, dim=0).numpy()
        avg_loss = np.mean(all_losses) if all_losses else 0.0

        metrics = {}
        if self.compute_metrics:
            eval_preds = EvalPrediction(predictions=logits_cat, label_ids=multi_hot_labels_cat, losses=avg_loss)
            metrics = self.compute_metrics(eval_preds)
            metrics = {f"{metric_key_prefix}_{k}": v for k, v in metrics.items()}

        return EvalLoopOutput(predictions=logits_cat, label_ids=multi_hot_labels_cat, metrics=metrics, num_samples=len(dataloader.dataset))