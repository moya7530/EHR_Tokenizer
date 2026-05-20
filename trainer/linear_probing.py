"""
linear_probing.py
─────────────────────────────────────────────────────────────────────────────
data_dir 하위의 train/ · test/ 폴더에서 4개 태스크 pt 파일을 자동으로 로드하여
각각 LinearClassifier를 학습하고 Metric을 출력하는 스크립트.

폴더 구조:
    data_dir/
      train/
        mortality_records.pt     → binary
        readmission_records.pt   → binary
        los_records.pt           → binary
        diagnosis_records.pt     → multilabel (label: dict)
      test/
        (동일 파일명)

사용법:
    python trainer/linear_probing.py \
        --data_dir /path/to/Downstream/our_discrete_EHR_tokenizer \
        --val_ratio 0.1 \
        --epochs 50 --lr 1e-3 --batch_size 256 \
        --save_result Results/linear_probing/result.json
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
)
from tqdm import tqdm
import json

# ── 태스크별 설정 ─────────────────────────────────────────────────────────────
# 파일명 → (task_type, 표시 이름)
TASK_CONFIG: dict[str, tuple[str, str]] = {
    'mortality_records.pt'   : ('binary',     'Mortality'),
    'readmission_records.pt' : ('binary',     'Readmission'),
    'los_records.pt'         : ('binary',     'Length-of-Stay'),
    'diagnosis_records.pt'   : ('multilabel', 'Diagnosis'),
}


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────
class EmbeddingDataset(Dataset):
    """List[Dict] → (embedding_tensor, label_tensor) Dataset"""

    def __init__(self, records: list, emb_key: str = 'embedding', label_key: str = 'label'):
        self.embeddings: list[torch.Tensor] = []
        self.labels: list[torch.Tensor] = []
        self.label_names: list[str] | None = None   # multilabel일 때 진단명 보존

        for rec in records:
            emb = rec[emb_key]
            if not isinstance(emb, torch.Tensor):
                emb = torch.tensor(emb, dtype=torch.float32)
            self.embeddings.append(emb.float())

            lbl = rec[label_key]
            if isinstance(lbl, dict):
                # multilabel: {'HTN': 1, 'DM': 0, ...}
                if self.label_names is None:
                    self.label_names = list(lbl.keys())
                lbl = torch.tensor(list(lbl.values()), dtype=torch.float32)
            elif isinstance(lbl, torch.Tensor):
                lbl = lbl.long()
            else:
                lbl = torch.tensor(int(lbl), dtype=torch.long)
            self.labels.append(lbl)

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
class LinearClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────────────
# 데이터 로드
# ──────────────────────────────────────────────────────────────────────────────
def load_pt(path: str) -> list:
    print(f"  Loading: {path}")
    data = torch.load(path, map_location='cpu')
    assert isinstance(data, list), f"pt 파일은 List[Dict] 형식이어야 합니다. 현재 타입: {type(data)}"
    return data


def build_datasets_from_dir(
    data_dir: str,
    fname: str,
    task_type: str,
    val_ratio: float,
    seed: int,
    fewshot_n: int | None = None,
) -> tuple[EmbeddingDataset, EmbeddingDataset, EmbeddingDataset]:
    """
    data_dir/train/{fname}, data_dir/test/{fname} 을 로드하여
    train / val(train에서 split) / test 세 Dataset을 반환합니다.
    """
    train_records = load_pt(os.path.join(data_dir, 'train', fname))
    test_records  = load_pt(os.path.join(data_dir, 'test',  fname))

    # train → train / val stratified split
    if task_type == 'multilabel':
        # multilabel은 첫 번째 진단 라벨로 stratify
        strat_labels = [
            list(r['label'].values())[0] if isinstance(r['label'], dict) else r['label']
            for r in train_records
        ]
    else:
        strat_labels = [r['label'] for r in train_records]

    train_recs, val_recs = train_test_split(
        train_records,
        test_size=val_ratio,
        random_state=seed,
        stratify=strat_labels if _is_stratifiable(strat_labels) else None,
    )

    if fewshot_n is not None:
        train_recs, fewshot_stats = sample_fewshot_records(train_recs, fewshot_n, seed, task_type=task_type)
        print(f"  Few-shot train split (shots/class={fewshot_n}) → train={len(train_recs)}")
        print(f"  Few-shot class usage: {fewshot_stats}")

    print(f"  Splits → train={len(train_recs)}, val={len(val_recs)}, test={len(test_records)}")
    return (
        EmbeddingDataset(train_recs),
        EmbeddingDataset(val_recs),
        EmbeddingDataset(test_records),
    )


def _is_stratifiable(labels) -> bool:
    from collections import Counter
    return min(Counter(labels).values()) >= 2


def _label_to_class_key(label) -> str:
    """few-shot 샘플링을 위한 라벨 해시 키 생성"""
    if isinstance(label, dict):
        # dict 순서 이슈 방지를 위해 key 정렬
        return str(tuple((k, int(v)) for k, v in sorted(label.items())))
    if isinstance(label, torch.Tensor):
        if label.dim() == 0:
            return str(int(label.item()))
        return str(tuple(int(v) for v in label.view(-1).tolist()))
    return str(int(label))


def _label_to_multilabel_array(label) -> np.ndarray:
    """multilabel 라벨(dict/tensor/list)을 1D int 배열로 변환"""
    if isinstance(label, dict):
        return np.array([int(v) for _, v in sorted(label.items())], dtype=int)
    if isinstance(label, torch.Tensor):
        return np.array([int(v) for v in label.view(-1).tolist()], dtype=int)
    if isinstance(label, (list, tuple, np.ndarray)):
        return np.array([int(v) for v in label], dtype=int)
    return np.array([int(label)], dtype=int)


def sample_fewshot_records(records: list, shots_per_class: int, seed: int, task_type: str) -> tuple[list, dict]:
    """records에서 class별 최대 shots_per_class개만 선택"""
    if shots_per_class <= 0:
        raise ValueError(f"shots_per_class는 1 이상이어야 합니다. 입력값: {shots_per_class}")

    if len(records) == 0:
        return records, {}

    rng = np.random.default_rng(seed)

    # multilabel: 라벨 조합(class pattern) 기준이 아니라, 각 라벨(진단명)별 양성 샘플을 few-shot으로 구성
    if task_type == 'multilabel':
        first_label = records[0]['label']
        label_names = (list(sorted(first_label.keys()))
                       if isinstance(first_label, dict)
                       else [f'label_{i}' for i in range(len(_label_to_multilabel_array(first_label)))])

        label_mat = np.stack([_label_to_multilabel_array(rec['label']) for rec in records], axis=0)
        n_labels = label_mat.shape[1]

        selected_indices = set()
        usage_stats = {}

        for i in range(n_labels):
            pos_idx = np.where(label_mat[:, i] > 0)[0]
            available = int(len(pos_idx))
            take = int(min(shots_per_class, available))

            if take > 0:
                picked = rng.choice(pos_idx, size=take, replace=False)
                selected_indices.update(int(x) for x in picked.tolist())

            label_name = label_names[i] if i < len(label_names) else f'label_{i}'
            usage_stats[label_name] = {'available_pos': available, 'used_pos': take}

        # 모든 라벨이 0인 극단 케이스 fallback
        if not selected_indices:
            take = min(shots_per_class, len(records))
            picked = rng.choice(len(records), size=take, replace=False)
            selected_indices.update(int(x) for x in picked.tolist())

        sampled_records = [records[i] for i in sorted(selected_indices)]
        rng.shuffle(sampled_records)
        return sampled_records, usage_stats

    class_buckets = defaultdict(list)
    for rec in records:
        key = _label_to_class_key(rec['label'])
        class_buckets[key].append(rec)

    sampled_records = []
    usage_stats = {}

    for key, bucket in class_buckets.items():
        take = min(shots_per_class, len(bucket))
        picked_idx = rng.choice(len(bucket), size=take, replace=False)
        sampled_records.extend(bucket[i] for i in picked_idx)
        usage_stats[key] = {'available': len(bucket), 'used': int(take)}

    rng.shuffle(sampled_records)
    return sampled_records, usage_stats


# ──────────────────────────────────────────────────────────────────────────────
# Balanced Sampler
# ──────────────────────────────────────────────────────────────────────────────
def make_weighted_sampler(dataset: EmbeddingDataset) -> WeightedRandomSampler:
    """Binary / multiclass 라벨에 대한 class-balanced sampler"""
    labels_np = np.array([lbl.item() if lbl.dim() == 0 else lbl[0].item()
                          for lbl in dataset.labels])
    class_counts = np.bincount(labels_np.astype(int))
    weights_per_class = 1.0 / np.maximum(class_counts, 1)
    sample_weights = torch.tensor([weights_per_class[int(l)] for l in labels_np], dtype=torch.float32)
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


# ──────────────────────────────────────────────────────────────────────────────
# 학습
# ──────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, task_type: str):
    model.train()
    total_loss = 0.0
    for embs, labels in loader:
        embs, labels = embs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(embs)
        if task_type == 'binary':
            logits = logits.squeeze(-1)          # [B,1] → [B]
            labels = labels.float()              # long → float
        elif task_type == 'multilabel':
            labels = labels.float()
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(embs)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device, task_type: str, label_names=None,
             bootstrap_n: int = 0, bootstrap_seed: int = 42):
    model.eval()
    all_logits, all_labels, total_loss = [], [], 0.0

    for embs, labels in loader:
        embs, labels = embs.to(device), labels.to(device)
        logits = model(embs)
        if task_type == 'binary':
            logits = logits.squeeze(-1)
            labels = labels.float()
        elif task_type == 'multilabel':
            labels = labels.float()
        loss = criterion(logits, labels)
        total_loss += loss.item() * len(embs)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    avg_loss   = total_loss / len(loader.dataset)

    metrics = compute_metrics(all_logits, all_labels, task_type, label_names)
    metrics['loss'] = avg_loss
    if bootstrap_n > 0:
        metrics['bootstrap_ci'] = compute_bootstrap_ci(
            all_logits, all_labels, task_type, n=bootstrap_n, seed=bootstrap_seed
        )
    return metrics


def compute_bootstrap_ci(logits, labels, task_type, n=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    logits_np = logits.numpy(); labels_np = labels.numpy()
    N = len(labels_np)
    auroc_list, auprc_list = [], []
    if task_type == 'binary':
        probs = 1 / (1 + np.exp(-logits_np.ravel()))
        y = labels_np.ravel().astype(int)
        for _ in range(n):
            idx = rng.integers(0, N, N)
            yb, pb = y[idx], probs[idx]
            if len(np.unique(yb)) < 2:
                continue
            auroc_list.append(roc_auc_score(yb, pb))
            auprc_list.append(average_precision_score(yb, pb))
    elif task_type == 'multilabel':
        probs = 1 / (1 + np.exp(-logits_np))
        for _ in range(n):
            idx = rng.integers(0, N, N)
            yb, pb = labels_np[idx], probs[idx]
            valid = yb.sum(axis=0) > 0
            if valid.sum() == 0:
                continue
            auroc_list.append(roc_auc_score(yb[:, valid], pb[:, valid], average='macro'))
            auprc_list.append(average_precision_score(yb[:, valid], pb[:, valid], average='macro'))
    else:
        return {}
    def _summary(arr):
        if not arr:
            return {'mean': None, 'lo': None, 'hi': None, 'std': None, 'n': 0}
        a = np.array(arr)
        return {'mean': float(a.mean()),
                'lo':   float(np.quantile(a, alpha / 2)),
                'hi':   float(np.quantile(a, 1 - alpha / 2)),
                'std':  float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                'n':    int(len(a))}
    return {'AUROC': _summary(auroc_list), 'AUPRC': _summary(auprc_list)}


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    task_type: str,
    label_names: list[str] | None = None,
) -> dict:
    logits_np = logits.numpy()
    labels_np = labels.numpy()

    metrics = {}

    if task_type == 'multilabel':
        # sigmoid → 0.5 threshold
        probs = 1 / (1 + np.exp(-logits_np))
        preds = (probs >= 0.5).astype(int)

        # 전체 macro 지표
        valid_cols = labels_np.sum(axis=0) > 0   # 양성 샘플이 있는 클래스만
        metrics['AUROC']    = roc_auc_score(labels_np[:, valid_cols], probs[:, valid_cols], average='macro')
        metrics['AUPRC']    = average_precision_score(labels_np[:, valid_cols], probs[:, valid_cols], average='macro')
        metrics['F1_macro'] = f1_score(labels_np, preds, average='macro', zero_division=0)
        metrics['accuracy'] = accuracy_score(labels_np, preds)

        # per-label 지표
        if label_names is not None:
            per_label = {}
            for i, name in enumerate(label_names):
                col_lbl = labels_np[:, i]
                col_prb = probs[:, i]
                col_prd = preds[:, i]
                if col_lbl.sum() == 0:
                    per_label[name] = {'AUROC': None, 'AUPRC': None, 'F1': None}
                    continue
                per_label[name] = {
                    'AUROC': float(roc_auc_score(col_lbl, col_prb)),
                    'AUPRC': float(average_precision_score(col_lbl, col_prb)),
                    'F1'   : float(f1_score(col_lbl, col_prd, zero_division=0)),
                }
            metrics['per_label'] = per_label

    elif task_type == 'binary':
        # train/evaluate에서 이미 squeeze(-1) 적용 → logits_np 는 [B]
        logits_1d = logits_np.ravel()
        probs     = 1 / (1 + np.exp(-logits_1d))
        preds     = (probs >= 0.5).astype(int)
        labels_1d = labels_np.ravel().astype(int)
        n_unique  = len(np.unique(labels_1d))

        metrics['accuracy']  = accuracy_score(labels_1d, preds)
        metrics['precision'] = precision_score(labels_1d, preds, zero_division=0)
        metrics['recall']    = recall_score(labels_1d, preds, zero_division=0)
        metrics['F1']        = f1_score(labels_1d, preds, zero_division=0)
        metrics['AUROC']     = roc_auc_score(labels_1d, probs) if n_unique > 1 else 0.5
        metrics['AUPRC']     = average_precision_score(labels_1d, probs) if n_unique > 1 else 0.0

    else:  # multiclass
        preds = np.argmax(logits_np, axis=1)
        exp_l = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        n_unique = len(np.unique(labels_np))
        metrics['accuracy']    = accuracy_score(labels_np, preds)
        metrics['F1_macro']    = f1_score(labels_np, preds, average='macro', zero_division=0)
        metrics['F1_weighted'] = f1_score(labels_np, preds, average='weighted', zero_division=0)
        if n_unique > 1:
            metrics['AUROC'] = roc_auc_score(
                labels_np, probs, average='macro',
                multi_class='ovr', labels=list(range(probs.shape[1]))
            )

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# 단일 태스크 학습 + 평가
# ──────────────────────────────────────────────────────────────────────────────
def run_task(
    task_name: str,
    task_type: str,
    train_ds: EmbeddingDataset,
    val_ds:   EmbeddingDataset,
    test_ds:  EmbeddingDataset,
    args,
    device: torch.device,
) -> dict:
    print(f"\n{'─'*60}")
    print(f"  Task: {task_name}  [{task_type}]")
    print(f"{'─'*60}")

    input_dim   = train_ds[0][0].shape[0]
    label_names = train_ds.label_names   # multilabel일 때 진단명 리스트

    # num_classes 추론
    if task_type == 'multilabel':
        num_classes = train_ds[0][1].shape[0]
    elif task_type == 'binary':
        num_classes = 1
    else:
        num_classes = len({ds[1].item() for ds in train_ds})

    print(f"  input_dim={input_dim}, num_classes={num_classes}, "
          f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # ── DataLoader ───────────────────────────────────────────────────────────
    sampler = (make_weighted_sampler(train_ds)
               if args.class_balance and task_type == 'binary' else None)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=sampler, shuffle=(sampler is None),
        num_workers=4, pin_memory=True,
    )
    val_loader  = DataLoader(val_ds,  batch_size=args.batch_size * 2, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4)

    # ── 모델 ─────────────────────────────────────────────────────────────────
    model = LinearClassifier(input_dim, num_classes, args.dropout).to(device)

    # ── 손실 함수 ─────────────────────────────────────────────────────────────
    if task_type == 'multilabel':
        criterion = nn.BCEWithLogitsLoss()
    elif task_type == 'binary':
        pos_count = sum(float(lbl.item()) for lbl in train_ds.labels)
        neg_count = len(train_ds) - pos_count
        pos_weight = torch.tensor([neg_count / max(pos_count, 1)], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── 학습 루프 ─────────────────────────────────────────────────────────────
    best_val_auroc = -1.0
    best_state     = None
    no_improve     = 0
    history        = []

    for epoch in range(1, args.epochs + 1):
        train_loss  = train_epoch(model, train_loader, optimizer, criterion, device, task_type)
        val_metrics = evaluate(model, val_loader, criterion, device, task_type)
        scheduler.step()

        monitor_key = 'AUROC' if 'AUROC' in val_metrics else ('F1' if 'F1' in val_metrics else 'F1_macro')
        val_score   = val_metrics.get(monitor_key, 0.0)

        row = {'epoch': epoch, 'train_loss': train_loss}
        row.update({k: v for k, v in val_metrics.items() if k != 'per_label'})
        history.append(row)

        if epoch % 5 == 0 or epoch == 1:
            m_str = '  '.join(
                f"{k}={v:.4f}" for k, v in val_metrics.items()
                if k not in ('per_label',) and isinstance(v, float)
            )
            print(f"  [Epoch {epoch:3d}/{args.epochs}] train_loss={train_loss:.4f}  val: {m_str}")

        if val_score > best_val_auroc:
            best_val_auroc = val_score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # ── Test ─────────────────────────────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, criterion, device, task_type, label_names,
                            bootstrap_n=getattr(args, 'bootstrap_n', 0),
                            bootstrap_seed=getattr(args, 'bootstrap_seed', args.seed))
    return {'test': test_metrics, 'best_val_auroc': best_val_auroc, 'history': history}


# ──────────────────────────────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Linear Probing on EHR Embeddings (all tasks)')

    parser.add_argument('--data_dir',    required=True,
                        help='train/ · test/ 서브폴더를 포함하는 루트 경로')
    parser.add_argument('--val_ratio',   type=float, default=0.1,
                        help='train 데이터에서 validation으로 분할할 비율')
    parser.add_argument('--seed',        type=int,   default=42)

    # 학습 하이퍼파라미터
    parser.add_argument('--epochs',      type=int,   default=50)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--weight_decay',type=float, default=1e-4)
    parser.add_argument('--batch_size',  type=int,   default=256)
    parser.add_argument('--dropout',     type=float, default=0.1)
    parser.add_argument('--patience',    type=int,   default=10)
    parser.add_argument('--class_balance', action='store_true', default=True)
    parser.add_argument('--no_class_balance', dest='class_balance', action='store_false')

    parser.add_argument('--device',      default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_result', default=None,
                        help='전체 결과 JSON 저장 경로 (선택)')
    # 특정 태스크만 실행하고 싶을 때 (기본: 전체)
    parser.add_argument('--tasks', nargs='+',
                        choices=['mortality', 'readmission', 'los', 'diagnosis'],
                        default=None, help='실행할 태스크 (미지정 시 전체)')
    parser.add_argument('--fewshot', action='store_true',
                        help='few-shot 모드 활성화 (train split에서 class별 샘플 수 제한)',default=False)
    parser.add_argument('--fewshot_shots', nargs='+', type=int, default=[1, 2, 4, 8, 16, 32],
                        help='few-shot 모드에서 사용할 class별 샷 수 리스트')
    parser.add_argument('--bootstrap_n', type=int, default=0)
    parser.add_argument('--bootstrap_seed', type=int, default=None)

    args = parser.parse_args()
    if args.bootstrap_seed is None:
        args.bootstrap_seed = args.seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    print("=" * 60)
    print("  EHR Embedding Linear Probing  (All Tasks)")
    print("=" * 60)
    print(f"  data_dir : {args.data_dir}")
    print(f"  device   : {args.device}")
    print(f"  epochs   : {args.epochs}  |  lr: {args.lr}  |  batch: {args.batch_size}")
    print()

    # 실행할 태스크 필터링
    selected_tasks = args.tasks or ['mortality', 'readmission', 'los', 'diagnosis']

    all_results: dict[str, dict] = {}
    fewshot_summary: dict[str, dict[str, dict]] = {}

    for fname, (task_type, display_name) in TASK_CONFIG.items():
        task_key = fname.replace('_records.pt', '')
        if task_key not in selected_tasks:
            continue

        train_path = os.path.join(args.data_dir, 'train', fname)
        test_path  = os.path.join(args.data_dir, 'test',  fname)
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            print(f"  [SKIP] {fname} — 파일 없음")
            continue

        if args.fewshot:
            shot_results: dict[str, dict] = {}
            for shot in sorted(set(args.fewshot_shots)):
                print(f"\n  >>> Few-shot setting: task={display_name}, shots/class={shot}")
                train_ds, val_ds, test_ds = build_datasets_from_dir(
                    args.data_dir, fname, task_type, args.val_ratio, args.seed, fewshot_n=shot
                )

                result = run_task(
                    task_name=f"{display_name} (fewshot-{shot})",
                    task_type=task_type,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    test_ds=test_ds,
                    args=args,
                    device=device,
                )
                shot_results[str(shot)] = result

                test_m = result['test']
                fewshot_summary.setdefault(task_key, {})[str(shot)] = {
                    'AUROC': test_m.get('AUROC'),
                    'AUPRC': test_m.get('AUPRC'),
                    'F1': test_m.get('F1', test_m.get('F1_macro')),
                    'accuracy': test_m.get('accuracy'),
                }

            all_results[task_key] = {'fewshot': shot_results}
        else:
            train_ds, val_ds, test_ds = build_datasets_from_dir(
                args.data_dir, fname, task_type, args.val_ratio, args.seed
            )

            result = run_task(
                task_name=display_name,
                task_type=task_type,
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                args=args,
                device=device,
            )
            all_results[task_key] = result

    # ── 전체 요약 출력 ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  [FINAL SUMMARY]")
    print("=" * 60)
    summary_keys = {'binary': ['AUROC', 'AUPRC', 'F1', 'accuracy'],
                    'multilabel': ['AUROC', 'AUPRC', 'F1_macro', 'accuracy']}

    for fname, (task_type, display_name) in TASK_CONFIG.items():
        task_key = fname.replace('_records.pt', '')
        if task_key not in all_results:
            continue

        if args.fewshot:
            print(f"  [{display_name:<16s}] (few-shot)")
            for shot, m in fewshot_summary.get(task_key, {}).items():
                parts = []
                for key in summary_keys.get(task_type, ['AUROC', 'AUPRC', 'F1', 'accuracy']):
                    val = m.get(key)
                    if isinstance(val, (float, np.floating)):
                        parts.append(f"{key}={float(val):.4f}")
                print(f"    shots/class={shot:<4s}  " + '  '.join(parts))
        else:
            test_m = all_results[task_key]['test']
            keys   = summary_keys.get(task_type, list(test_m.keys()))
            row    = '  '.join(f"{k}={test_m[k]:.4f}" for k in keys if k in test_m)
            print(f"  [{display_name:<16s}] {row}")

            # diagnosis per-label 출력
            if task_type == 'multilabel' and 'per_label' in test_m:
                for lname, lm in test_m['per_label'].items():
                    if lm['AUROC'] is None:
                        continue
                    print(f"    {lname:<20s} AUROC={lm['AUROC']:.4f}  AUPRC={lm['AUPRC']:.4f}  F1={lm['F1']:.4f}")

    print("=" * 60)

    # ── JSON 저장 ─────────────────────────────────────────────────────────────
    if args.save_result:
        def _make_serializable(obj):
            if isinstance(obj, (np.floating, float)):
                return float(obj)
            if isinstance(obj, (np.integer, int)):
                return int(obj)
            if isinstance(obj, dict):
                return {k: _make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_make_serializable(v) for v in obj]
            return obj

        save_dir = os.path.dirname(args.save_result)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save_result, 'w') as f:
            payload = {'args': vars(args), 'results': all_results}
            if args.fewshot:
                payload['fewshot_summary'] = fewshot_summary
            json.dump(_make_serializable(payload), f, indent=2)
        print(f"\n  결과 저장 완료: {args.save_result}")

    return all_results


if __name__ == '__main__':
    main()
