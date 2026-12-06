"""Supervised BCE fine-tuning; select checkpoints only on internal validation."""
from dataclasses import dataclass, asdict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import math
import random
import numpy as np
import pandas as pd
from ..datasets import write_json, validate_rankings
from ..cross_encoder import resolve_device
from ..evaluation import metric_dict


@dataclass(frozen=True)
class TrainingConfig:
    model_name_or_path: str = 'cross-encoder/ms-marco-MiniLM-L6-v2'
    epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 16
    max_length: int = 512
    learning_rate: float = 2e-5
    weight_decay: float = .01
    warmup_ratio: float = .10
    max_grad_norm: float = 1.
    seed: int = 42
    precision: str = 'auto'
    device: str = 'auto'
    candidate_k: int = 30

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.epochs,self.batch_size,self.eval_batch_size,self.max_length,self.candidate_k)):
            raise ValueError('Invalid training integer parameter')
        if self.candidate_k < 10 or self.max_length < 4 or not self.model_name_or_path:
            raise ValueError('Invalid model or evaluation depth')
        if self.precision not in {'auto','bf16','fp32'} or not 0 <= self.warmup_ratio <= 1:
            raise ValueError('Invalid precision or warmup')
        if not all(math.isfinite(v) for v in (self.learning_rate,self.weight_decay,self.max_grad_norm)) or self.learning_rate <= 0 or self.weight_decay < 0 or self.max_grad_norm <= 0:
            raise ValueError('Invalid optimizer parameters')


def select_checkpoint(history):
    """First maximum validation nDCG, as in notebook 03."""
    if not history or not all(math.isfinite(row['val_ndcg_10']) for row in history):
        raise ValueError('Invalid validation history')
    return max(history, key=lambda row: row['val_ndcg_10'])['epoch']


def train_model(config, pairs, corpus, train_queries, validation_queries, validation_qrels, validation_candidates, output_dir):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    if set(train_queries) & set(validation_queries):
        raise ValueError('Training and validation IDs overlap')
    if not len(pairs) or not set(pairs.claim_id) <= set(train_queries) or not set(pairs.doc_id) <= set(corpus):
        raise ValueError('Invalid training pairs')
    validate_rankings(validation_candidates, validation_queries, corpus, config.candidate_k)
    if set(validation_queries) != set(validation_qrels):
        raise ValueError('Validation qrels mismatch')
    if not any(any(r > 0 for r in docs.values()) for docs in validation_qrels.values()):
        raise ValueError('No evaluable validation claims')
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config.seed)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported() and config.precision != 'fp32'
    if config.precision == 'bf16' and not use_bf16:
        raise RuntimeError('BF16 unavailable')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(config.model_name_or_path).to(device=device,dtype=torch.float32)
    if model.config.num_labels != 1:
        raise ValueError('Expected a one-logit relevance model')
    examples = [(train_queries[q], corpus[d], float(y)) for q,d,y in pairs[['claim_id','doc_id','label']].itertuples(index=False,name=None)]
    def tokenize(qs, docs):
        return tokenizer(list(qs), list(docs), padding=True, truncation=True,max_length=config.max_length,return_tensors='pt')
    def collate(batch):
        qs, docs, ys = zip(*batch)
        return tokenize(qs, docs), torch.tensor(ys,dtype=torch.float32)
    def move(inputs):
        return {k:v.to(device) for k,v in inputs.items()}
    loader = DataLoader(examples,batch_size=config.batch_size,shuffle=True,generator=torch.Generator().manual_seed(config.seed),num_workers=0,collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    steps = len(loader)*config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,num_warmup_steps=math.ceil(steps*config.warmup_ratio),num_training_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    ks = tuple(k for k in (1,3,5,10,20,30) if k <= config.candidate_k)
    @torch.inference_mode()
    def evaluate():
        model.eval(); rankings = {}
        for q,text in validation_queries.items():
            ids = validation_candidates[q][:config.candidate_k]; scores = []
            for i in range(0,len(ids),config.eval_batch_size):
                batch = ids[i:i+config.eval_batch_size]
                inputs = move(tokenize([text]*len(batch),[corpus[d] for d in batch]))
                scores.extend(model(**inputs).logits.reshape(-1).float().cpu().tolist())
            if len(scores)!=len(ids) or not np.isfinite(scores).all():
                raise ValueError('Invalid validation logits')
            rankings[q] = [ids[i] for i in np.argsort(-np.asarray(scores),kind='stable')]
        return rankings, metric_dict('validation',rankings,validation_qrels,ks)
    write_json(out/'training_config.json', {**asdict(config),'effective_precision':'bf16' if use_bf16 else 'fp32','n_training_pairs':len(pairs),'selection_split':'validation','total_steps':steps})
    pairs.to_csv(out/'training_pairs.csv',index=False)
    baseline_rankings, baseline_metrics = evaluate()
    write_json(out/'pretrained_validation_metrics.json',baseline_metrics)
    history=[]; best=-float('inf'); started=perf_counter()
    for epoch in range(1,config.epochs+1):
        model.train(); total=0.; count=0
        for inputs, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            inputs=move(inputs); labels=labels.to(device)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16) if use_bf16 else nullcontext():
                logits=model(**inputs).logits.reshape(-1)
            loss=loss_fn(logits.float(),labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm,error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            total+=loss.item()*len(labels); count+=len(labels)
        ranks, metrics=evaluate()
        value=metrics['NDCG@10']
        if not math.isfinite(value):
            raise RuntimeError('Non-finite validation metric')
        history.append({'epoch':epoch,'train_loss':total/count,'val_ndcg_10':value,**metrics})
        pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
        if value>best:
            best=value
            model.save_pretrained(out/'best_model'); tokenizer.save_pretrained(out/'best_model')
            write_json(out/'best_validation_metrics.json',metrics); write_json(out/'best_validation_rankings.json',ranks)
        print(f'Epoch {epoch}: loss={total/count:.5f}, val nDCG@10={value:.5f}',flush=True)
    summary={'best_epoch':select_checkpoint(history),'best_ndcg_10':best,'total_seconds':perf_counter()-started}
    write_json(out/'experiment_summary.json',summary)
    return summary
