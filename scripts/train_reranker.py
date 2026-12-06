"""Train a one-logit reranker using saved or reproducibly sampled training pairs."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from claimtrail.reranking.datasets import (read_json, read_jsonl, write_json,
    load_dataset, ids_to_int, validate_rankings, evidence_qrels)
from claimtrail.reranking.training.sampling import eligible_claims, sample_pairs, validate_pairs
from claimtrail.reranking.training.trainer import TrainingConfig, train_model

ROOT = Path(__file__).resolve().parents[1]


def training_inputs(root, corpus):
    train, qrels = load_dataset(root, 'train', corpus)
    raw = read_jsonl(root/'data/raw/Scifact/claims_train.jsonl')
    by_id = {int(c['id']): c for c in raw}
    if any(by_id[q]['claim'] != text for q,text in train.items()) or any(evidence_qrels([by_id[q]])[q] != qrels[q] for q in train):
        raise ValueError('Raw training annotations differ from processed data')
    cited = {q: set(map(int, by_id[q]['cited_doc_ids'])) for q in train}
    assignments = read_json(root/'data/processed/split_manifest.json')['assignments']
    groups = {int(a['claim_id']): int(a['group_id']) for a in assignments}
    split_map = {int(a['claim_id']): a['split'] for a in assignments}
    if {q for q,s in split_map.items() if s=='train'} != set(train):
        raise ValueError('Train split manifest mismatch')
    all_queries = read_json(root/'data/processed/queries.json')
    external = {f'{split}:{q}': t for split in ('official_dev','official_test') for q,t in all_queries[split].items()}
    return train,qrels,cited,groups,external


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strategy',choices=['random','hard'],required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/reranking_training.json')
    p.add_argument('--resample',action='store_true',help='Rebuild pairs; otherwise reuse notebook CSV')
    p.add_argument('--train-candidates',type=Path,help='Saved train candidate rankings (query to list of IDs)')
    p.add_argument('--exclude-train-ids',type=Path,help='JSON list of predeclared training IDs to exclude with their groups; requires --resample')
    p.add_argument('--model-name-or-path');p.add_argument('--device');p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--seed',type=int);p.add_argument('--learning-rate',type=float)
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    if not args.resample and (args.train_candidates or args.exclude_train_ids):
        p.error('Sampling overrides require --resample')
    settings=read_json(args.config)
    cfg=TrainingConfig(**settings['training'])
    cfg=replace(cfg,**{k:getattr(args,k) for k in ('model_name_or_path','device','epochs','batch_size','seed','learning_rate') if getattr(args,k) is not None})
    sampling=settings['sampling']; data_dir=ROOT/'artifacts/reranking/training_data'
    from claimtrail.retrieval.factory import load_corpus
    corpus=load_corpus(ROOT)
    train,qrels,cited,groups,external=training_inputs(ROOT,corpus)
    validation,val_qrels=load_dataset(ROOT,'validation',corpus)
    calibration,_=load_dataset(ROOT,'calibration',corpus)
    if set(train)&(set(validation)|set(calibration)) or {groups[q] for q in train}&{groups[q] for q in set(validation)|set(calibration)}:
        raise ValueError('Internal split overlap')
    eligible,excluded=eligible_claims(train,qrels,groups,external,
        read_json(args.exclude_train_ids) if args.exclude_train_ids else ())
    val_candidates=ids_to_int(read_json(ROOT/'artifacts/retrieval/evaluation/validation_candidates.json'))
    if args.resample:
        if args.train_candidates:
            candidates=ids_to_int(read_json(args.train_candidates))
        else:
            from claimtrail.retrieval.factory import load_config,build_retrievers
            from claimtrail.evaluation import run_retrieval
            retriever=build_retrievers(corpus=corpus,config=load_config(ROOT),artifacts_dir=ROOT/'artifacts/retrieval',methods=('Hybrid-BM25-BGE',),device='cpu')['Hybrid-BM25-BGE']
            candidates,_=run_retrieval(search_function=retriever.search,queries=train,top_k=sampling['candidate_k'])
        validate_rankings(candidates,train,corpus,sampling['hard_k'])
        pairs=sample_pairs(corpus,qrels,cited,candidates,eligible,strategy=args.strategy,n_negatives=sampling['n_negatives'],hard_k=sampling['hard_k'],seed=sampling['seed'])
        n_negatives=sampling['n_negatives']
        provenance={'source':'resampled','sampling':sampling,'eligible_claim_ids':eligible,'excluded_train_claim_ids':excluded}
    else:
        manifest=read_json(data_dir/'sampling_config.json')
        if set(manifest['eligible_claim_ids'])!=set(eligible):
            raise ValueError('Saved sampling population differs from reconstructed population')
        pairs=pd.read_csv(data_dir/('random_negatives.csv' if args.strategy=='random' else 'hybrid_hard_negatives.csv'))
        n_negatives=manifest['negative_samples_per_claim']
        provenance={'source':'notebook_csv','sampling':manifest,'eligible_claim_ids':eligible,'excluded_train_claim_ids':excluded}
        if args.strategy=='hard' and not pairs.loc[pairs.label==0,'hybrid_rank'].between(1,manifest['hard_negative_top_k']).all():
            raise ValueError('Saved hard negatives outside hard pool')
    validate_pairs(pairs,corpus,train,qrels,cited,eligible,n_negatives)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=args.output_dir or ROOT/'artifacts/reranking/fine_tuning'/f'{args.strategy}_{stamp}'
    summary=train_model(cfg,pairs,corpus,train,validation,val_qrels,val_candidates,out)
    write_json(out/'sampling_config.json',provenance)
    print(summary);print('Checkpoint:',out/'best_model')

if __name__=='__main__':main()
