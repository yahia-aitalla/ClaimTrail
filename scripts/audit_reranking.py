"""Audit actual fine-tuning claims and evaluate frozen rankings by overlap strata."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from claimtrail.reranking.datasets import (read_json,write_json,load_dataset,verify_external_alignment,ids_to_int,validate_rankings)
from claimtrail.reranking.audit import audit_overlap
from claimtrail.reranking.evaluation import metric_dict,query_metrics,bootstrap_comparisons

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sampling-config',type=Path,default=ROOT/'artifacts/reranking/training_data/sampling_config.json')
    p.add_argument('--rankings-file',type=Path,default=ROOT/'artifacts/reranking/evaluation/beir_scifact/test_rankings.json')
    p.add_argument('--threshold',type=float,default=.70)
    p.add_argument('--reference',default='Hybrid')
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    from claimtrail.retrieval.factory import load_corpus
    corpus=load_corpus(ROOT)
    train,train_qrels=load_dataset(ROOT,'train',corpus)
    val,val_qrels=load_dataset(ROOT,'validation',corpus)
    dev,dev_qrels=load_dataset(ROOT,'official-dev',corpus)
    verify_external_alignment(ROOT,corpus)
    eligible=set(read_json(args.sampling_config)['eligible_claim_ids'])
    if not eligible or not eligible<=set(train) or eligible&set(val):
        raise ValueError('Invalid actual training population')
    train_audit,train_pairs=audit_overlap({q:train[q] for q in eligible},dev,{q:train_qrels[q] for q in eligible},dev_qrels,args.threshold)
    val_audit,val_pairs=audit_overlap(val,dev,val_qrels,dev_qrels,args.threshold)
    strata=train_audit[['claim_id','flagged','flagged_shared_positive','shared_positive_docs_any']].rename(columns={'flagged':'train_flagged'})
    strata=strata.merge(val_audit[['claim_id','flagged']].rename(columns={'flagged':'validation_flagged'}),on='claim_id',validate='one_to_one')
    strata['has_evidence']=strata.claim_id.map(lambda q:any(r>0 for r in dev_qrels[q].values()))
    strata['flagged_either']=strata.train_flagged|strata.validation_flagged
    raw=read_json(args.rankings_file)
    rankings={n:ids_to_int(r) for n,r in raw.items()}
    for r in rankings.values():validate_rankings(r,dev,corpus,30)
    rankings={n:{q:ids[:30] for q,ids in r.items()} for n,r in rankings.items()}
    if args.reference not in rankings:raise ValueError('Reference not found')
    # These are descriptive sensitivity strata, never replacements for the full benchmark.
    masks={'all':strata.has_evidence,'train_flagged':strata.has_evidence&strata.train_flagged,
        'train_not_flagged':strata.has_evidence&~strata.train_flagged,
        'train_and_validation_not_flagged':strata.has_evidence&~strata.flagged_either,
        'similar_with_shared_positive':strata.has_evidence&strata.flagged_shared_positive}
    rows=[];stats=[];counts=[]
    for name,mask in masks.items():
        ids=strata.loc[mask,'claim_id'].tolist(); counts.append({'stratum':name,'n_queries':len(ids)})
        if not ids:continue
        truth={q:dev_qrels[q] for q in ids}
        subset={n:{q:r[q] for q in ids} for n,r in rankings.items()}
        for n,r in subset.items():rows.append({'stratum':name,'model':n,'n_queries':len(ids),**metric_dict('official-dev',r,truth,(1,3,5,10,20,30))})
        if len(ids)>=2:
            pq={n:query_metrics('official-dev',r,truth) for n,r in subset.items()}
            for row in bootstrap_comparisons(pq,[(n,args.reference) for n in rankings if n!=args.reference]):stats.append({'stratum':name,**row})
    out=args.output_dir or ROOT/'artifacts/reranking/audits'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    for name,frame in [('train_overlap',train_audit),('train_flagged_pairs',train_pairs),('validation_overlap',val_audit),('validation_flagged_pairs',val_pairs),('strata',strata),('stratum_counts',pd.DataFrame(counts)),('sensitivity_metrics',pd.DataFrame(rows)),('sensitivity_bootstrap',pd.DataFrame(stats))]:frame.to_csv(out/f'{name}.csv',index=False)
    write_json(out/'audit_config.json',{'threshold':args.threshold,'tfidf_fit':'reference_only','ngram_range':[3,5],'reference_training_claims':len(eligible),'rankings_source':str(args.rankings_file),'sampling_source':str(args.sampling_config),'reference_model':args.reference,'exploratory':True})
    print(pd.DataFrame(counts).to_string(index=False)); print(pd.DataFrame(rows)[['stratum','model','NDCG@10','Recall@5']].round(5).to_string(index=False));print('Results:',out)

if __name__=='__main__':main()
