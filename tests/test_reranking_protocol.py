"""Offline protocol and training-loop checks; no model downloads."""
import json
import math
import sys
import types
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from claimtrail.reranking.datasets import (evidence_qrels, load_dataset, verify_external_alignment,
    validate_rankings, write_json)
from claimtrail.reranking.evaluation import evidence_query_metrics, metric_dict, bootstrap_comparisons
from claimtrail.reranking.training.sampling import eligible_claims, sample_pairs, validate_pairs
from claimtrail.reranking.training.trainer import TrainingConfig, select_checkpoint, train_model
from claimtrail.reranking.audit import audit_overlap


def test_evidence_labels():
    raw=[{'id':1,'cited_doc_ids':[7,8,9],'evidence':{'7':[{'label':'CONTRADICT','sentences':[0]}],'8':[{'label':'SUPPORT','sentences':[]}] }},
         {'id':2,'cited_doc_ids':[9],'evidence':{}}]
    assert evidence_qrels(raw)=={1:{7:1},2:{}}


@pytest.fixture
def tiny_project(tmp_path, monkeypatch):
    processed=tmp_path/'data/processed';processed.mkdir(parents=True)
    raw=tmp_path/'data/raw/Scifact';raw.mkdir(parents=True)
    beir=tmp_path/'data/external/beir/scifact';(beir/'qrels').mkdir(parents=True)
    corpus={7:'A\nEvidence',8:'B\nOther'}
    queries={1:'Claim A',2:'Claim B'}; qrels={1:{7:1},2:{}}
    write_json(processed/'queries.json',{'official_dev':queries,'validation':queries})
    write_json(processed/'qrels.json',{'official_dev':qrels,'validation':qrels})
    def jsonl(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    jsonl(raw/'claims_dev.jsonl',[{'id':1,'claim':'Claim A','evidence':{'7':[{'sentences':[0]}]}},{'id':2,'claim':'Claim B','evidence':{}}])
    jsonl(beir/'queries.jsonl',[{'_id':str(q),'text':t} for q,t in queries.items()])
    jsonl(beir/'corpus.jsonl',[{'_id':str(d),'title':t.split('\n')[0],'text':t.split('\n')[1]} for d,t in corpus.items()])
    (beir/'qrels/test.tsv').write_text('query-id\tcorpus-id\tscore\n1\t7\t1\n1\t8\t1\n2\t8\t1\n',encoding='utf-8')
    # Replace only the unavailable third-party BEIR reader; exercise the real
    # shared ClaimTrail loader and its integrity checks on this small fixture.
    import csv
    from functools import partial
    from claimtrail.evaluation.beir_evaluation import load_beir_scifact
    class GenericDataLoader:
        def __init__(self, data_folder):
            self.path = Path(data_folder)
        def load(self, split):
            def records(name):
                return [json.loads(line) for line in (self.path / name).read_text().splitlines()]
            docs = {r['_id']: r for r in records('corpus.jsonl')}
            all_queries = {r['_id']: r['text'] for r in records('queries.jsonl')}
            truth = {}
            with (self.path / 'qrels' / f'{split}.tsv').open() as f:
                for row in csv.DictReader(f, delimiter='\t'):
                    truth.setdefault(row['query-id'], {})[row['corpus-id']] = int(row['score'])
            return docs, {q: all_queries[q] for q in truth}, truth
    beir_module = types.ModuleType('beir')
    beir_module.util = types.SimpleNamespace(download_and_unzip=lambda *a: pytest.fail('Unexpected download'))
    loader_module = types.ModuleType('beir.datasets.data_loader')
    loader_module.GenericDataLoader = GenericDataLoader
    monkeypatch.setitem(sys.modules, 'beir', beir_module)
    monkeypatch.setitem(sys.modules, 'beir.datasets', types.ModuleType('beir.datasets'))
    monkeypatch.setitem(sys.modules, 'beir.datasets.data_loader', loader_module)
    monkeypatch.setattr('claimtrail.reranking.datasets.load_beir_scifact',
                        partial(load_beir_scifact, expected_corpus_size=2, expected_query_count=2))
    return tmp_path, corpus, queries, qrels


def test_distinct_relevance_protocols(tiny_project):
    root,corpus,queries,qrels=tiny_project
    assert load_dataset(root,'official-dev',corpus)==(queries,qrels)
    assert load_dataset(root,'beir',corpus)==(queries,{1:{7:1,8:1},2:{8:1}})
    verify_external_alignment(root,corpus)


def test_reject_changed_corpus(tiny_project):
    root,corpus,_,_=tiny_project
    with pytest.raises(ValueError,match='Corpus text mismatch'):verify_external_alignment(root,{**corpus,7:'changed'})


def test_reject_changed_qrels(tiny_project):
    root,corpus,queries,_=tiny_project
    write_json(root/'data/processed/qrels.json',{'official_dev':{1:{8:1},2:{}}})
    with pytest.raises(ValueError,match='annotations differ'):load_dataset(root,'official-dev',corpus)


def test_reject_changed_query(tiny_project):
    root,corpus,_,_=tiny_project
    (root/'data/external/beir/scifact/queries.jsonl').write_text('{"_id":"1","text":"changed"}\n{"_id":"2","text":"Claim B"}\n')
    with pytest.raises(ValueError,match='queries differ'):verify_external_alignment(root,corpus)


@pytest.mark.parametrize('ranks,depth', [({1:[7,7],2:[7,8]},2),({1:[7,8]},2),({1:[7],2:[8]},2),({1:[7,99],2:[7,8]},2)])
def test_invalid_saved_rankings(tiny_project,ranks,depth):
    _,corpus,queries,_=tiny_project
    with pytest.raises(ValueError):validate_rankings(ranks,queries,corpus,depth)


def test_nei_filter_and_consistency():
    ranks={1:[7,8],2:[8,7]};truth={1:{8:1},2:{}}
    result=metric_dict('official-dev',ranks,truth,[1,2])
    assert result['Recall@1']==0 and result['Recall@2']==1
    assert result['NDCG@2']==pytest.approx(1/math.log2(3))
    per=evidence_query_metrics(ranks,truth,[1,2]);assert set(per)=={1}
    assert per[1]==result


def test_no_evaluable_queries():
    with pytest.raises(ValueError):metric_dict('validation',{1:[7]},{1:{}},[1])


def test_paired_ids():
    with pytest.raises(ValueError,match='identical query IDs'):
        bootstrap_comparisons({'a':{1:{'x':1}},'b':{2:{'x':1}}},[('a','b')],metrics=('x',))
    rows=bootstrap_comparisons({'a':{1:{'x':.5}},'b':{1:{'x':.1}}},[('a','b')],metrics=('x',),n_bootstrap=20)
    assert rows[0]['mean_delta']==pytest.approx(.4) and rows[0]['n_queries']==1


def test_group_exclusion():
    eligible,excluded=eligible_claims({1:'Same  text',2:'related',3:'different',4:'NEI'},
        {1:{7:1},2:{7:1},3:{8:1},4:{}},{1:1,2:1,3:3,4:4},{99:'same text'})
    assert eligible==[3] and excluded==[1,2]


@pytest.fixture
def sampling_inputs():
    return {d:str(d) for d in range(1,12)}, {1:{11:1},2:{2:1}}, {1:{1,11},2:{2,3}}, {1:list(range(1,11)),2:list(range(1,11))}, [1,2]


@pytest.mark.parametrize('strategy',['random','hard'])
def test_sampling(sampling_inputs,strategy):
    corpus,truth,cited,candidates,ids=sampling_inputs
    frame=sample_pairs(*sampling_inputs,strategy=strategy,n_negatives=4)
    validate_pairs(frame,corpus,{1:'a',2:'b'},truth,cited,ids,4)
    assert len(frame)==10
    assert pd.isna(frame.loc[(frame.claim_id==1)&(frame.doc_id==11),'hybrid_rank'].iloc[0])
    if strategy=='hard':assert frame.loc[frame.label==0,'hybrid_rank'].between(1,10).all()
    pd.testing.assert_frame_equal(frame,sample_pairs(*sampling_inputs,strategy=strategy,n_negatives=4))


def test_sampling_insufficient_pool(sampling_inputs):
    with pytest.raises(ValueError,match='Insufficient'):sample_pairs(*sampling_inputs,strategy='hard',n_negatives=10)


def test_validate_pairs_rejects_false_label(sampling_inputs):
    corpus,truth,cited,candidates,ids=sampling_inputs
    frame=sample_pairs(*sampling_inputs,strategy='hard')
    frame.loc[0,'label']=0
    with pytest.raises(ValueError):validate_pairs(frame,corpus,{1:'a',2:'b'},truth,cited,ids,4)


def test_overlap_flags():
    summary,pairs=audit_overlap({1:'Vitamin D reduces infections',2:'Protein synthesis in cells'},
        {7:'Vitamin D reduces infections',8:'Aircraft engines'},{1:{10:1},2:{20:1}},{7:{10:1},8:{10:1}})
    result=summary.set_index('claim_id')
    assert result.loc[7,'exact_text'] and result.loc[7,'flagged_shared_positive']
    assert not result.loc[8,'flagged'] and result.loc[8,'shared_positive_docs_any']==1
    assert len(pairs)==1


def test_checkpoint_ties():
    assert select_checkpoint([{'epoch':1,'val_ndcg_10':.8},{'epoch':2,'val_ndcg_10':.8}])==1


@pytest.mark.parametrize('kwargs',[{'epochs':0},{'learning_rate':0},{'candidate_k':5},{'precision':'fp16'}])
def test_invalid_training_config(kwargs):
    with pytest.raises(ValueError):TrainingConfig(**kwargs)


def test_cpu_training_loop(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    # Tiny local model exercises real autograd/AdamW; no HF weights or network.
    class Tokenizer:
        def __call__(self,qs,docs,**kw):
            return {'input_ids':torch.tensor([[float('evidence' in d)] for d in docs])}
        def save_pretrained(self,out):Path(out,'tokenizer.json').write_text('{}')
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.layer=torch.nn.Linear(1,1);self.config=types.SimpleNamespace(num_labels=1)
        def forward(self,input_ids):return types.SimpleNamespace(logits=self.layer(input_ids))
        def save_pretrained(self,out):
            Path(out).mkdir(exist_ok=True);torch.save(self.state_dict(),Path(out,'weights.pt'))
    fake=types.ModuleType('transformers')
    fake.AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:Tokenizer())
    fake.AutoModelForSequenceClassification=types.SimpleNamespace(from_pretrained=lambda *a,**k:Model())
    fake.get_linear_schedule_with_warmup=lambda opt,**kw:torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
    monkeypatch.setitem(sys.modules,'transformers',fake)
    corpus={d:('evidence' if d==1 else 'other') for d in range(1,11)}
    pairs=pd.DataFrame({'claim_id':[1,1],'doc_id':[1,2],'label':[1,0]})
    out=tmp_path/'experiment'
    result=train_model(TrainingConfig(epochs=2,device='cpu',batch_size=2,candidate_k=10),pairs,corpus,{1:'train'}, {2:'val'}, {2:{1:1}},{2:list(corpus)},out)
    assert result['best_epoch'] in {1,2}
    assert (out/'best_model/weights.pt').is_file()
    assert len(pd.read_csv(out/'training_history.csv'))==2
    assert set(json.loads((out/'best_validation_rankings.json').read_text()))=={'2'}
    with pytest.raises(FileExistsError):train_model(TrainingConfig(device='cpu',candidate_k=10),pairs,corpus,{1:'train'},{2:'val'},{2:{1:1}},{2:list(corpus)},out)
