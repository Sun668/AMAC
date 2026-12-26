"""只做输入身份、池化和分组；不计算方法性能。"""
import gc,json,pickle,time
import numpy as np
from sklearn.model_selection import GroupKFold
from common import ROOT,DATA_SHA,sha,base_module,write_json

def main():
    source=ROOT/'data/processed/unaligned.pkl'
    if sha(source)!=DATA_SHA:raise RuntimeError('原始处理后特征哈希不匹配')
    dest=ROOT/'data/processed/pooled_v1.npz'
    if dest.exists():raise RuntimeError('池化输出已存在，禁止覆盖')
    base=base_module()
    with source.open('rb') as f:data=pickle.load(f)
    parts={m:[] for m in 'TAV'};ids=[];labels=[];splits=[]
    for split in ['train','valid','test']:
        part=data.pop(split);ids.extend(np.asarray(part['id']).astype(str));labels.extend(np.asarray(part['regression_labels'],dtype=np.float32));splits.extend([split]*len(part['id']))
        for m,k in [('T','text'),('A','audio'),('V','vision')]:parts[m].append(base.pool_modality(part.pop(k)))
        del part;gc.collect()
    ids=np.asarray(ids);labels=np.asarray(labels,dtype=np.float32);groups=np.asarray([base.source_group(x) for x in ids])
    if len(set(ids))!=len(ids):raise RuntimeError('片段 ID 不唯一')
    folds=[]
    for fold,(train,test) in enumerate(GroupKFold(n_splits=5).split(ids,labels,groups)):
        inner={group:int(__import__('hashlib').sha256(('amac-inner-v1:'+str(fold)+':'+group).encode()).hexdigest()[:8],16)%100 for group in set(groups[train])}
        pools={'fit':[int(i) for i in train if inner[groups[i]]<70],
               'early_stop':[int(i) for i in train if 70<=inner[groups[i]]<85],
               'selection':[int(i) for i in train if inner[groups[i]]>=85],
               'test':[int(i) for i in test]}
        gsets={k:set(groups[v]) for k,v in pools.items()}
        if any(len(v)<5 for v in gsets.values()):raise RuntimeError('分组池数量不足')
        if any(gsets[a]&gsets[b] for a in gsets for b in gsets if a!=b):raise RuntimeError('来源组交叉污染')
        folds.append({'fold':fold,'pools':pools,'groups':{k:sorted(v) for k,v in gsets.items()}})
    np.savez_compressed(dest,ids=ids,labels=labels,groups=groups,original_split=np.asarray(splits),**{m:np.concatenate(v) for m,v in parts.items()})
    write_json(ROOT/'data/processed/folds_v1.json',{'schema':'amac-nested-source-folds-v1','dataset_sha256':DATA_SHA,'sample_count':len(ids),'group_count':len(set(groups)),'group_definition':'ID prefix before $_$; not verified speaker/environment identity','folds':folds})
    write_json(ROOT/'reports/prepared_data.json',{'status':'input_prepared_no_performance_evaluation','dataset_sha256':DATA_SHA,'pooled_sha256':sha(dest),'folds_sha256':sha(ROOT/'data/processed/folds_v1.json'),'sample_count':len(ids),'group_count':len(set(groups)),'pool_counts':[{k:len(v) for k,v in f['pools'].items()} for f in folds]})
    print(json.dumps({'code':0,'message':'池化输入和五折隔离分组已准备','clips':len(ids),'groups':len(set(groups))},ensure_ascii=False))

if __name__=='__main__':main()
