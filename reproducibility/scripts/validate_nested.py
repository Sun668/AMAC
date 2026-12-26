"""独立核对索引、策略轨迹、作者实现、指标及聚类区间。"""
import argparse,json,pickle,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT,sha,write_json

def reference_contract(candidates,scores,threshold,margin):
    rows=[]
    for cand,prob in zip(candidates,scores):
        held=-2;trace=[]
        for stage in range(3):
            value=int(cand[stage])
            if stage==2:held=value
            elif held==-2:
                if float(prob[stage])>=threshold:held=value
            elif value!=held and float(prob[stage])>=threshold+margin:held=value
            trace.append(held)
        rows.append(trace)
    return np.asarray(rows)

def independent_components(commits,gold,terminal):
    rows=[]
    for trace,label,final in zip(commits,gold,terminal):
        active=[(k,int(v)) for k,v in enumerate(trace) if v!=-2]
        before=[v for k,v in active if k<2]
        changes=sum(active[j][1]!=active[j-1][1] for j in range(1,len(active)))
        first=active[0][0]+1
        last=first
        for j in range(1,len(active)):
            if active[j][1]!=active[j-1][1]:last=active[j][0]+1
        rows.append([len(before),sum(v!=label for v in before),changes,int(trace[0]!=-2),int(bool(before)),first,int(trace[2]==final),int(trace[2]!=label),last])
    return np.asarray(rows,dtype=float)

def summarize(values):
    s=values.sum(0);n=len(values);opportunities=np.sum(3-values[:,5])
    return {'paths':n,'prefinal_commits':int(s[0]),'prefinal_errors':int(s[1]),'E':float(s[1]/s[0]) if s[0] else None,
            'R':float(s[2]/n),'C1':float(s[3]/n),'C2':float(s[4]/n),'Cs':float(s[0]/(2*n)),
            'Tf':float(s[5]/n),'terminal_identity':float(s[6]/n),'last_error':float(s[7]/n),'last_decision_stage':float(s[8]/n),
            'U':float(s[1]/s[0]+.25*s[2]/n+.05*(s[5]/n-1)) if s[0] else None,
            'reference_last_cost':float(s[7]/n+.25*s[2]/n+.05*(s[8]/n-1)),
            'Ro':float(s[2]/opportunities) if opportunities else None}

def require_equal(a,b,message):
    if not np.array_equal(a,b):raise RuntimeError(message)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--parameter-snapshot',required=True);parser.add_argument('--condition-dir',required=True);args=parser.parse_args()
    snapshot=Path(args.parameter_snapshot);cfg=json.loads(snapshot.read_text());out=Path(args.condition_dir);digest=sha(snapshot)
    result=json.loads((out/'result.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    if result['parameter_snapshot_sha256']!=digest or manifest['parameter_snapshot_sha256']!=digest:raise RuntimeError('结果未绑定冻结参数')
    for rel,h in manifest['artifacts'].items():
        if sha(out/rel)!=h:raise RuntimeError('实验产物哈希不匹配：'+rel)
    for rel,h in cfg['source']['file_hashes'].items():
        if sha(ROOT/rel)!=h:raise RuntimeError('实验源码与冻结记录不一致')
    d=np.load(ROOT/'data/processed/pooled_v1.npz',allow_pickle=False)
    folds=json.loads((ROOT/'data/processed/folds_v1.json').read_text())['folds'];collected={m:[] for m in ['H0','LR','B4','ECO_K_CA_NATIVE','ECO_K_CA_TAV']};all_ids=[];author_paths=0
    seeds=cfg['randomness']['h0_seeds'];orders=['TAV','TVA','ATV','AVT','VTA','VAT']
    for fold in folds:
        folder=out/('fold_'+str(fold['fold']));recorded=json.loads((folder/'pool_indices.json').read_text())
        if recorded!=fold:raise RuntimeError('实际分组索引与冻结分组不一致')
        gsets={k:set(d['groups'][v]) for k,v in fold['pools'].items()}
        if any(gsets[a]&gsets[b] for a in gsets for b in gsets if a!=b):raise RuntimeError('来源组发生交叉')
        a=np.load(folder/'test_paths.npz',allow_pickle=False);params=json.loads((folder/'selected_parameters.json').read_text());test=fold['pools']['test']
        require_equal(a['ids'],np.repeat(d['ids'][test],6),'评价片段身份或顺序不一致');require_equal(a['orders'],np.tile(orders,len(test)),'六顺序覆盖错误')
        all_ids.extend(a['ids'].tolist());up=np.load(folder/'upstream_predictions.npz',allow_pickle=False)
        z=np.empty_like(a['z'])
        for i,order in enumerate(orders):
            for stage in range(3):
                subset=''.join(m for m in 'TAV' if m in order[:stage+1]);z[i::6,stage]=up['test_'+subset]
        require_equal(z,a['z'],'对照未共享相同上游预测')
        candidate=np.where(z<np.float32(-.1),-1,np.where(z>np.float32(.1),1,0));terminal=candidate[:,2]
        label=d['labels'][test];gold=np.repeat(np.where(label<np.float32(-.1),-1,np.where(label>np.float32(.1),1,0)),6)
        require_equal(gold,a['gold'],'目标标签不一致')
        hvalues=[]
        for j,seed in enumerate(seeds):
            scores=a['H0_scores'][j];p=params['H0_'+str(seed)]
            if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):raise RuntimeError('正确性分数非法')
            c=reference_contract(candidate,scores,p['threshold'],p['margin']);require_equal(c,a['H0_commits'][j],'H0 独立策略核对失败');hvalues.append(independent_components(c,gold,terminal))
        collected['H0'].append(np.asarray(hvalues))
        p=params['LR'];c=reference_contract(candidate,a['LR_scores'],p['threshold'],p['margin']);require_equal(c,a['LR_commits'],'LR 独立策略核对失败');collected['LR'].append(independent_components(c,gold,terminal)[None])
        conf=np.empty(z[:,:2].shape)
        for index in np.ndindex(conf.shape):
            v=float(z[index]);conf[index]=min(1.,(-.1-v)/.9 if v<-.1 else (v-.1)/.9 if v>.1 else (.1-abs(v))/.1)
        p=params['B4'];c=reference_contract(candidate,conf,p['threshold'],p['margin']);require_equal(c,a['B4_commits'],'B4 独立策略核对失败');collected['B4'].append(independent_components(c,gold,terminal)[None])
        with (folder/'eco_model.pkl').open('rb') as handle:eco=pickle.load(handle)
        p=params['ECO'];ref=eco.reference(p['alpha'],p['beta'])
        decisions,_=ref.predict_revocable(pd.DataFrame(z),donnes=({t:np.zeros(len(z)) for t in [1,2,3]},{t:candidate[:,t-1]+2 for t in [1,2,3]}),variante='avec_cout_moindre')
        native=np.full(z.shape,-2)
        for i,seq in enumerate(decisions):
            for t,y in seq:native[i,t-1:]=y-2
        require_equal(native,a['ECO_native'],'最近邻适配器与作者实现全量核对失败');author_paths+=len(z)
        forced=native.copy();forced[:,2]=terminal;require_equal(forced,a['ECO_forced'],'强制终态适配边界错误')
        collected['ECO_K_CA_NATIVE'].append(independent_components(native,gold,terminal)[None]);collected['ECO_K_CA_TAV'].append(independent_components(forced,gold,terminal)[None])
        for method in ['H0','LR','B4','ECO_K_CA_TAV']:
            if not np.all(collected[method][-1][:,:,6]==1):raise RuntimeError('强制终态身份不一致')
    values={m:np.concatenate(parts,axis=1) for m,parts in collected.items()}
    if len(all_ids)!=6*len(d['ids']) or set(all_ids)!=set(d['ids']):raise RuntimeError('外层评价覆盖不完整')
    for method,v in values.items():
        expected=[summarize(x) for x in v]
        for left,right in zip(expected,result['conditions'][method]['seeds']):
            for key,value in left.items():
                if value is None:
                    if right[key] is not None:raise RuntimeError('未定义分母处理不一致')
                elif abs(value-right[key])>1e-10:raise RuntimeError('独立指标核对失败：'+method+'/'+key)
    groups=np.asarray([v.split('$_$')[0] for v in all_ids]);unique=sorted(set(groups));weights=np.random.default_rng(20261027).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=cfg['evaluation']['bootstrap_repetitions'])
    draws={};counts=weights@np.asarray([np.sum(groups==g) for g in unique])
    for method,v in values.items():
        grouped=np.stack([v[:,groups==g,:].sum(1) for g in unique],axis=1);totals=np.einsum('bg,sgd->bsd',weights,grouped,optimize=True)
        draws[method]={'E':np.mean(totals[:,:,1]/totals[:,:,0],axis=1),'R':np.mean(totals[:,:,2]/counts[:,None],axis=1)}
    for comparator in ['B4','LR','ECO_K_CA_TAV']:
        for field in ['E','R']:
            ci=np.quantile(draws[comparator][field]-draws['H0'][field],[.025,.975]);reported=result['paired_source_group_differences'][comparator+'-H0'][field]['ci95']
            if not np.allclose(ci,reported,rtol=0,atol=1e-10):raise RuntimeError('来源组区间独立核对失败')
    effect=result['paired_source_group_differences']['B4-H0']['E']
    checks={'source_and_artifact_hashes':True,'all_four_pools_group_disjoint':True,'all_clips_six_orders_once':True,'upstream_predictions_shared':True,'independent_policy_metrics':True,'full_author_adapter_equivalence':True,'independent_group_bootstrap':True,'forced_terminal_identity':True}
    write_json(out/'validator.json',{'status':'passed','parameter_snapshot_sha256':digest,'checks':checks,'author_reference_paths_checked':author_paths,'errors':[]})
    write_json(out/'decision.json',{'status':'completed_valid','parameter_snapshot_sha256':digest,'valid_result':True,'primary_error_gate_passed':effect['estimate']>=.02 and effect['ci95'][0]>0,'scope':result['scope'],'no_retuning_after_test':True})
    print(json.dumps({'code':0,'message':'来源隔离及对照实验独立校验通过','paths':author_paths},ensure_ascii=False))

if __name__=='__main__':main()
