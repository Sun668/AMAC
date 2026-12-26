"""冻结协议下运行来源隔离和作者可撤销算法适配对照。"""
import argparse,copy,json,os,platform,pickle,resource,signal,sys,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import ROOT,ACTIVE,sha,write_json,base_module,trajectories,event_features,states,confidence,contract,metrics,select_contract,components,aggregate_components
from eco_adapter import EcoK,select_eco

def train_h0(base,fit_x,fit_y,stop_x,stop_y,seed,config):
    np.random.seed(seed);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    scaler=StandardScaler().fit(fit_x)
    x=torch.from_numpy(base.stable_transform(scaler,fit_x));y=torch.from_numpy(np.repeat(fit_y[:,None],2,axis=1).astype(np.float32))
    sx=torch.from_numpy(base.stable_transform(scaler,stop_x));sy=torch.from_numpy(np.repeat(stop_y[:,None],2,axis=1).astype(np.float32))
    model=base.DualHeadMLP(25,[64,32],.1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);lossfn=torch.nn.BCEWithLogitsLoss()
    rng=np.random.default_rng(seed);best=float('inf');best_state=None;stale=0;best_epoch=-1
    for epoch in range(config['epochs']):
        model.train();permutation=rng.permutation(len(x))
        for start in range(0,len(x),256):
            index=permutation[start:start+256];optimizer.zero_grad();loss=lossfn(model(x[index]),y[index]);loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():value=float(lossfn(model(sx),sy))
        if value<best-1e-6:best=value;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=10:break
    if best_state is None:raise RuntimeError('正确性模型未生成有效检查点')
    model.load_state_dict(best_state);model.eval()
    return model,scaler,{'best_epoch':best_epoch,'early_stop_loss':best}

def h0_scores(base,model,scaler,x):
    with torch.no_grad():return torch.sigmoid(model(torch.from_numpy(base.stable_transform(scaler,x))))[:,0].numpy().reshape(-1,2)

def bootstrap_summary(all_arrays,seeds,repetitions):
    ids=np.concatenate([a['ids'] for a in all_arrays]);groups=np.asarray([v.split('$_$')[0] for v in ids]);unique=sorted(set(groups));where={g:i for i,g in enumerate(unique)}
    values={}
    for method,key in [('H0','H0_commits'),('LR','LR_commits'),('B4','B4_commits'),('ECO_K_CA_NATIVE','ECO_native'),('ECO_K_CA_TAV','ECO_forced')]:
        collected=[]
        for seed_index in range(len(seeds) if method=='H0' else 1):
            collected.append(np.concatenate([components(a[key][seed_index] if method=='H0' else a[key],a['gold'],states(a['z'][:,2])) for a in all_arrays]))
        values[method]=np.asarray(collected)
    summaries={m:{'seeds':[aggregate_components(v) for v in arrays]} for m,arrays in values.items()}
    for m in summaries:
        summaries[m]['mean']={k:float(np.mean([v[k] for v in summaries[m]['seeds']])) if all(v[k] is not None for v in summaries[m]['seeds']) else None for k in summaries[m]['seeds'][0] if k!='paths'}
    for method,key in [('H0','H0_commits'),('LR','LR_commits'),('B4','B4_commits'),('ECO_K_CA_NATIVE','ECO_native'),('ECO_K_CA_TAV','ECO_forced')]:
        costs=[]
        for a in all_arrays:
            traces=a[key] if method=='H0' else a[key][None]
            for trace in traces:
                v=components(trace,a['gold'],states(a['z'][:,2]));costs.extend((v[:,7]+float(a['eval_alpha'])*v[:,8]/3+float(a['eval_beta'])*v[:,2]).tolist())
        summaries[method]['selected_native_cost_mean']=float(np.mean(costs))
    rng=np.random.default_rng(20261027);weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=repetitions)
    boot={}
    for method,arrays in values.items():
        grouped=np.zeros((len(arrays),len(unique),9))
        for seed_index,v in enumerate(arrays):
            np.add.at(grouped[seed_index],np.asarray([where[g] for g in groups]),v)
        sums=np.einsum('bg,sgd->bsd',weights,grouped,optimize=True)
        counts=np.einsum('bg,g->b',weights,np.bincount([where[g] for g in groups],minlength=len(unique)))
        if np.any(sums[:,:,0]==0):raise RuntimeError('重采样中出现零承诺分母')
        boot[method]={'E':np.mean(sums[:,:,1]/sums[:,:,0],axis=1),'R':np.mean(sums[:,:,2]/counts[:,None],axis=1)}
    differences={}
    for comparator in ['B4','LR','ECO_K_CA_TAV']:
        differences[comparator+'-H0']={field:{'estimate':summaries[comparator]['mean'][field]-summaries['H0']['mean'][field],
            'ci95':[float(x) for x in np.quantile(boot[comparator][field]-boot['H0'][field],[.025,.975])]} for field in ['E','R']}
    return {'sample_count':len(set(ids)),'paths':len(ids),'source_groups':len(unique),'conditions':summaries,'paired_source_group_differences':differences,
            'bootstrap':{'repetitions':repetitions,'seed':20261027,'unit':'source-ID-prefix group; all clips/orders retained; conditional on fitted models','multiple_comparisons':'B4-H0 E is primary; LR and ECO adapted contrasts are descriptive secondary comparisons'}}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--parameter-snapshot',required=True);parser.add_argument('--condition-dir',required=True);args=parser.parse_args()
    snapshot=Path(args.parameter_snapshot).resolve();cfg=json.loads(snapshot.read_text());digest=sha(snapshot);out=Path(args.condition_dir).resolve()
    if out.exists():raise RuntimeError('正式输出目录已存在，禁止覆盖或续跑')
    for name,expected in cfg['source']['file_hashes'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('冻结源码哈希不一致：'+name)
    for name,item in cfg['dataset']['artifacts'].items():
        if sha(ROOT/item['path'])!=item['sha256']:raise RuntimeError('冻结输入哈希不一致：'+name)
    out.mkdir(parents=True);started=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    def time_limit(*unused):raise RuntimeError('实验达到冻结时间上限')
    signal.signal(signal.SIGALRM,time_limit);signal.alarm(cfg['resources']['max_wall_seconds'])
    def progress(stage,**extra):
        elapsed=time.monotonic()-started
        if elapsed>cfg['resources']['max_wall_seconds']:raise RuntimeError('实验达到冻结时间上限')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>cfg['resources']['max_process_rss_bytes']:raise RuntimeError('实验达到冻结内存上限')
        write_json(out/'progress.json',{'stage':stage,'elapsed_seconds':elapsed,**extra});print(json.dumps({'code':0,'message':stage,**extra},ensure_ascii=False),flush=True)
    d=np.load(ROOT/'data/processed/pooled_v1.npz',allow_pickle=False);folds=json.loads((ROOT/'data/processed/folds_v1.json').read_text())['folds']
    base=base_module();arrays=[];seed_list=cfg['randomness']['h0_seeds']
    thresholds=cfg['evaluation']['threshold_grid'];margins=cfg['evaluation']['margin_grid']
    for fold in folds:
        f=fold['fold'];folder=out/f'fold_{f}';folder.mkdir();pools={k:np.asarray(v) for k,v in fold['pools'].items()};fit=pools['fit']
        progress('拟合分组上游模型',fold=f)
        other=np.concatenate([pools[k] for k in ['early_stop','selection','test']])
        train_pred,other_pred=base.grouped_ridge_predictions({m:d[m][fit] for m in 'TAV'},{m:d[m][other] for m in 'TAV'},d['labels'][fit],d['groups'][fit],10.,5,'lsqr')
        predictions={'fit':train_pred};offset=0
        for key in ['early_stop','selection','test']:
            n=len(pools[key]);predictions[key]={s:v[offset:offset+n] for s,v in other_pred.items()};offset+=n
        paths={k:trajectories(d['ids'][idx],d['labels'][idx],predictions[k]) for k,idx in pools.items()}
        features={k:event_features(p) for k,p in paths.items()};targets={k:(states(p['z'][:,:2])==p['gold'][:,None]).astype(np.float32).reshape(-1) for k,p in paths.items()}
        selected={};test=paths['test'];test_arrays={k:v for k,v in test.items()};h0_all=[];h0_scores_all=[];model_states={}
        for seed in seed_list:
            progress('训练正确性模型',fold=f,seed=seed)
            model,scaler,training=train_h0(base,features['fit'],targets['fit'],features['early_stop'],targets['early_stop'],seed,cfg['training'])
            choice=select_contract(paths['selection'],h0_scores(base,model,scaler,features['selection']),thresholds,margins)
            scores=h0_scores(base,model,scaler,features['test']);commits=contract(states(test['z']),scores,choice['threshold'],choice['margin'])
            h0_all.append(commits);h0_scores_all.append(scores);selected['H0_'+str(seed)]={**choice,'training':training}
            model_states[str(seed)]={'state_dict':model.state_dict(),'scaler_mean':scaler.mean_,'scaler_scale':scaler.scale_}
        test_arrays['H0_commits']=np.asarray(h0_all);test_arrays['H0_scores']=np.asarray(h0_scores_all)
        lr_scaler=StandardScaler().fit(features['fit'][:,ACTIVE]);lr=LogisticRegression(C=1,max_iter=2000,random_state=0).fit(lr_scaler.transform(features['fit'][:,ACTIVE]),targets['fit'])
        lr_selection=lr.predict_proba(lr_scaler.transform(features['selection'][:,ACTIVE]))[:,1].reshape(-1,2)
        choice=select_contract(paths['selection'],lr_selection,thresholds,margins);selected['LR']=choice
        lr_test=lr.predict_proba(lr_scaler.transform(features['test'][:,ACTIVE]))[:,1].reshape(-1,2)
        test_arrays['LR_scores']=lr_test;test_arrays['LR_commits']=contract(states(test['z']),lr_test,choice['threshold'],choice['margin'])
        choice=select_contract(paths['selection'],confidence(paths['selection']['z'][:,:2]),thresholds,margins);selected['B4']=choice
        test_arrays['B4_commits']=contract(states(test['z']),confidence(test['z'][:,:2]),choice['threshold'],choice['margin'])
        progress('拟合最近邻方法适配器',fold=f)
        ecos={k:EcoK(k).fit(paths['fit']['z'],paths['fit']['gold']) for k in cfg['models']['eco']['clusters']}
        choice=select_eco(paths['selection'],ecos,cfg['models']['eco']['alpha_grid'],cfg['models']['eco']['beta_grid']);selected['ECO']=choice
        eco=ecos[choice['clusters']];projected=eco.project(test['z'])
        test_arrays['eval_alpha']=np.asarray(choice['alpha']);test_arrays['eval_beta']=np.asarray(choice['beta'])
        test_arrays['ECO_native']=eco.predict_projected(projected,choice['alpha'],choice['beta'])
        test_arrays['ECO_forced']=eco.predict_projected(projected,choice['alpha'],choice['beta'],True)
        with (folder/'eco_model.pkl').open('wb') as handle:pickle.dump(eco,handle,protocol=4)
        with (folder/'lr_model.pkl').open('wb') as handle:pickle.dump((lr_scaler,lr),handle,protocol=4)
        torch.save(model_states,folder/'h0_models.pt');np.savez_compressed(folder/'test_paths.npz',**test_arrays)
        np.savez_compressed(folder/'upstream_predictions.npz',**{key+'_'+s:v for key,pred in predictions.items() for s,v in pred.items()})
        write_json(folder/'selected_parameters.json',selected);write_json(folder/'pool_indices.json',fold)
        arrays.append(test_arrays);progress('单折完成',fold=f)
    summary=bootstrap_summary(arrays,seed_list,cfg['evaluation']['bootstrap_repetitions'])
    summary.update({'schema':'amac-nested-source-comparison-v1','status':'completed_unvalidated','run_id':cfg['run_id'],'parameter_snapshot_sha256':digest,
        'external_api_usd':0,'elapsed_seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'scope':'Retrospective source-ID-prefix grouped validation and author Economy-K implementation adaptation; not a speaker-independent benchmark or original Economy-gamma replication.'})
    write_json(out/'result.json',summary)
    progress('运行完成，等待独立校验')
    manifest={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    write_json(out/'manifest.json',{'parameter_snapshot_sha256':digest,'artifacts':manifest});signal.alarm(0)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'code':1,'message':'实验执行失败，已保留现有输出','exception_type':type(exc).__name__},ensure_ascii=False),file=sys.stderr);raise
