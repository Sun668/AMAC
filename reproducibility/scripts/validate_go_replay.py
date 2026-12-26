import argparse,collections,itertools,json,math
from pathlib import Path
from common import ROOT,sha,write_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--parameter-snapshot',required=True);parser.add_argument('--condition-dir',required=True);args=parser.parse_args()
    snapshot=Path(args.parameter_snapshot);cfg=json.loads(snapshot.read_text());out=Path(args.condition_dir);digest=sha(snapshot)
    result=json.loads((out/'result.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    if result['parameter_snapshot_sha256']!=digest or manifest['parameter_snapshot_sha256']!=digest:raise RuntimeError('回放结果未绑定冻结参数')
    for rel,h in manifest['artifacts'].items():
        if sha(out/rel)!=h:raise RuntimeError('回放输出哈希不匹配')
    input_path=ROOT/cfg['dataset']['replay_path']
    if sha(input_path)!=result['input_sha256']:raise RuntimeError('回放输入被改变')
    sessions=set();clips=collections.defaultdict(set);actions=collections.Counter();observations=0
    with input_path.open() as fi,(out/'go_output.jsonl').open() as fo:
        for line,response in itertools.zip_longest(fi,fo):
            if line is None or response is None:raise RuntimeError('输入输出记录数不一致')
            row=json.loads(line);actual=json.loads(response);sid=row['session_id']
            if sid in sessions or actual['session_id']!=sid or actual['code']!=0:raise RuntimeError('会话重复或响应错误')
            sessions.add(sid);clips[row['clip_id']].add(row['path']);held=None;seen=[]
            tau=float(row['threshold']);delta=float(row['margin'])
            if not (0<=tau<=1 and 0<=delta and tau+delta<=1):raise RuntimeError('输入阈值非法')
            if len(row['observations'])!=3 or len(actual['responses'])!=3:raise RuntimeError('观察数错误')
            for stage,(obs,raw) in enumerate(zip(row['observations'],actual['responses'])):
                candidate=obs['provisional_state'];prob=float(obs['correctness_probability']);modality=obs['modality']
                if modality in seen or modality not in 'TAV' or not math.isfinite(prob) or not 0<=prob<=1:raise RuntimeError('回放观察非法')
                seen.append(modality);previous=held
                if stage==2:held=candidate
                elif previous is None and prob>=tau:held=candidate
                elif previous is not None and previous!=candidate and prob>=tau+delta:held=candidate
                action='WAIT' if held is None else 'COMMIT' if previous is None else 'HOLD' if held==previous else 'REVISE'
                expected={'action':action,'provisional_state':candidate,'committed_state':held,'seen_modalities':seen.copy(),'final':stage==2}
                if raw['code']!=0 or not raw['message'] or raw['decision']!=expected:raise RuntimeError('当前 Go 状态或动作与独立参照不一致')
                actions[action]+=1;observations+=1
            if held!=row['observations'][2]['provisional_state']:raise RuntimeError('终态身份错误')
    order_set={'TAV','TVA','ATV','AVT','VTA','VAT'}
    if any(v!=order_set for v in clips.values()) or len(sessions)!=6*len(clips):raise RuntimeError('六顺序覆盖错误')
    if set(actions)!= {'WAIT','COMMIT','HOLD','REVISE'}:raise RuntimeError('四种动作未全部覆盖')
    if len(sessions)!=cfg['dataset']['sessions'] or observations!=cfg['dataset']['observations']:raise RuntimeError('冻结样本数量不一致')
    report={'status':'passed','parameter_snapshot_sha256':digest,'sessions':len(sessions),'observations':observations,'clips':len(clips),'action_counts':dict(actions),'state_mismatches':0,'action_mismatches':0,'final_identity':1.,'errors':[],
            'scope':'Current release verified on newly reconstructed source-group-out-of-fold LR trajectories; not an exact replay of historical JSONL.'}
    write_json(out/'validator.json',report);write_json(out/'decision.json',{'status':'completed_valid','valid_result':True,'parameter_snapshot_sha256':digest,'scope':report['scope']})
    print(json.dumps({'code':0,'message':'当前 Go 全量状态及四动作独立校验通过','sessions':len(sessions),'observations':observations},ensure_ascii=False))

if __name__=='__main__':main()
