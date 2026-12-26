import argparse,json,subprocess,time,os
from pathlib import Path
from common import ROOT,sha,write_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--parameter-snapshot',required=True);parser.add_argument('--condition-dir',required=True);args=parser.parse_args()
    snapshot=Path(args.parameter_snapshot);cfg=json.loads(snapshot.read_text());out=Path(args.condition_dir)
    if out.exists():raise RuntimeError('回放输出已存在，禁止覆盖')
    for rel,h in cfg['source']['file_hashes'].items():
        if sha(ROOT/rel)!=h:raise RuntimeError('冻结源码哈希不匹配')
    for artifact in cfg['dataset']['artifacts'].values():
        if sha(ROOT/artifact['path'])!=artifact['sha256']:raise RuntimeError('冻结回放输入不匹配')
    binary=ROOT/cfg['models']['binary_path']
    if sha(binary)!=cfg['models']['binary_sha256']:raise RuntimeError('Go 执行文件哈希不匹配')
    out.mkdir(parents=True);started=time.monotonic()
    proc=subprocess.run([str(binary),'--input',str(ROOT/cfg['dataset']['replay_path']),'--output',str(out/'go_output.jsonl')],capture_output=True,text=True,timeout=cfg['resources']['max_wall_seconds'])
    (out/'execution_stdout.txt').write_text(proc.stdout);(out/'execution_stderr.txt').write_text(proc.stderr)
    if proc.returncode:raise RuntimeError('Go 回放执行失败，已保留输出')
    counts=json.loads(proc.stdout.strip())
    result={'schema':'amac-current-go-reconstructed-replay-v1','status':'completed_unvalidated','run_id':cfg['run_id'],'parameter_snapshot_sha256':sha(snapshot),'input_sha256':sha(ROOT/cfg['dataset']['replay_path']),
            'sessions':counts['sessions'],'observations':counts['observations'],'elapsed_seconds':time.monotonic()-started,'external_api_usd':0,'input_kind':cfg['dataset']['input_kind']}
    write_json(out/'result.json',result);write_json(out/'progress.json',{'stage':'回放执行完成，等待独立状态和动作校验'})
    write_json(out/'manifest.json',{'parameter_snapshot_sha256':sha(snapshot),'artifacts':{str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps({'code':0,'message':'当前 Go 回放执行完成，等待独立校验'},ensure_ascii=False))

if __name__=='__main__':main()
