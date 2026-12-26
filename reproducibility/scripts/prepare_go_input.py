import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,sha,write_json,states

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source-condition',required=True);args=parser.parse_args();source=Path(args.source_condition)
    decision=json.loads((source/'decision.json').read_text())
    if not decision.get('valid_result'):raise RuntimeError('上游实验未通过独立校验')
    target=ROOT/'data/replay/nested_lr_v1.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
    files={};n=0;clips=set();names={-1:'negative',0:'neutral',1:'positive'}
    with target.open('x') as output:
        for folder in sorted(source.glob('fold_*')):
            a=np.load(folder/'test_paths.npz',allow_pickle=False);p=json.loads((folder/'selected_parameters.json').read_text())['LR']
            for name in ['test_paths.npz','selected_parameters.json']:files[str((folder/name).resolve())]=sha(folder/name)
            s=states(a['z'])
            for i,(clip,order) in enumerate(zip(a['ids'],a['orders'])):
                row={'session_id':folder.name+':'+str(clip)+':'+str(order),'clip_id':str(clip),'path':str(order),'threshold':p['threshold'],'margin':p['margin'],
                     'observations':[{'modality':str(order[stage]),'provisional_state':names[int(s[i,stage])],'correctness_probability':float(a['LR_scores'][i,stage]) if stage<2 else 1.} for stage in range(3)]}
                output.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');n+=1;clips.add(str(clip))
    write_json(ROOT/'data/replay/manifest.json',{'schema':'amac-reconstructed-nested-replay-v1','input_kind':'new_nested_source_out_of_fold_LR_input; not original historical JSONL','path':str(target.relative_to(ROOT)),'sha256':sha(target),'sessions':n,'observations':n*3,'clips':len(clips),'upstream_parameter_snapshot_sha256':decision['parameter_snapshot_sha256'],'source_hashes':files})
    print(json.dumps({'code':0,'message':'新的分组外推回放输入已生成','sessions':n,'observations':n*3},ensure_ascii=False))

if __name__=='__main__':main()
