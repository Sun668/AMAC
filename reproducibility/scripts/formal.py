import argparse,json,sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parameter-snapshot',required=True);p.add_argument('--condition-dir',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.parameter_snapshot).read_text())
    if cfg['condition']=='nested_source_comparison':from run_nested import main
    elif cfg['condition']=='current_go_replay':from run_go_replay import main
    elif cfg['condition']=='information_ablation':from run_ablation import main
    else:raise RuntimeError('未知正式实验条件')
    main()
