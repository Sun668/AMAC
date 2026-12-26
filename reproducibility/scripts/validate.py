import argparse,json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parameter-snapshot',required=True);p.add_argument('--condition-dir',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.parameter_snapshot).read_text())
    if cfg['condition']=='nested_source_comparison':from validate_nested import main
    elif cfg['condition']=='current_go_replay':from validate_go_replay import main
    elif cfg['condition']=='information_ablation':from validate_ablation import main
    else:raise RuntimeError('未知校验条件')
    main()
