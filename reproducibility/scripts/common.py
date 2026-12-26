import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDERS = ('TAV','TVA','ATV','AVT','VTA','VAT')
ACTIVE = (0,1,8,9,10,11,12,13,14)
NONE = -2
DATA_SHA = 'c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def base_module():
    path=ROOT/'scripts/legacy_base.py'
    spec=importlib.util.spec_from_file_location('historical_amac_base',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def states(z):
    return np.where(np.asarray(z)<-.1,-1,np.where(np.asarray(z)>.1,1,0)).astype(np.int8)

def confidence(z):
    z=np.asarray(z)
    return np.minimum(1,np.where(z<-.1,(-.1-z)/.9,np.where(z>.1,(z-.1)/.9,(.1-np.abs(z))/.1)))

def trajectories(ids,labels,predictions):
    n=len(ids);z=np.empty((n,6,3),dtype=np.float32)
    for j,order in enumerate(ORDERS):
        for stage in range(3):
            subset=''.join(m for m in 'TAV' if m in order[:stage+1])
            z[:,j,stage]=predictions[subset]
    return {'ids':np.repeat(np.asarray(ids).astype(str),6),'orders':np.tile(ORDERS,n),
            'gold':np.repeat(states(labels),6),'z':z.reshape(-1,3)}

def event_features(paths):
    z=paths['z'][:,:2]; x=np.zeros((len(z),2,25),dtype=np.float32)
    x[:,:,0]=z;x[:,:,1]=np.abs(z);x[:,:,8]=np.asarray([0,.5])
    for i,order in enumerate(paths['orders']):
        for stage in range(2):
            x[i,stage,9:12]=[m in order[:stage+1] for m in 'TAV']
    s=states(z)
    for j,state in enumerate([-1,0,1]):x[:,:,12+j]=s==state
    return x.reshape(-1,25)

def contract(s,scores,tau,margin):
    s=np.asarray(s);scores=np.asarray(scores,dtype=np.float64)
    out=np.full(s.shape,NONE,dtype=np.int8);held=np.full(len(s),NONE,dtype=np.int8)
    for stage in range(2):
        commit=(held==NONE)&(scores[:,stage]>=tau)
        revise=(held!=NONE)&(s[:,stage]!=held)&(scores[:,stage]>=tau+margin)
        held[commit|revise]=s[commit|revise,stage];out[:,stage]=held
    out[:,2]=s[:,2]
    return out

def components(commits,gold,final_states):
    c=np.asarray(commits);gold=np.asarray(gold)
    present=c!=NONE;pre=present[:,:2]
    revisions=((present[:,0]&present[:,1]&(c[:,0]!=c[:,1])).astype(int)+
               (present[:,1]&present[:,2]&(c[:,1]!=c[:,2])).astype(int)+
               ((~present[:,1])&present[:,0]&present[:,2]&(c[:,0]!=c[:,2])).astype(int))
    first=np.where(present[:,0],1,np.where(present[:,1],2,3))
    last=np.where(present[:,0]&((~present[:,1])|(c[:,1]==c[:,0]))&((~present[:,2])|(c[:,2]==c[:,0])),1,
                  np.where(present[:,1]&((~present[:,2])|(c[:,2]==c[:,1])),2,3))
    return np.column_stack((pre.sum(1),(pre&(c[:,:2]!=gold[:,None])).sum(1),revisions,
        present[:,0],pre.any(1),first,c[:,2]==final_states,c[:,2]!=gold,last)).astype(float)

def aggregate_components(v):
    totals=np.asarray(v).sum(axis=0);n=len(v);commits=totals[0]
    return {'paths':n,'prefinal_commits':int(commits),'prefinal_errors':int(totals[1]),
        'E':float(totals[1]/commits) if commits else None,'R':float(totals[2]/n),
        'C1':float(totals[3]/n),'C2':float(totals[4]/n),'Cs':float(commits/(2*n)),
        'Tf':float(totals[5]/n),'terminal_identity':float(totals[6]/n),
        'last_error':float(totals[7]/n),'last_decision_stage':float(totals[8]/n),
        'U':float(totals[1]/commits+.25*totals[2]/n+.05*(totals[5]/n-1)) if commits else None,
        'reference_last_cost':float(totals[7]/n+.25*totals[2]/n+.05*(totals[8]/n-1)),
        'Ro':float(totals[2]/np.sum(3-np.asarray(v)[:,5])) if np.sum(3-np.asarray(v)[:,5]) else None}

def metrics(c,paths):return aggregate_components(components(c,paths['gold'],states(paths['z'][:,2])))

def selection_key(m,extra=()):
    if m['E'] is None or m['C2']<.90:return None
    return (m['E']+.25*m['R']+.05*(m['Tf']-1),abs(m['C2']-.9),m['E'],m['R'])+tuple(extra)

def select_contract(paths,scores,thresholds,margins):
    candidates=[];s=states(paths['z'])
    for tau in thresholds:
        for margin in margins:
            if tau+margin>1+1e-12:continue
            m=metrics(contract(s,scores,tau,margin),paths);key=selection_key(m,(-tau,margin))
            if key is not None:candidates.append((key,{'threshold':float(tau),'margin':float(margin),'selection_metrics':m}))
    if not candidates:raise RuntimeError('选择池没有满足覆盖率的契约参数')
    return min(candidates,key=lambda x:x[0])[1]
