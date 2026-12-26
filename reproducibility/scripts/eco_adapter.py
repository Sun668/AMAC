"""作者 Economy-K 可撤销实现的三阶段适配；非原论文 γ 版成绩。"""
import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from common import ROOT,NONE,states,metrics,selection_key

class EcoK:
    def __init__(self,k):self.k=k

    def fit(self,z,gold):
        z=np.asarray(z,dtype=float);gold=np.asarray(gold);s=states(z)
        self.clustering=KMeans(n_clusters=self.k,random_state=0,n_init=10,algorithm='elkan').fit(z)
        groups=self.clustering.labels_
        self.error=np.zeros((self.k,3));self.change=np.zeros((3,3,self.k,3))
        self.P_y_ck={};self.P_yhat_y={t:{} for t in [1,2,3]};self.decisionProbs=defaultdict(float)
        for g in range(self.k):
            mask=groups==g
            self.error[g]=np.mean(s[mask]!=gold[mask,None],axis=0)
            for y in [1,2,3]:
                ys=mask&(gold==y-2);self.P_y_ck[g,y]=float(np.mean(gold[mask]==y-2))
                for stage in range(3):
                    for yh in [1,2,3]:
                        self.P_yhat_y[stage+1][g,y,yh]=float(np.mean(s[ys,stage]==yh-2)) if ys.any() else 0.
            for past in range(3):
                for future in range(past+1,3):
                    for previous in [-1,0,1]:
                        m=mask&(s[:,past]==previous)
                        self.change[past,future,g,previous+1]=float(np.mean(s[m,future]!=previous)) if m.any() else 0.
                        for new in [-1,0,1]:
                            self.decisionProbs[past+1,future+1,g,previous+2,new+2]=float(np.mean(s[m,future]==new)) if m.any() else 0.
        return self

    def project(self,z):
        z=np.asarray(z,dtype=float);weights=[]
        for stage in range(3):
            distance=cdist(z[:,:stage+1],self.clustering.cluster_centers_[:,:stage+1])
            # Preserve the author's zero-distance row behavior for equivalence.
            distance[np.any(distance<1e-6,axis=1),:]=1e-6
            inv=1/distance;weights.append(inv/inv.sum(1,keepdims=True))
        return {'states':states(z),'errors':[w@self.error for w in weights],
                'changes':[np.einsum('nk,abkc->nabc',w,self.change) for w in weights]}

    def predict_projected(self,p,alpha,beta,force_terminal=False):
        s=p['states'];n=len(s);commits=np.full((n,3),NONE,dtype=np.int8)
        held=np.full(n,NONE,dtype=np.int8);past=np.zeros(n,dtype=int);initial_cost=np.full(n,np.inf)
        for stage in range(3):
            future=np.arange(stage,3);cost=p['errors'][stage][:,future]+alpha*(future+1)[None,:]/3
            has=held!=NONE
            for j,f in enumerate(future):
                cost[has,j]+=beta*p['changes'][stage][np.flatnonzero(has),past[has],f,held[has]+1]
            alert=np.argmin(cost,axis=1)==0
            first=(~has)&alert
            revise=has&alert&(s[:,stage]!=held)&(cost[:,0]<initial_cost)
            if stage==2 and force_terminal:revise=has&(s[:,stage]!=held);first=~has
            take=first|revise;initial_cost[first]=cost[first,0]
            # The author's cost-decrease variant retains first-commit lastcost.
            held[take]=s[take,stage];past[take]=stage;commits[:,stage]=held
        return commits

    def reference(self,alpha,beta):
        path=ROOT/'vendor/rev-economy/Economy_K_REV.py'
        cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Economy_K_REV')
        methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['compute_P_ck_xt','forecastExpectedCost','predict_revocable']]
        scope={'np':np,'cdist':cdist}
        exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),str(path),'exec'),scope)
        klass=type('AuthorKReference',(),{n.name:scope[n.name] for n in methods});ref=klass()
        for name in ['clustering','P_y_ck','P_yhat_y','decisionProbs']:setattr(ref,name,getattr(self,name))
        ref.clusters=list(range(self.k));ref.labels=[1,2,3];ref.timestamps=[1,2,3];ref.feat=True
        ref.misClassificationCost=np.ones((3,3))-np.eye(3)
        ref.changeDecisionCost=beta*(np.ones((3,3))-np.eye(3));ref.timeCost={t:alpha*t/3 for t in [1,2,3]}
        return ref

def select_eco(paths,models,alphas,betas):
    best=None
    for k,model in models.items():
        projected=model.project(paths['z'])
        for alpha in alphas:
            for beta in betas:
                c=model.predict_projected(projected,alpha,beta,True);m=metrics(c,paths)
                key=selection_key(m,(k,alpha,beta))
                if key is not None and (best is None or key<best[0]):
                    best=(key,{'clusters':k,'alpha':alpha,'beta':beta,'selection_metrics':m})
    if best is None:raise RuntimeError('最近邻适配器在选择池没有满足覆盖率的参数')
    return best[1]
