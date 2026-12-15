"""Unpenalized binomial-logit stepwise screening, with explicit rank checks."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.linalg import qr,pinvh,cholesky,solve_triangular
from scipy.stats import norm

class StepwiseLogit:
    def __init__(self,x,y):
        self.y=np.asarray(y,float);self.n=len(y);self.names=list(x);a=x.replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float);sd=a.std(axis=0);usable=np.flatnonzero(sd>1e-10);self.removed=[dict(feature=self.names[i],reason='constant_in_training') for i in range(len(sd)) if sd[i]<=1e-10]
        a=a[:,usable]/sd[usable];names=[self.names[i] for i in usable]
        # Pivoted QR checks centered columns so dependencies with the intercept
        # also disappear. Keep a deterministic full-rank representation.
        _,R,piv=qr(a-a.mean(axis=0),mode='economic',pivoting=True);diag=np.abs(np.diag(R));rank=int((diag>max(a.shape)*np.finfo(float).eps*max(diag.max(initial=0),1)*100).sum());keep=sorted(piv[:rank]);self.removed.extend(dict(feature=names[i],reason='exact_linear_dependency') for i in range(len(names)) if i not in keep)
        self.names=[names[i] for i in keep];self.x=a[:,keep];self.cache={};self.traces=[];self.fit_calls=0
    def fit(self,indices,start=None):
        key=tuple(indices)
        if key in self.cache:return self.cache[key]
        X=np.column_stack([np.ones(self.n),self.x[:,indices]]);beta=np.zeros(X.shape[1]) if start is None else np.asarray(start)
        if start is None:beta[0]=np.log(self.y.mean()/(1-self.y.mean()))
        # Whiten the current design for reliable unpenalized optimization.
        # This is a reversible change of coordinates, not ridge regularization.
        L=cholesky(X.T@X/self.n,lower=True)
        C=solve_triangular(L.T,np.eye(len(beta)),lower=False)
        Z=X@C;theta=L.T@beta
        def obj(t):
            z=Z@t;return np.mean(np.logaddexp(0,z)-self.y*z), Z.T@(expit(z)-self.y)/self.n
        result=minimize(obj,theta,jac=True,method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-12,gtol=1e-8,maxls=40));grad=float(np.max(np.abs(result.jac)))
        if grad>2e-6 or not np.isfinite(result.fun):
            result=minimize(obj,result.x,jac=True,method='BFGS',options=dict(maxiter=1000,gtol=1e-8));grad=float(np.max(np.abs(result.jac)))
        if grad>2e-6 or not np.isfinite(result.fun):raise ValueError('Unreliable MLE: '+str(result.message)+' gradient '+str(grad))
        beta=C@result.x
        ll=-result.fun*self.n;k=len(indices)+1;r=dict(beta=beta,log_likelihood=float(ll),aic=float(-2*ll+2*k),bic=float(-2*ll+np.log(self.n)*k),gradient_max=grad,parameter_count=k);self.cache[key]=r;self.fit_calls+=1;return r
    def forward(self):
        chosen=[];current=self.fit(chosen);results={};rows=[dict(step=0,action='intercept_only',feature=None,feature_count=0,**{k:current[k] for k in ['aic','bic','log_likelihood']})]
        while len(chosen)<len(self.names):
            candidates=[]
            for i in range(len(self.names)):
                if i in chosen:continue
                r=self.fit(chosen+[i],np.r_[current['beta'],0]);candidates.append((r['aic'],self.names[i],i,r))
            _,name,i,best=min(candidates,key=lambda x:(x[0],x[1]))
            for criterion in ['aic','bic']:
                if criterion not in results and best[criterion]>=current[criterion]-1e-6:results[criterion]=dict(indices=chosen.copy(),fit=current)
            if 'aic' in results:break
            chosen.append(i);current=best;rows.append(dict(step=len(chosen),action='add',feature=name,feature_count=len(chosen),**{k:current[k] for k in ['aic','bic','log_likelihood']}))
        for criterion in ['aic','bic']:results.setdefault(criterion,dict(indices=chosen.copy(),fit=current))
        return results,rows
    def backward(self):
        chosen=list(range(len(self.names)));current=self.fit(chosen);results={};rows=[dict(step=0,action='full_identifiable_model',feature=None,wald_pvalue=None,feature_count=len(chosen),**{k:current[k] for k in ['aic','bic','log_likelihood']})]
        while chosen:
            X=np.column_stack([np.ones(self.n),self.x[:,chosen]]);p=expit(X@current['beta']);h=X.T@((p*(1-p))[:,None]*X);cov=pinvh(h,rtol=1e-10);se=np.sqrt(np.maximum(np.diag(cov),1e-20));pvalues=2*norm.sf(np.abs(current['beta'][1:]/se[1:]));j=max(range(len(chosen)),key=lambda j:(pvalues[j],self.names[chosen[j]]));name=self.names[chosen[j]];reduced=chosen[:j]+chosen[j+1:];best=self.fit(reduced,np.delete(current['beta'],j+1))
            for criterion in ['aic','bic']:
                if criterion not in results and best[criterion]>=current[criterion]-1e-6:results[criterion]=dict(indices=chosen.copy(),fit=current)
            if len(results)==2:break
            chosen=reduced;current=best;rows.append(dict(step=len(rows),action='drop',feature=name,wald_pvalue=float(pvalues[j]),feature_count=len(chosen),**{k:current[k] for k in ['aic','bic','log_likelihood']}))
        for criterion in ['aic','bic']:results.setdefault(criterion,dict(indices=chosen.copy(),fit=current))
        return results,rows
    def select(self):
        f,fp=self.forward();b,bp=self.backward();results={}
        for direction,sets in [('forward',f),('backward',b)]:
            for criterion,r in sets.items():results[direction+'_'+criterion]=dict(features=[self.names[i] for i in r['indices']],**{k:v for k,v in r['fit'].items() if k!='beta'})
        return results,dict(forward=fp,backward=bp,excluded=self.removed,fit_calls=self.fit_calls)
