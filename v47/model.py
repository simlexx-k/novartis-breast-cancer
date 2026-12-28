"""Penalized exact piecewise-exponential likelihood, functional and time-varying."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Residual follow-up in days from the landmark. Last interval has no artificial end.
EDGES = np.array([0.,90.,180.,365.,730.,1095.,1825.,np.inf])
G = np.array([-1.,-.65,-.25,.15,.45,.75,1.])
YEAR = 365.
HORIZON = 1095.
BETA_L2 = .035
TIME_L2 = .15
BASE_SMOOTH = .005
BASE_L2 = .001
NAMES = ('static_ph','point_ph','functional_ph','functional_tv')
PRIMARY = 'functional_tv'


def exposure(time):
    t = np.asarray(time,float)
    if t.ndim!=1 or not np.isfinite(t).all() or (t<=0).any():
        raise ValueError('Expected positive residual follow-up')
    return np.maximum(0,np.minimum(t[:,None],EDGES[1:])-EDGES[:-1])/YEAR


def event_matrix(time,event):
    e=np.asarray(event)
    t=np.asarray(time,float)
    if e.shape!=t.shape or not np.isin(e,[0,1]).all():
        raise ValueError('Expected binary event aligned to time')
    # End-point at an exact boundary belongs to the interval just ending.
    loc=np.searchsorted(EDGES[1:-1],t,side='left')
    m=np.zeros((len(t),len(G)))
    m[np.arange(len(t)),loc]=e
    return m


def safe_exp(eta):
    # Exact exponential on the regular optimization range. A smooth convex
    # extension beyond 40 prevents overflowing during rejected line searches;
    # a fitted model outside that range is rejected below.
    cut=40.
    a=np.minimum(eta,cut)
    delta=np.maximum(eta-cut,0.)
    h=np.exp(a)
    return h*(1+delta+.5*delta*delta),h*(1+delta)


def objective(theta, x, ex, ev, varying, base_target):
    n,p=x.shape
    k=len(G)
    alpha=theta[:k]
    beta=theta[k:k+p]
    eta=alpha[None,:]+(x@beta)[:,None]
    if varying:
        gamma=theta[k+p:]
        eta=eta+(x@gamma)[:,None]*G
    rates,drates=safe_exp(eta)
    residual=(ex*drates-ev)/n
    loss=(np.sum(ex*rates-ev*eta)/n
          +.5*BETA_L2*(beta@beta)
          +.5*BASE_SMOOTH*np.sum(np.diff(alpha)**2)
          +.5*BASE_L2*np.sum((alpha-base_target)**2))
    da=residual.sum(axis=0)+BASE_L2*(alpha-base_target)
    dif=np.diff(alpha)
    da[:-1]-=BASE_SMOOTH*dif
    da[1:]+=BASE_SMOOTH*dif
    db=x.T@residual.sum(axis=1)+BETA_L2*beta
    if varying:
        loss+=.5*TIME_L2*(gamma@gamma)
        dg=x.T@(residual@G)+TIME_L2*gamma
        return float(loss),np.r_[da,db,dg]
    return float(loss),np.r_[da,db]


class Survival:
    def __init__(self,varying=False):
        self.varying=varying

    def matrix(self, frame):
        if list(frame)!=self.columns or not frame.index.is_unique:
            raise ValueError('Design schema or patient IDs changed')
        x=frame.loc[:,self.keep].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite design')
        return np.clip((x-self.mean)/self.scale,-4.,4.)

    def fit(self, frame, time, event):
        if not isinstance(frame,pd.DataFrame) or not frame.index.is_unique or frame.columns.has_duplicates:
            raise ValueError('Invalid fitting design')
        raw=frame.to_numpy(float)
        if not np.isfinite(raw).all() or len(frame)!=len(time):
            raise ValueError('Nonfinite/misaligned fit design')
        self.columns=list(frame)
        self.keep=list(frame.columns[raw.std(axis=0)>1e-8])
        subset=frame[self.keep].to_numpy(float)
        self.mean=subset.mean(axis=0)
        self.scale=subset.std(axis=0)
        x=self.matrix(frame)
        ex=exposure(time); ev=event_matrix(time,event)
        if not ev.sum() or ev.sum()==len(frame):
            raise ValueError('Need both observed events and censored patients')
        target=float(np.log((ev.sum()+.5)/(ex.sum()+.5)))
        alpha=np.log((ev.sum(0)+.5)/(ex.sum(0)+.5))
        initial=np.r_[alpha,np.zeros(x.shape[1]*(2 if self.varying else 1))]
        res=minimize(objective,initial,args=(x,ex,ev,self.varying,target),
                    method='L-BFGS-B',jac=True,options={'maxiter':600,'ftol':1e-10,'gtol':1e-6})
        if not res.success or not np.isfinite(res.x).all() or not np.isfinite(res.fun):
            raise RuntimeError('Survival optimization failed: '+str(res.message))
        self.theta=res.x
        self.loss=float(res.fun)
        self.iterations=int(res.nit)
        self.log_rate(frame)
        return self

    def log_rate(self,frame):
        x=self.matrix(frame); k=len(G); p=x.shape[1]
        z=self.theta[:k][None,:]+(x@self.theta[k:k+p])[:,None]
        if self.varying:
            z=z+(x@self.theta[k+p:])[:,None]*G
        if not np.isfinite(z).all() or np.max(np.abs(z),initial=0)>40:
            raise ValueError('Predicted hazard outside validated numerical range')
        return z

    def predict(self,frame):
        rate=np.exp(self.log_rate(frame))
        # Integral of S(t) over the fixed 3-year horizon. Exact piecewise
        # exponential integration, not a discrete-time classifier.
        duration=exposure([HORIZON])[0]
        cum=np.cumsum(rate*duration,axis=1)
        before=np.exp(-np.column_stack((np.zeros(len(frame)),cum[:,:-1])))
        mean=np.sum(before*(-np.expm1(-rate*duration))/rate,axis=1)*YEAR
        result=pd.DataFrame({'risk':1.-mean/HORIZON},index=frame.index)
        for day in (180,365,730):
            result[f'risk_{day}']=-np.expm1(-rate@exposure([day])[0])
        if (not np.isfinite(result.to_numpy()).all()
                or (result.to_numpy()<-1e-12).any() or (result.to_numpy()>1+1e-12).any()
                or (result.risk_180>result.risk_365+1e-12).any()
                or (result.risk_365>result.risk_730+1e-12).any()):
            raise ValueError('Invalid survival distribution')
        return result.clip(0,1)


def fit_views(source,query,time,event):
    result={}; info=[]
    for name,view,varying in [('static_ph','static',False),('point_ph','point',False),
                             ('functional_ph','functional',False),('functional_tv','functional',True)]:
        estimator=Survival(varying).fit(source[view],time,event)
        result[name]=estimator.predict(query[view])
        info.append(dict(model=name,features=len(estimator.keep),iterations=estimator.iterations,
                         penalized_nll=estimator.loss))
    return result,info
