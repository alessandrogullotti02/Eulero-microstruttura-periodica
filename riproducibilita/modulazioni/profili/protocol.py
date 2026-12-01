from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from scipy.integrate import solve_ivp

def load_config(path):
    return SimpleNamespace(**json.loads(Path(path).read_text()))

def name(t):return f'state_t{t:010.4f}.npz'

def envelope(m,cfg):
    z=(np.asarray(m)-cfg.entrance)/cfg.modulation_length
    inside=(z>0)&(z<1);v=np.pi*np.clip(z,0,1)
    f=np.where(inside,np.sin(v)**6,0.)
    fp=np.where(inside,6*np.pi/cfg.modulation_length*np.sin(v)**5*np.cos(v),0.)
    return f,fp

def material(m,case,cfg):
    """Contrasto assoluto, periodo materiale e derivata del loro prodotto."""
    f,fp=envelope(m,cfg);one=np.ones_like(np.asarray(m,dtype=float))
    a=cfg.contrast*one;d=cfg.delta0*one;ap=0*one;dp=0*one
    if case=='AM':a=cfg.contrast*(1-cfg.modulation*f);ap=-cfg.contrast*cfg.modulation*fp
    elif case in ('AC','CC'):
        h=1+cfg.modulation*f;a=cfg.contrast/h;ap=-cfg.contrast*cfg.modulation*fp/h**2
    if case in ('PM','PC','CC'):
        d=cfg.delta0*(1+cfg.modulation*f);dp=cfg.delta0*cfg.modulation*fp
    if case not in ('A0','AM','PM','AC','PC','CC'):raise ValueError(case)
    return a,d,ap*d+a*dp

class Phase:
    """Fase integrata con derivata pari al reciproco del periodo e origine in m=0."""
    def __init__(self,case,cfg):
        self.case,self.cfg=case,cfg
        def rhs(m,y):return [1/float(material(m,case,cfg)[1])]
        kw=dict(method='DOP853',rtol=3e-13,atol=2e-13,dense_output=True,max_step=cfg.modulation_length/128)
        h=cfg.mass_half_length
        self.pos=solve_ivp(rhs,(0,h),[0.],**kw);self.neg=solve_ivp(rhs,(0,-h),[0.],**kw)
        if not(self.pos.success and self.neg.success):raise RuntimeError('Phase integration failed')

    def __call__(self,m):
        m=np.asarray(m);flat=m.ravel();v=np.empty_like(flat,dtype=float);mask=flat>=0
        if mask.any():v[mask]=self.pos.sol(flat[mask])[0]
        if (~mask).any():v[~mask]=self.neg.sol(flat[~mask])[0]
        return v.reshape(m.shape)

def primitives(q,gamma):
    rho=q[0];u=q[1]/rho;p=(gamma-1)*(q[2]-.5*q[1]*u)
    if not np.isfinite(q).all() or rho.min()<=0 or p.min()<=0:raise FloatingPointError('Stato di Eulero non fisico')
    return rho,u,p
