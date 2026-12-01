import numpy as np
from protocol import material

def corrected(m,P,U,Um,Pmm,Umm,phase,case,cfg):
    a,d,adp=material(m,case,cfg);theta=phase(m);co=np.cos(2*np.pi*theta);si=np.sin(2*np.pi*theta)
    p=P-a*d*d*co/(4*np.pi**2)*Pmm
    u=U+a*d*si/(2*np.pi)*Um+d*co/(4*np.pi**2)*(adp*Um+a*d*Umm)
    b=cfg.B*(1+a*co)
    if not np.isfinite(p).all() or p.min()<=0 or b.min()<=0:raise FloatingPointError('Ricostruzione non fisica')
    return p,u,b
