"""Automodo periodico e ramo acustico di Bloch."""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42})
r = .65
def solve(k,half):
    modes = np.arange(-half,half+1)
    offdiag = np.full(2*half,r/2)
    mass = np.eye(len(modes))+np.diag(offdiag,1)+np.diag(offdiag,-1)
    weights, coeff = eigh(np.diag((k+2*np.pi*modes)**2),mass,subset_by_index=[0,1])
    assert min(weights)>-1e-10
    return np.sqrt(np.maximum(0,weights)), coeff[:,0]/coeff[half,0]

ks = np.linspace(0,np.pi,161)
bands = np.array([solve(k,12)[0] for k in ks])
bands[0,0] = 0 # modo costante esatto
for k in [.65,np.pi/2,np.pi]:
    np.testing.assert_allclose(solve(k,12)[0],solve(k,20)[0],atol=2.e-10,rtol=0.)
k=.65
x = np.linspace(0,6,1601)
coeff=solve(k,12)[1]
mode = (np.exp(1j*(k+2*np.pi*np.arange(-12,13))[None,:]*x[:,None]) @ coeff).real
carrier = np.cos(k*x)
fig,(left,right)=plt.subplots(1,2,figsize=(10,3.65),layout='constrained')
left.plot(x,carrier,'--',color='#444',label='Portante')
left.plot(x,mode,color='#155677',label='Automodo')
left.set(xlabel=r'$x/\delta_x$',ylabel=r'$w(x,0)$',title='(a) Primo automodo')
left.legend(loc='upper right')
ins=left.inset_axes([.10,.12,.36,.27])
ins.plot(x[:535],(mode-carrier)[:535],color='#9c421e')
ins.set_title('Automodo − portante',fontsize=7)
ins.tick_params(labelsize=6)
ins.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
ins.yaxis.get_offset_text().set_fontsize(6)
right.plot(ks,bands[:,0],color='#155677',label='Ramo acustico')
right.plot(ks,ks,'--',color='#484848',label='Lineare')
right.plot(ks,ks-r*r*ks**3/(16*np.pi**2),':',color='#357348',label='Cubica')
right.set(xlabel=r'$k\delta_x$',ylabel=r'$\omega$',title='(b) Ramo acustico',xlim=(0,np.pi),ylim=(0,np.pi*1.05))
right.set_xticks([0,np.pi/2,np.pi],['0',r'$\pi/2$',r'$\pi$'])
right.legend(fontsize=7)
out = Path('risultati')
out.mkdir(exist_ok=True)
fig.savefig(out / 'fig_2_6_bloch_periodico.pdf')
