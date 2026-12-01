from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
FIG = Path('risultati/capitolo2')
FIG.mkdir(parents=True, exist_ok=True)
alpha, beta, delta = 6.0, 1.0, 4.0
A = 3 * delta / alpha
center = 2 * delta / alpha
def potential(q):
    return -delta*q*q/2 + alpha*q*q*q/6

plt.rcParams.update({'font.family':'serif', 'font.serif':['DejaVu Serif'],
                     'mathtext.fontset':'cm', 'font.size':13,
                     'axes.titlesize':16, 'axes.labelsize':16,
                     'xtick.labelsize':12, 'ytick.labelsize':12,
                     'axes.linewidth':1.0, 'pdf.fonttype':42})
blue, red, green = '#1f4e79', '#b8242b', '#2ca25f'
fig, (ax, bx) = plt.subplots(1,2,figsize=(12.6,5.2))
fig.subplots_adjust(left=.065,right=.99,top=.88,bottom=.24,wspace=.22)
x = np.linspace(-.35,2.3,70)
y = np.linspace(-1.8,1.8,80)
xx,yy = np.meshgrid(x,y)
ax.streamplot(x,y,yy,delta*xx-alpha*xx*xx/2,
              color='#d2d2d2',linewidth=.6,density=.8,arrowsize=.65)
q = np.linspace(0,A,1500)
p = np.sqrt(np.maximum(0,-2*potential(q)/beta))
hom,=ax.plot(np.r_[q,q[::-1]],np.r_[p,-p[::-1]],color=red,lw=2.4,
             label=r'Orbita omoclina ($E=0$)')
periodic_handles=[]
for energy,color,ls in [(-.42,blue,'--'),(-.95,green,'-.')]:
    roots=np.sort(np.roots([alpha/6,-delta/2,0,-energy]).real)
    lo,hi=roots[1],roots[2]
    qr=np.linspace(lo,hi,1200)
    pr=np.sqrt(np.maximum(0,2*(energy-potential(qr))/beta))
    h,=ax.plot(np.r_[qr,qr[::-1]],np.r_[pr,-pr[::-1]],color=color,lw=1.9,ls=ls,
               label=r'Orbite periodiche ($E<0$)' if energy==-.42 else None)
    periodic_handles.append(h)
saddle=ax.scatter([0],[0],s=36,c='black',zorder=5,label=r'Sella $(0,0)$')
ctr=ax.scatter([center],[0],s=38,c=blue,marker='s',zorder=5,
               label=r'Centro $(2A/3,0)$')
ax.set(xlim=(-.35,2.3),ylim=(-1.8,1.8),xlabel=r'$Q$',ylabel=r"$Q'(\xi)$",
       title=r"(a) Spazio delle fasi $(Q,Q')$")
ax.legend(handles=[hom,periodic_handles[0],saddle,ctr],loc='upper center',
          bbox_to_anchor=(.5,-.19),ncol=2,fontsize=10.3,frameon=False)
xi=np.linspace(-5.5,5.5,1501)
sol=A/np.cosh(np.sqrt(delta/beta)*xi/2)**2
energy=-.42
qmax=np.sort(np.roots([alpha/6,-delta/2,0,-energy]).real)[2]
times=np.linspace(0,5.5,1501)
solution=solve_ivp(lambda t,z:[z[1],(delta*z[0]-alpha*z[0]**2/2)/beta],
                   (0,5.5),[qmax,0],t_eval=times,rtol=2e-11,atol=2e-12)
assert solution.success
periodic=np.interp(np.abs(xi),times,solution.y[0])
bx.plot(xi,sol,color=red,lw=2.4,label=r'Onda solitaria ($E=0$)')
bx.plot(xi,periodic,color=blue,lw=1.9,ls='--',label=r'Onda cnoidale ($E<0$)')
bx.set(xlim=(-5.5,5.5),ylim=(-.08,2.2),xlabel=r'$\xi=x-Vt$',ylabel=r'$Q(\xi)$',
       title=r'(b) Profili spaziali $Q(\xi)$')
bx.legend(loc='upper right',fontsize=10.8,framealpha=.95)
for axis in (ax,bx):
    axis.grid(True,color='#e2e2e2',linestyle='--',linewidth=.8)
    axis.set_axisbelow(True)
dest=FIG/'fig_2_3_kdv_piano_fasi'
fig.savefig(dest.with_suffix('.pdf'),bbox_inches='tight')
fig.savefig(dest.with_suffix('.png'),dpi=180,bbox_inches='tight')
plt.close(fig)
