from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,MaxNLocator
ROOT=Path(__file__).resolve().parent;D=ROOT/'dati_figure'
OUT = Path('risultati')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','font.size':11,
 'axes.labelsize':12,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.8,'lines.linewidth':1.45,'savefig.facecolor':'white','svg.fonttype':'none'})
BLUE='#17698a';ORANGE='#c75b1b';GREEN='#19836e';RED='#a43749';GREY='#63717b'
COLORS=[BLUE,ORANGE,GREEN,RED]
def axes_pair():
 fig,axs=plt.subplots(1,2,figsize=(11.6,3.9),layout='constrained');return fig,axs
def tidy(ax,xlabel,ylabel,letter):
 ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.18,lw=.55)
 ax.text(.025,.97,f'({letter})',transform=ax.transAxes,ha='left',va='top',fontsize=11,
  bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1.5))
 ax.tick_params(direction='out',length=3)
def save(fig,name):
 fig.savefig(OUT / f'{name}.pdf')
 plt.close(fig)
# 01
f,axs=axes_pair();d=pd.read_csv(D/'01_ampiezze.csv')
for A,col in zip([.05,.10,.15],COLORS):
 q=d[(d.A==A)&(d.n==1600)&(d.t>=40)].sort_values('t')
 axs[0].semilogy(q.t,q.p_x_inf,'o-',ms=3,color=col,label=fr'$A={A:.2f}$')
 q=d[(d.A==A)&(np.isclose(d.t,80))].sort_values('n')
 axs[1].loglog(q.n,q.p_x_inf,'o-',ms=3.5,color=col,label=fr'$A={A:.2f}$')
axs[0].set_xlim(39,81);axs[0].legend(loc='upper left',bbox_to_anchor=(.02,.85));axs[0].set_ylim(.009,4)
axs[1].set_xticks([100,200,400,800,1600]);axs[1].xaxis.set_major_formatter(ScalarFormatter());axs[1].minorticks_off()
axs[1].legend(loc='upper left',bbox_to_anchor=(.02,.85))
tidy(axs[0],'$t$',r'$M_1=\max |p_x|$','a');tidy(axs[1],'$n$',r'$M_1(T=80)$','b')
save(f,'01_ampiezze_e_raffinamento')
# 03
f,axs=axes_pair();a=np.load(D/'03_tempo_lungo.npz')
for i,col in zip(range(3),COLORS):
 axs[0].plot(a[f'probe{i}_t'],a[f'probe{i}_p'],color=col,ls=['-','--',':'][i],label=fr'$x_j={a[f"probe{i}_x"]:g}$')
axs[0].set_xlim(-12,12);axs[0].legend(loc='upper left',bbox_to_anchor=(.02,.84))
for n,col,ls in [(200,BLUE,'--'),(400,ORANGE,'-')]:
 axs[1].plot(a[f'precursor{n}_x'],1e4*a[f'precursor{n}_p'],color=col,ls=ls,label=fr'$n={n}$')
axs[1].set_xlim(753.4,754.35);axs[1].legend(loc='upper right');axs[1].ticklabel_format(axis='x',useOffset=False)
tidy(axs[0],r'$t-t_j^{\mathrm{picco}}$','$p-1$','a');tidy(axs[1],r'$x$',r'$10^4(p-1)$','b')
save(f,'03_tempo_lungo_e_precursore')
# 04
f,axs=axes_pair();d=pd.read_csv(D/'04_marcatori_pL120.csv')
axs[0].plot(d.t,d.front_x,color=BLUE,label=r'Marcatore, $\sigma=0.5$')
axs[0].plot(d.t,d.front_most_compressive_x_2N,color=ORANGE,label='Massima compressione')
axs[0].legend(loc='upper left',bbox_to_anchor=(.01,.84))
axs[1].plot(d.t,d.front_most_compressive_x_2N-d.front_x,color=GREEN)
for ax in axs:ax.set_xlim(20,30)
axs[1].axhline(0,lw=.8,color=GREY)
tidy(axs[0],'$t$',r'Posizione $x$','a');tidy(axs[1],'$t$',r'$x_{\mathrm{comp}}-x_f$','b')
save(f,'04_distinzione_dei_marcatori')
