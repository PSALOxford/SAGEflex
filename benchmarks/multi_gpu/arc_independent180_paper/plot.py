"""Render the independent120 paper figures from compact recorded inputs; no JAX execution."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from benchmarks.paper_style import STYLE

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for font in (Path.home()/'.local/share/fonts/sageflex-times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(font)
    font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
    plt.rcParams.update(STYLE)
    metrics=json.loads((ROOT/'paper_metrics.json').read_text())
    def save(fig,name):
        for extension in ('pdf','png'):
            fig.savefig(args.output/f'{name}.{extension}',dpi=300)
        plt.close(fig)
    with np.load(ROOT/'paper_data.npz') as arrays:
        fig,axes=plt.subplots(3,2,figsize=(5.5,4.6),sharex='col',sharey='row',layout='constrained')
        for col,(key,label) in enumerate((('environment_episodes','Environment episodes'),
                                         ('training_wall_hours','Training wall-clock time (h)'))):
            x=arrays[key]
            axes[0,col].plot(x,arrays['cost_difference'],color='#438779',lw=.7)
            axes[0,col].axhline(0,color='.5',lw=.5)
            axes[1,col].plot(x,arrays['training_voltage'],color='#438779',lw=.7)
            axes[2,col].plot(x,arrays['training_soc_end'],color='#438779',lw=.7,label='Battery SoC')
            axes[2,col].plot(x,arrays['training_temp_end'],color='#a6576c',lw=.7,label='Temperature')
            axes[2,col].set_xlabel(label)
        axes[0,0].set_ylabel('Cost difference\n(GBP/day)')
        axes[1,0].set_ylabel('Voltage violation\n(normalized)')
        axes[2,0].set_ylabel('End-state violation\n(normalized)')
        axes[2,1].legend(frameon=False)
        save(fig,'arc_gradmap_training')
        fig=plt.figure(figsize=(5.5,7.1))
        grid=fig.add_gridspec(6,2,height_ratios=[1.3,.75]*3,left=.14,right=.985,bottom=.09,top=.895,
                             hspace=.48,wspace=.23)
        colors=('#438779','#a6576c','#587eae');hours=np.arange(96)/4
        lo=min(float(arrays[f'day{d}_{m}_phase_voltage_min'].min()) for d in (8,17,25) for m in ('Naive','GradMAP'))
        hi=max(float(arrays[f'day{d}_{m}_phase_voltage_max'].max()) for d in (8,17,25) for m in ('Naive','GradMAP'))
        for row,day in enumerate((8,17,25)):
            counts=metrics['dispatch_days'][str(day)]['control_counts']
            cuts=np.cumsum([0]+[min(n,512) for n in counts])
            for col,method in enumerate(('Naive','GradMAP')):
                stem=f'day{day}_{method}';heat=arrays[stem+'_heatmap']
                ax=fig.add_subplot(grid[2*row,col]);voltage=fig.add_subplot(grid[2*row+1,col])
                blocks=[heat[a:b] for a,b in zip(cuts[:-1],cuts[1:])]
                image=ax.imshow(np.concatenate(blocks[::-1]),origin='upper',aspect='auto',extent=(0,24,0,3),
                    cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest',rasterized=True)
                ax.set_title(f'Day {day}: {method}',pad=3)
                ax.set_yticks([.5,1.5,2.5],['Battery','Heat pump','Generator'] if col==0 else ['','',''])
                ax.set_xticks([])
                for y in (1,2):ax.axhline(y,color='.5',lw=.3)
                lower,upper=arrays[stem+'_phase_voltage_min'],arrays[stem+'_phase_voltage_max']
                for phase,color in enumerate(colors):
                    voltage.fill_between(hours,lower[:,phase],upper[:,phase],color=color,alpha=.13,lw=0)
                    voltage.plot(hours,lower[:,phase],color=color,lw=.65)
                    voltage.plot(hours,upper[:,phase],color=color,lw=.65)
                for bound in (.9,1.1):voltage.axhline(bound,color='.5',ls='--',lw=.6)
                voltage.set(xlim=(0,24),ylim=(min(.9,lo)-.01,max(1.1,hi)+.01),xticks=[0,6,12,18,24])
                if col==0:voltage.set_ylabel('Voltage (pu)')
                if row==2:voltage.set_xlabel('Time (h)')
        cax=fig.add_axes([.3,.955,.5,.012])
        bar=fig.colorbar(image,cax=cax,orientation='horizontal',ticks=[-1,-.5,0,.5,1])
        bar.set_label('Applied net power / rating',labelpad=2);cax.xaxis.set_label_position('top')
        fig.legend(handles=[Line2D([],[],color=c,label=f'Phase {p}') for c,p in zip(colors,'ABC')],
            loc='lower center',bbox_to_anchor=(.56,.005),ncol=3,frameon=False)
        save(fig,'arc_dispatch_days_08_17_25')

if __name__=='__main__':main()
