"""Export standalone plots of the completed larger experiment."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'model_artifacts/large-timbre-v1'


def main():
    results=json.loads((OUT/'condition-summary.json').read_text())
    histories=json.loads((OUT/'training-histories.json').read_text())
    labels=['Clean','Overdrive','Room + noise','Real microphone','Hardclip\nheld-out preset']
    conditions=['clean','overdrive','room_noise','microphone','unseen_hardclip']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,metric,title,limits in zip(axes,['full_structure','root'],
        ['Six-component exact match','Root match'],[(0,60),(0,100)]):
        for index,(family,color,hatch) in enumerate([('C0','#c5c5c5',''),('C1','#333333',''),('C2','#ffffff','//')]):
            mean=np.array([results[c][family][metric]['mean']*100 for c in conditions])
            std=np.array([results[c][family][metric]['seed_std']*100 for c in conditions])
            bars=ax.bar(np.arange(5)+(index-1)*.25,mean,.24,label=family,color=color,
                edgecolor='#111111',linewidth=.8,hatch=hatch,yerr=std,capsize=2)
            for bar,value in zip(bars,mean):
                ax.text(bar.get_x()+bar.get_width()/2,value+.6,f'{value:.1f}',ha='center',fontsize=8)
        ax.set_xticks(np.arange(5),labels,fontsize=9);ax.set_ylim(*limits)
        ax.set_title(title,fontweight='bold');ax.set_ylabel('Duration-weighted score (%)')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].legend(frameon=False,ncols=3,loc='upper right')
    fig.suptitle('Larger timbre experiment | 59 held-out performances, 5 compositions',fontweight='bold')
    fig.supxlabel('C0: original fold 0    C1: ordinary fine-tuning    C2: tone conditioning\nError bars: SD across 3 training seeds; acoustic guitar + paired microphone, not live accuracy',fontsize=9)
    fig.savefig(OUT/'comparison.png',dpi=220);fig.savefig(OUT/'comparison.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.8),layout='constrained')
    colors=['#111111','#777777','#b0b0b0']
    seeds=sorted({h['seed'] for h in histories})
    for h in histories:
        ax.plot([r['epoch'] for r in h['history']],[r['validation_loss'] for r in h['history']],
            color=colors[seeds.index(h['seed'])],linestyle='--' if h['method']=='C1' else '-',
            label=h['method']+' / seed '+str(seeds.index(h['seed'])+1),linewidth=1.7)
    ax.set_title('Validation loss | checkpoints selected without test scores',fontweight='bold')
    ax.set_xlabel('Epoch');ax.set_ylabel('Six-head cross-entropy');ax.grid(alpha=.15)
    ax.legend(frameon=False,ncols=2,fontsize=9)
    fig.savefig(OUT/'validation-loss.png',dpi=220);fig.savefig(OUT/'validation-loss.svg');plt.close(fig)
    for name in ('comparison.svg','validation-loss.svg'):
        path=OUT/name
        path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',
                        encoding='utf-8',newline='\n')
    print(OUT/'comparison.png')


if __name__=='__main__':main()
