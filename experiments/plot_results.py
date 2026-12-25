"""Export measured CPU storage and structural latency; no fitted performance claims."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'benchmark-results/independent.json').read_text())['memory_comparison']
structural=json.loads((ROOT/'benchmark-results/structural.json').read_text())['sweep']
with (ROOT/'benchmark-results/independent-memory.csv').open('w',newline='',encoding='utf-8') as f:
    keys=['length_tokens','register_tensor_bytes','serialized_bytes','session_all_tensor_bytes','full_resident_cache_tensor_bytes','query_materialized_kv_bytes']
    writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
    writer.writeheader();writer.writerows(data)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11.8,4.7),layout='constrained')
ax=axes[0]
x=[r['length_tokens'] for r in data]
for key,label,color,marker in [('full_resident_cache_tensor_bytes','Full resident cache','#596779','o'),
                             ('session_all_tensor_bytes','CLS warm session','#2867ad','s'),
                             ('register_tensor_bytes','CLS cold register','#15806e','^')]:
    ax.plot(x,[r[key]/1024 for r in data],label=label,color=color,marker=marker,linewidth=2)
ax.set_xscale('log',base=2);ax.set_yscale('log',base=2)
ax.set_xticks(x,[f'{v:,}' for v in x]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
ax.set_xlabel('Original context tokens');ax.set_ylabel('Tensor storage (KiB; logarithmic)')
ax.set_title('Measured cache storage · width-32 random mini-model',loc='left',fontsize=11)
ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
ax.text(.02,-.23,'Fixed 128-token excerpt cap. Warm includes cold + adapters + cache.\nModel, query copies, activations and Python objects excluded.',transform=ax.transAxes,fontsize=8,color='#435163')
ax=axes[1]
xx=[r['length_tokens'] for r in structural]
yy=[r['query_p50_ms'] for r in structural]
ax.plot(xx,yy,color='#2867ad',marker='o',linewidth=2)
ax.set_xscale('log',base=2);ax.set_xticks(xx,[f'{v//1024}k' for v in xx]);ax.set_ylim(0,max(yy)*1.5)
ax.set_xlabel('Original context tokens');ax.set_ylabel('Query p50 (ms)')
ax.set_title('Structural queries · width-64 random mini-model',loc='left',fontsize=11)
ax.grid(alpha=.15)
for a,b in zip(xx,yy):ax.annotate(f'{b:.2f}',(a,b),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
ax.text(.02,-.23,'Single CPU run, 4 OpenMP/MKL threads. No confidence intervals.\nMarker-based structural checks, not generated-answer accuracy.',transform=ax.transAxes,fontsize=8,color='#435163')
fig.suptitle('Independent CPU measurements · upstream a04ce55 · 2026-12-25',fontsize=13)
for ext in ['svg','png']:
    path=ROOT/'diagrams'/f'measured-cpu-memory-and-latency.{ext}'
    fig.savefig(path,dpi=220,bbox_inches='tight')
    print(path.name)
