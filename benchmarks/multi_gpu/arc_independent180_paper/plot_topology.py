"""Draw independently sampled120feeder device placements from the archived physical fleet."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from sageflex.viz_tools.grid import _build_feeder_layout
from benchmarks.paper_style import STYLE

root=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path(__file__).parent/'figures')
out=parser.parse_args().output
out.mkdir(parents=True,exist_ok=True)
with np.load(root/'src/sageflex/data/networks/ieee8500/network.npz') as archive:
    a={k:archive[k] for k in archive.files}
names=a['bus_names']; hv=int(np.flatnonzero(np.char.upper(names)=='HVMV_SUB_HSB')[0])
def branches(key):
    pairs=a[key]
    return pd.DataFrame({'busA':names[pairs[:,0]],'busB':names[pairs[:,1]]})
model=SimpleNamespace(bus_df=pd.DataFrame({'name':names,'load_type':['S']+['PQ']*(len(names)-1)}),
    line_df=branches('line_bus_pairs'),transformer_df=branches('transformer_bus_pairs'),
    bus_positions=a['bus_positions'],bus_directions=a['bus_directions'])
primary_phase=a['bus_primary_phase'][a['node_bus'][3:]]-1
feeder=SimpleNamespace(pf_model=model,phase_ids=primary_phase,phase_bus_indices=a['node_bus'][3:],
    line_amp_limit=300.,v_min=.9,v_max=1.1)
run=root/'benchmarks/multi_gpu/results/train-h100nvl94x2-b4-e16-du10-pu40-lr600-control180-load040-independent120-20261120/attempt-02'
with np.load(run/'fleet-sampling.npz') as fleet:all_meters=fleet['local_net_index'].copy()
assert all_meters.shape==(120,8500)
meters=all_meters[0]
types=np.repeat(['battery','heat_pump','gen'],[2834,2833,2833])
layout=_build_feeder_layout(feeder,meters,device_types=types)
positions=layout.bus_positions
center=(positions.min(0)+positions.max(0))/2
span=max(np.ptp(positions,axis=0))
bus=(positions-center)/span
devices=(layout.device_positions-center)/span
phase=primary_phase[meters]
pairs=np.concatenate([a['line_bus_pairs'],a['transformer_bus_pairs']])
# Source and shared HV buses occur once; copied feeders retain their other edges.
private_pairs=pairs[~np.any(np.isin(pairs,[0,hv]),axis=1)]
hv_neighbours=np.unique(pairs[np.any(pairs==hv,axis=1)])
hv_neighbours=hv_neighbours[(hv_neighbours!=hv)&(hv_neighbours!=0)]
colors=('#0077cc','#00a832','#ed1740')
for font in (Path.home()/'.local/share/fonts/sageflex-times-new-roman').glob('*.TTF'):
    font_manager.fontManager.addfont(font)
font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
plt.rcParams.update(STYLE)
fig=plt.figure(figsize=(5.5,7.2),facecolor='white')
ax=fig.add_axes([.01,.33,.98,.60])
detail=fig.add_axes([.25,.015,.50,.30])
shared=np.array([.95,.1]);source=shared+np.array([0,.45])
layouts=[(np.zeros(2),1.5,0.)]
for ring,(count,radius) in enumerate(zip([8,17,25,32,37],[1.9,3.6,5.3,7.,8.7])):
    for angle in np.linspace(0,2*np.pi,count,endpoint=False)+(ring%2)*.09:
        layouts.append((radius*np.array([np.cos(angle),np.sin(angle)]),1.5,angle+np.pi/2))
assert len(layouts)==120
zoom_index=min(range(len(layouts)),key=lambda index:layouts[index][0][1])
connections=[]
for index,(offset,scale,angle) in enumerate(layouts):
    local_layout=_build_feeder_layout(feeder,all_meters[index],device_types=types)
    devices=(local_layout.device_positions-center)/span
    phase=primary_phase[all_meters[index]]
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    b=bus@rotation.T*scale+offset;d=devices@rotation.T*scale+offset
    if index==zoom_index:
        zoom_bus=bus@rotation.T
        zoom_devices=devices@rotation.T
        zoom_phase=phase.copy()
        zoom_device_bus_indices=local_layout.device_bus_indices.copy()
        bounds=np.vstack([b,d])
        zoom_min=bounds.min(axis=0)-.08
        zoom_max=bounds.max(axis=0)+.08
    for neighbour in hv_neighbours:connections.append([shared,b[neighbour]])
    ax.add_collection(LineCollection(b[private_pairs],colors='#414b56',linewidths=.065,
                                    alpha=1.,zorder=2,rasterized=True))
    for label,marker in [('battery','o'),('heat_pump','s'),('gen','^')]:
        for p,color in enumerate(colors):
            selected=(types==label)&(phase==p)
            ax.scatter(*d[selected].T,s=.135,marker=marker,c=color,
                       linewidths=0,alpha=1.,zorder=3,rasterized=True)
ax.add_collection(LineCollection(connections,colors='#64717e',linewidths=.09,alpha=.6,zorder=0))
ax.plot(*np.stack([source,shared]).T,c='#404b56',lw=.5,zorder=4)
ax.scatter(*source,marker='*',s=20,facecolor='white',edgecolor='#233449',linewidths=.6,zorder=5)
ax.scatter(*shared,s=5,c='#233449',zorder=5)
ax.annotate('Slack source',source,xytext=(9,12),textcoords='offset points',fontsize=7,
            bbox=dict(facecolor='white',edgecolor='none',pad=.5,alpha=.9),
            arrowprops=dict(arrowstyle='-',lw=.4,color='#233449'),zorder=6)
ax.annotate('Shared HV',shared,xytext=(9,-12),textcoords='offset points',fontsize=7,
            bbox=dict(facecolor='white',edgecolor='none',pad=.5,alpha=.9),
            arrowprops=dict(arrowstyle='-',lw=.4,color='#233449'),zorder=6)
ax.add_patch(Rectangle(zoom_min,*(zoom_max-zoom_min),fill=False,edgecolor='#64717e',lw=.6,zorder=7))
detail_pairs=private_pairs
detail.add_collection(LineCollection(zoom_bus[detail_pairs],colors='#737d88',linewidths=.18,
                                     zorder=1,rasterized=True))
detail.add_collection(LineCollection(np.stack([zoom_bus[zoom_device_bus_indices],zoom_devices],axis=1),
                                     colors='#b2bac2',linewidths=.08,zorder=2,rasterized=True))
phase=zoom_phase
for label,marker in [('battery','o'),('heat_pump','s'),('gen','^')]:
    for p,color in enumerate(colors):
        selected=(types==label)&(phase==p)
        detail.scatter(*zoom_devices[selected].T,s=.65,marker=marker,c=color,linewidths=0,zorder=3,rasterized=True)
detail.autoscale();detail.set_aspect('equal');detail.axis('off')
window_bottom,window_top=detail.get_ylim()
for neighbour in hv_neighbours:
    x,y=zoom_bus[neighbour]
    detail.plot([x,x],[y,window_top],color='#404b56',lw=.5,zorder=4)
detail.text(x-.015,window_top-.015,'To shared HV',ha='right',va='top',fontsize=7)
detail.set_ylim(window_bottom,window_top)
detail.add_patch(Rectangle((0,0),1,1,transform=detail.transAxes,fill=False,
                          edgecolor='#64717e',lw=.6,clip_on=False))
for x,corner in ((zoom_min[0],0),(zoom_max[0],1)):
    fig.add_artist(ConnectionPatch(xyA=(x,zoom_min[1]),coordsA=ax.transData,
        xyB=(corner,1),coordsB=detail.transAxes,color='#64717e',lw=.6,zorder=0))
handles=[Line2D([],[],color=c,marker='o',ls='',label='Phase '+p,markersize=4) for p,c in zip('ABC',colors)]
handles += [Line2D([],[],color='#555555',marker=m,ls='',label=t,markersize=4)
            for t,m in [('Battery','o'),('Heat pump','s'),('Generator','^')]]
handles=[handles[i] for i in (0,3,1,4,2,5)]
fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,.995),frameon=False)
ax.set(xlim=(-9.8,9.8),ylim=(-9.8,9.8),aspect='equal');ax.axis('off')
for extension in ('png','pdf'):
    fig.savefig(out/f'ieee8500_120_concentric.{extension}',dpi=600,facecolor='white')
print(out)
