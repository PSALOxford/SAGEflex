"""Plot saved, input-matched GPU PF calls and the declared CPU primary matrix."""

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compared_measurements(primary_directory, comparisons):
    """Select primary five-call reports and qualified ratios, without solver execution."""
    primary = json.loads((primary_directory/'primary-coverage.json').read_text())
    catalogue = json.loads((primary_directory/'coverage-summary.json').read_text())
    nodes = {row['network']:row['nodes'] for row in catalogue['points']}
    sources = {row['network']:{Path(name).resolve() for name in row['reports']}
               for row in primary['networks']}
    cpu = [row for row in catalogue['points'] if row['batch_size'] in (1,100)]
    gpu, ratios, provenance = [], [], []
    gpu_keys, ratio_keys = set(), set()
    for comparison in comparisons:
        payload = comparison.read_bytes()
        document = json.loads(payload)
        provenance.append(dict(path=str(comparison), sha256=hashlib.sha256(payload).hexdigest()))
        for row in document['rows']:
            key = (row['kind'],row['network'],row['batch_size'])
            assert key not in gpu_keys, key
            gpu_keys.add(key)
            report_path = Path(row['report'])
            assert file_sha256(report_path)==row['report_sha256']
            measured = json.loads(report_path.read_text())
            if row['phase']!='complete':
                continue
            assert len(measured['seconds'])==5
            gpu.append(dict(kind=row['kind'],network=row['network'],nodes=nodes[row['network']],
                batch_size=row['batch_size'],median_seconds=row['gpu_seconds'],
                solves_per_second=row['batch_size']/row['gpu_seconds'],
                matched=row['gpu_oracle_matched'],
                own_converged_and_finite=row['solver_converged_and_finite'],
                seconds=measured['seconds'],report=str(report_path),report_sha256=row['report_sha256']))
            for paired in row['cpu']:
                cpu_path = Path(paired['source_report']).resolve()
                if cpu_path not in sources[row['network']]:
                    continue
                ratio_key = (*key,paired['processes'],str(cpu_path),paired['source_report_sha256'])
                if ratio_key in ratio_keys:
                    continue
                ratio_keys.add(ratio_key)
                assert file_sha256(cpu_path)==paired['source_report_sha256']
                if paired['speedup_cpu_over_gpu'] is None:
                    continue
                assert row['gpu_oracle_matched'] is True and paired['cpu_reference_matched'] is True
                assert paired['speedup_cpu_over_gpu']==paired['cpu_seconds']/row['gpu_seconds']
                ratios.append(dict(kind=row['kind'],network=row['network'],nodes=nodes[row['network']],
                    batch_size=row['batch_size'],workers=paired['processes'],
                    cpu_seconds=paired['cpu_seconds'],gpu_seconds=row['gpu_seconds'],
                    speedup=paired['speedup_cpu_over_gpu'],identity=paired['identity'],
                    source_report=str(cpu_path),source_report_sha256=paired['source_report_sha256']))
    return dict(scope='Heterogeneous primary B1/100 with five timed calls per point. CPU sources are the primary reports only; path aliases are deduplicated. Only supplied qualified GPU/CPU ratios are retained. No nominal-point times or validation-only KLU times are used.',
        primary_summary_sha256=file_sha256(primary_directory/'primary-coverage.json'),
        comparisons=provenance,cpu=cpu,gpu=gpu,qualified_ratios=ratios,
        gpu_requested_points=len(gpu_keys))


def plot_comparison(measurements, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    colours = {1:'#9b5265',100:'#b18462','gpu':'#448779'}
    markers = {1:'s',100:'^','gpu':'D'}
    with plt.rc_context(STYLE):
        figure,axes = plt.subplots(2,2,figsize=(5.5,3.7),sharex='col',layout='constrained')
        for column,kind in enumerate(('distribution','transmission')):
            cpu = [row for row in measurements['cpu'] if row['kind']==kind and row['batch_size']==100]
            gpu = [row for row in measurements['gpu'] if row['kind']==kind and row['batch_size']==100]
            selected = [(row,row['workers']) for row in cpu]+[(row,'gpu') for row in gpu]
            for row_index,metric in enumerate(('median_seconds','solves_per_second')):
                axis=axes[row_index,column]
                for point,series in selected:
                    axis.scatter(point['nodes'],point[metric]*(1000 if row_index==0 else 1),
                        marker=markers[series],s=13,linewidth=.65,edgecolor=colours[series],
                        facecolor=colours[series] if point['matched'] else 'none')
                ordinates=[point[metric]*(1000 if row_index==0 else 1) for point,_ in selected]
                axis.set_xscale('log');axis.set_yscale('log')
                axis.set_ylim(10**np.floor(np.log10(min(ordinates))),10**np.ceil(np.log10(max(ordinates))))
                axis.set_ylabel('Batch PF time (ms)' if row_index==0 else 'Power-flow solves / s')
                axis.text(0.,1.03,f'({chr(97+row_index*2+column)})',transform=axis.transAxes,fontweight='bold')
                if row_index==1:
                    axis.set_xlabel('Number of nodes' if kind=='distribution' else 'Number of buses')
            axes[0,column].set_title(('Distribution' if kind=='distribution' else 'Transmission')
                +f' ({len({point[0]["network"] for point in selected})} networks)')
            axis=axes[1,column]
            qualified=[row for row in measurements['qualified_ratios']
                       if row['kind']==kind and row['batch_size']==100 and row['workers']==100]
            if qualified:
                largest=max(qualified,key=lambda row:row['nodes'])
                first,second=100/largest['cpu_seconds'],100/largest['gpu_seconds']
                axis.plot([largest['nodes']]*2,[first,second],color='#777777',linewidth=.6,zorder=0)
                axis.annotate(f'{largest["speedup"]:.2f}×',
                    xy=(largest['nodes'],np.sqrt(first*second)),xytext=(-5,0),
                    textcoords='offset points',ha='right',va='center',fontsize=7.)
            grouped={}
            for point in cpu:
                if point['matched']:
                    grouped.setdefault(point['network'],{})[point['workers']]=point
            worker_pairs=[pair for pair in grouped.values() if {1,100}<=pair.keys()]
            if worker_pairs:
                largest=max(worker_pairs,key=lambda pair:pair[1]['nodes'])
                one,hundred=largest[1],largest[100]
                axis.plot([one['nodes']]*2,[one['solves_per_second'],hundred['solves_per_second']],
                          color='#777777',linewidth=.6,zorder=0)
                axis.annotate(f'{hundred["solves_per_second"]/one["solves_per_second"]:.2f}×',
                    xy=(one['nodes'],np.sqrt(one['solves_per_second']*hundred['solves_per_second'])),
                    xytext=(-5,0),textcoords='offset points',ha='right',va='center',fontsize=7.)
        handles=[Line2D([],[],color=colours[key],marker=markers[key],linestyle='none',
            label=label,markersize=4.) for key,label in ((1,'1 worker'),(100,'100 workers'),('gpu','cuDSS GPU'))]
        handles.append(Line2D([],[],color='#555555',marker='o',markerfacecolor='none',linestyle='none',
                              label='Not validated',markersize=4.))
        figure.legend(handles=handles,ncol=4,loc='outside upper center',frameon=False)
        output.mkdir(parents=True,exist_ok=True)
        save_figure(figure,output,'matched_catalogue')
        figure.canvas.draw()
        labels=[]
        for axis in figure.axes:
            visible=[label.get_text() for label in axis.get_yticklabels() if label.get_visible() and label.get_text()]
            assert visible
            labels.append(dict(xlabel=axis.get_xlabel(),ylabel=axis.get_ylabel(),visible_y_major_labels=visible))
        return labels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    snapshots=[]
    for source in args.comparison:
        payload=source.read_bytes()
        target=args.output/f'comparison-{hashlib.sha256(payload).hexdigest()}.json'
        target.write_bytes(payload);snapshots.append(target)
    measurements=compared_measurements(args.primary,snapshots)
    measurements['axis_checks']=plot_comparison(measurements,args.output)
    measurements['plot_source_sha256']=file_sha256(Path(__file__))
    (args.output/'matched-summary.json').write_text(json.dumps(measurements,indent=2)+'\n')
    print(json.dumps(dict(cpu_points=len(measurements['cpu']),gpu_points=len(measurements['gpu']),
        qualified_ratios=len(measurements['qualified_ratios']))))


if __name__=='__main__':
    main()
