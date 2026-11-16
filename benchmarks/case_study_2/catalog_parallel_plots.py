"""Summarize every requested external-reference network, including pending ones."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

def catalogue_records(paths):
    networks, provenance = {}, []
    for path in paths:
        payload = path.read_bytes()
        document = json.loads(payload)
        provenance.append(dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest(),
            source_sha256=document['source_sha256']))
        for network in document['networks']:
            key = (network['kind'], network['network'])
            if key in networks and networks[key]['phases'] and network['phases']:
                earlier = networks[key]
                has_cpu_report = any(earlier['phases'].get(phase,{}).get('report_sha256')
                                     for phase in ('coverage','extension'))
                if has_cpu_report:
                    raise ValueError('Two measured catalogue sources overlap: '+network['network'])
                network['earlier_unmeasured_attempts'] = [earlier]
            if key not in networks or network['phases']:
                networks[key] = network
    points, coverage = [], []
    required = {(worker,batch) for worker in (1,100)
                for batch in (1,10,50,100,300,500,1000)}
    first_stage = {(worker,batch) for worker in (1,100) for batch in (1,100)}
    for network in networks.values():
        valid, attempted = set(), False
        for phase in ('coverage','extension'):
            entry = network['phases'].get(phase)
            if entry is None:
                continue
            attempted = True
            if 'returncode' not in entry:
                continue
            path = Path(entry['report_path']) if 'report_path' in entry else Path(entry['output'])/'results.json'
            if not path.exists():
                continue
            payload = path.read_bytes()
            assert hashlib.sha256(payload).hexdigest()==entry['report_sha256']
            report = json.loads(payload)
            for timing in report['cpu']:
                point = dict(kind=network['kind'], network=network['network'], nodes=network['nodes'],
                    workers=timing['processes'], batch_size=timing['batch_size'],
                    median_seconds=timing['median_seconds'], solves_per_second=timing['solves_per_second'],
                    matched=timing['matched'], seconds=timing['seconds'],
                    report_path=str(path), phase=phase)
                points.append(point)
                if timing['matched']:
                    valid.add((timing['processes'],timing['batch_size']))
        family = ('Transmission' if network['kind'] == 'transmission'
                  else 'Compact distribution' if network['network'].startswith('ieee8500')
                  else 'ABC distribution')
        coverage.append(dict(family=family, network=network['network'], status=network['status'],
            attempted=attempted, matched_coverage=first_stage <= valid,
            matched_full_target=(required <= valid
                and network.get('coverage_inputs_are_extension_prefix') is True),
            valid_point_count=len(valid),
            missing_target_points=sorted(required-valid)))
    return points, coverage, provenance


def plot_catalogue(points, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    colours = {1:'#9b5265',100:'#b18462'}
    markers = {1:'s',100:'^'}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.7), sharex='col', layout='constrained')
        for column, kind in enumerate(('distribution','transmission')):
            selected = [point for point in points if point['kind'] == kind and point['batch_size'] == 100]
            for row, metric in enumerate(('median_seconds','solves_per_second')):
                axis = axes[row,column]
                for point in selected:
                    axis.scatter(point['nodes'], point[metric]*(1000 if row == 0 else 1),
                        marker=markers[point['workers']], s=15, linewidth=.7,
                        edgecolor=colours[point['workers']],
                        facecolor=colours[point['workers']] if point['matched'] else 'none')
                axis.set_xscale('log');axis.set_yscale('log')
                if not selected:
                    axis.set_ylim(1,10);axis.text(.5,.5,'Not measured yet',ha='center',transform=axis.transAxes)
                else:
                    ordinates = [point[metric]*(1000 if row == 0 else 1) for point in selected]
                    axis.set_ylim(10**np.floor(np.log10(min(ordinates))),
                                  10**np.ceil(np.log10(max(ordinates))))
                axis.set_ylabel('Batch PF time (ms)' if row == 0 else 'Power-flow solves / s')
                axis.text(0.,1.03,f'({chr(97+row*2+column)})',transform=axis.transAxes,fontweight='bold')
                if row == 1:
                    axis.set_xlabel('Number of nodes' if kind == 'distribution' else 'Number of buses')
            measured = len({point['network'] for point in selected})
            axes[0,column].set_title(('OpenDSS' if kind == 'distribution' else 'pandapower newtonpf')
                                     +f' ({measured} networks)')
            compared = {}
            for point in selected:
                if point['matched']:
                    compared.setdefault(point['network'],{})[point['workers']] = point
            paired = [pair for pair in compared.values() if {1,100} <= pair.keys()]
            if paired:
                largest = max(paired,key=lambda pair:pair[1]['nodes'])
                one,hundred = largest[1],largest[100]
                ratio = hundred['solves_per_second']/one['solves_per_second']
                axis = axes[1,column]
                axis.plot([one['nodes']]*2,[one['solves_per_second'],hundred['solves_per_second']],
                          color='#777777',linewidth=.6,zorder=0)
                axis.annotate(f'{ratio:.2f}×',
                    xy=(one['nodes'],np.sqrt(one['solves_per_second']*hundred['solves_per_second'])),
                    xytext=(-6,0),textcoords='offset points',ha='right',va='center',fontsize=7.)
        handles = [Line2D([],[],marker=markers[workers],color=colours[workers],linestyle='none',
            label=f'{workers} worker'+('s' if workers>1 else ''),markersize=4.) for workers in (1,100)]
        handles.append(Line2D([],[],marker='o',markerfacecolor='none',color='#555555',
            linestyle='none',label='Not validated',markersize=4.))
        figure.legend(handles=handles,ncol=3,loc='outside upper center',frameon=False)
        output.mkdir(parents=True,exist_ok=True)
        save_figure(figure,output,'external_catalogue')
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--metadata-only',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    snapshots = []
    for source in args.catalog:
        payload = source.read_bytes()
        checksum = hashlib.sha256(payload).hexdigest()
        target = args.output/f'catalog-{checksum}.json'
        target.write_bytes(payload);snapshots.append(target)
    points, coverage, provenance = catalogue_records(snapshots)
    totals = []
    for family in ('ABC distribution','Compact distribution','Transmission'):
        selected = [row for row in coverage if row['family']==family]
        totals.append(dict(family=family,requested=len(selected),
            attempted=sum(row['attempted'] for row in selected),
            matched_coverage=sum(row['matched_coverage'] for row in selected),
            matched_full_target=sum(row['matched_full_target'] for row in selected)))
    report = dict(as_of_utc=datetime.now(timezone.utc).isoformat(),
        scope='Saved CPU-reference measurements only. B=1/100 coverage and full seven-batch coverage are distinct; missing networks remain in the table.',
        totals=totals,networks=coverage,points=points,provenance=provenance)
    (args.output/'coverage-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.output/'coverage-summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(coverage[0]));writer.writeheader();writer.writerows(coverage)
    lines=['Family & Requested & Attempted & Matched $B=1,100$ & Matched all seven $B$ \\\\']
    lines.extend(f"{row['family']} & {row['requested']} & {row['attempted']} & {row['matched_coverage']} & {row['matched_full_target']} \\\\" for row in totals)
    (args.output/'coverage-rows.tex').write_text('\n'.join(lines)+'\n')
    if not args.metadata_only:
        plot_catalogue(points,args.output)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
