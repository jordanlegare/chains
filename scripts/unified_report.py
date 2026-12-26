"""Verify and summarize the paired single-policy CSVs without fitting anything."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from next_report import FAMILIES, compare, recovery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/unified'
CHANGES = {'step','ramp','abrupt','gradual'}
CASES = CHANGES | {'nominal','high','square','cycling','nonlinear','creep','fouling',
                   'fatigue','transient'} | {f'{name}{n}' for n in (1,2)
                   for name in ('noise','bias','drift','burst','combined')}
CORE = {'unified','point','no_net','exposure','rate'}
ALL = CORE | {'same_limit','frozen','interval','m18','m25','m28','condition80','condition82','fixed'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def parse(rows, seeds, expected):
    families = defaultdict(lambda:defaultdict(dict))
    for row in rows:
        f, p, seed = row['family'], row['policy'], int(row['seed'])
        data = families[f][p]
        check(seed not in data, 'duplicate pair')
        v = Counter({k:int(row[k]) for k in ('output','planned','failures','inspections',
            'false_alarms','deadlines','downtime','labels','covered','abstain','post_n')})
        v.update(cost=float(row['cost']), post_error=float(row['post_error']),
                 width_sum=float(row['width'])*v['labels'])
        if row['recovery']:
            v['recovery'] = int(row['recovery'])
        check(v['output']==1200 and v['downtime']==v['planned']+8*v['failures'], 'workload')
        check(abs(v['cost']-3*v['planned']-28*v['failures']-0.05*v['inspections']) < 1e-7, 'cost')
        check(0 <= v['covered'] <= v['labels'] and v['deadlines']==int(v['downtime']>120), 'score')
        data[seed]=v
    check(set(families)==set(FAMILIES), 'families')
    for family in FAMILIES:
        check(set(families[family])==expected, 'missing policy')
        for p,records in families[family].items():
            check(records.keys()==set(seeds), 'incomplete pairs')
            for seed,v in records.items():
                families['fleet'][p].setdefault(seed,Counter()).update(v)
    return families


def scores(policies):
    totals = {}
    comparisons = {}
    for p,records in policies.items():
        a = Counter()
        for v in records.values():
            a.update(v)
        totals[p] = dict(mean_cost=a['cost']/len(records), failures=a['failures'],
                         false_alarms=a['false_alarms'], deadlines=a['deadlines'],
                         coverage=a['covered']/a['labels'], mean_width=a['width_sum']/a['labels'],
                         labels=a['labels'], abstentions=a['abstain'])
        if p!='unified':
            comparisons[p]=compare(policies['unified'],records)
    return dict(totals=totals, paired=comparisons)


def evaluate(name):
    result = {}
    replication = name == 'confirm'
    with gzip.open(OUT/(name+'.csv.gz'),'rt') as src:
        for case,rows in groupby(csv.DictReader(src), lambda r:r['scenario']):
            check(case not in result, 'duplicate scenario')
            seeds = range(24000,26048) if replication else (
                range(22000,22512) if case=='nominal' else range(23000,23128))
            if name == 'joint':
                seeds = range(27000,29048) if case=='nominal' else range(30000,30128)
            if name == 'integrated':
                seeds = range(31000,33048) if case=='nominal' else range(34000,34128)
            families = parse(rows,seeds,CORE if replication else ALL)
            report = {f:scores(p) for f,p in families.items()}
            fleet = report['fleet']['paired']
            gates = {p:row['passed'] for p,row in fleet.items()}
            diff = fleet['point']
            gates['interval_nonregression'] = all(diff[k]<=0 for k in
                                                 ['mean','failures','false_alarms','deadlines'])
            gates['coverage'] = all(report[f]['totals']['unified']['coverage']>=.9 for f in FAMILIES)
            if case in CHANGES:
                for f in FAMILIES+['fleet']:
                    members = FAMILIES if f=='fleet' else [f]
                    report[f]['recovery'] = {p:recovery([v for k in members for v in families[k][p].values()])
                                             for p in ('unified','m25','m28','frozen','m18')}
                r = report['fleet']['recovery']
                a = r['unified']
                gates['recovery'] = all(a['fraction']>b['fraction'] and a['failures']<=b['failures']
                                        and a['cost']<=b['cost'] for b in (r['m18'],r['frozen']))
            result[case] = dict(gates=gates, **report)
            print(name,case,*(f"{k} {v['mean']:.2f}/{v['failures']}/{v['deadlines']}/{v['false_alarms']}"
                            for k,v in fleet.items() if k in ('exposure','point','rate')), gates.get('recovery',''))
    check(set(result)==({'nominal'} if replication else CASES),'missing scenarios')
    return result


def write_table(panel, data):
    lines = ['# Paired results for '+panel, '',
        'Each cell gives mean cost difference [paired 95% interval], followed by total changes in failures / false alarms / missed deadlines. Negative favors the candidate. Bold marks a passed paired gate. Coverage is the lowest family coverage of observed inspection labels.','','| Workload | Tuned exposure | Family rate | Suppression off | Min coverage |',
        '|---|---|---|---|---|']
    def cell(row):
        cost = "{mean:+.2f} [{low:+.2f}, {high:+.2f}]".format(**row)
        counts = "{failures:+d} / {false_alarms:+d} / {deadlines:+d}".format(**row)
        label = cost + "  " + counts
        return "**"+label+"**" if row['passed'] else label
    for case, result in data.items():
        fleet = result['fleet']['paired']
        cells = [cell(fleet[p]) for p in ('exposure','rate','point')]
        coverage = min(result[f]['totals']['unified']['coverage'] for f in FAMILIES)
        lines.append('| '+' | '.join([case,*cells,f'{coverage:.2%}'])+' |')
    if CHANGES.issubset(data):
        lines.extend(['','## Recovery after full change','',
            'Each entry gives recovered histories / total histories and mean batches among those recovered. A dash means no recoveries.','',
            '| Change | Candidate | M12 | M18 | M25 | M28 |','|---|---|---|---|---|---|'])
        for case in sorted(CHANGES):
            recovery_rows = data[case]['fleet']['recovery']
            entries = []
            for policy in ('unified','frozen','m18','m25','m28'):
                row = recovery_rows[policy]
                time = '-' if row['mean_time'] is None else f"{row['mean_time']:.2f}"
                entries.append(f"{row['recovered']}/{row['histories']}, {time}")
            lines.append('| '+' | '.join([case,*entries])+' |')
    (OUT/(panel+'.md')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    for line in (OUT/'freeze.sha256').read_text().splitlines():
        digest, path = line.split()
        check(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest, 'freeze mismatch '+path)
    import sys
    panels = sys.argv[1:] or ['unified','confirm','joint','integrated']
    for panel in panels:
        check(panel in ('unified','confirm','joint','integrated'),'unknown panel')
        data = evaluate(panel)
        (OUT/(panel+'.json')).write_text(json.dumps(dict(results=data,release=False),indent=2)+'\n')
        write_table(panel,data)
