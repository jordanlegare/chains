"""Recompute comparisons and one-at-a-time prices from immutable paired event counts."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / 'reports/cycle'
BASE = dict(inspections=0.05, planned=2, failures=20, downtime=1)
REQUIRED = ['exposure', 'condition80', 'condition82', 'rate']


def compare(a, b):
    assert a.keys() == b.keys()
    n = len(a)
    diff = [round(a[s]['cost'] - b[s]['cost'], 6) for s in a]
    margin = {64: 1.99834, 512: 1.96462, 2048: 1.96113}[n] * stdev(diff) / n**0.5
    delta = {k: sum(a[s][k]-b[s][k] for s in a)
             for k in ['failures', 'deadlines', 'false_alarms']}
    high = mean(diff)+margin
    return dict(pairs=n, mean=mean(diff), low=mean(diff)-margin, high=high,
                wins=sum(x < 0 for x in diff), losses=sum(x > 0 for x in diff),
                passes=high < 0 and max(delta.values()) <= 0, **delta)


def summarize(rows):
    totals = sum(rows.values(), Counter())
    n = len(rows)
    out = {k: totals[k] for k in ['failures','abstain','deadlines','false_alarms','planned','output']}
    out.update(mean_cost=totals['cost']/n)
    return out


def sensitivity(policies):
    counts = {p:sum(data.values(),Counter()) for p,data in policies.items()}
    result = {}
    for key, price in BASE.items():
        def cost(p, x):
            return counts[p]['cost']+(x-price)*counts[p][key]
        crossings = {}
        for p in policies:
            if p == 'neural':
                continue
            slope = counts['neural'][key]-counts[p][key]
            crossing = (cost(p,0)-cost('neural',0))/slope if slope else None
            crossings[p] = crossing if crossing is not None and 0 <= crossing <= price*4 else None
        all_crossings = []
        for p,q in combinations(policies,2):
            slope = counts[p][key]-counts[q][key]
            if slope:
                x = (cost(q,0)-cost(p,0))/slope
                if 0 <= x <= 4*price:
                    all_crossings.append(dict(pair=[p,q],price=x))
        result[key] = dict(neural_break_even=crossings, crossings=all_crossings, rankings=[
            dict(price=x, low_to_high=sorted(policies,key=lambda p:cost(p,x)))
            for x in (price*m for m in (0,0.5,1,2,4))])
    return result


def analyze(path):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    seen = set()
    recovery = defaultdict(list)
    with gzip.open(path, 'rt') as src:
        for row in csv.DictReader(src):
            name = row['scenario']+'_'+row['severity']
            family, seed, p = row['family'], int(row['seed']), row['policy']
            identity = (name,family,p,seed)
            assert identity not in seen
            seen.add(identity)
            v = Counter({k:int(row[k]) for k in [*BASE,'deadlines','false_alarms','output','abstain','post_labels']})
            v['post_error'] = float(row['post_error'])
            v['cost'] = float(row['cost'])
            assert v['output'] == 1200 and v['downtime'] == 8*v['failures']+v['planned']
            assert abs(v['cost']-sum(v[k]*price for k,price in BASE.items())) < 1e-8
            for group in ([name, family] if name=='nominal_0' else [name]):
                groups[group][p][seed].update(v)
            if row['recovery']:
                recovery[name,p].append(int(row['recovery']))
    expected_seeds = set(range(7000,9048) if path.name.startswith('replicate') else range(4000,4512))
    assert len(groups)==(7 if path.name.startswith('replicate') else 23)
    result = {}
    for group, policies in groups.items():
        expected = 1200 if '_' not in group else 7200
        seeds = expected_seeds
        if group.startswith(('step_', 'ramp_')):
            seeds = set(range(6200,6264))
        elif '_' in group and group!='nominal_0':
            seeds = set(range(5000,5064))
        assert all(set(rows)==seeds for rows in policies.values())
        assert all(v['output']==expected for rows in policies.values() for v in rows.values())
        item = result[group] = dict(scores={p:summarize(rows) for p,rows in policies.items()})
        if 'adaptive' in policies:
            for p,rows in policies.items():
                v = sum(rows.values(), Counter())
                times = recovery[group,p]
                item['scores'][p].update(post_mae=v['post_error']/v['post_labels'],
                    recovered=len(times), no_recovery=len(rows)*6-len(times),
                    mean_recovery=mean(times) if times else None)
            item['adaptive_minus_frozen'] = compare(policies['adaptive'], policies['neural'])
        else:
            comparisons = item['neural_minus'] = {
                p:compare(policies['neural'],data) for p,data in policies.items() if p!='neural'}
            item['passes'] = all(comparisons[p]['passes'] for p in REQUIRED)
            if group=='nominal_0':
                item['sensitivity'] = sensitivity(policies)
    return result


if __name__ == '__main__':
    for source in ['trials','replicate']:
        report = analyze(ROOT/(source+'.csv.gz'))
        (ROOT/(source+'.json')).write_text(json.dumps(report, indent=2)+'\n')
        print(source,report['nominal_0']['neural_minus']['exposure'])
