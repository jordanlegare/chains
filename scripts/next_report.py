"""Score immutable M24–M28 CSVs. No policy fitting or threshold selection."""
import csv
import gzip
import json
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]/'reports/next'
FAMILIES = ['pump','filter','chiller','servo','ups','sensor']
REGIMES = ['stationary','drift','abrupt','gradual']
HOLDS = ['fatigue','transient','square','high','nonlinear','cycling']


def load(path):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with gzip.open(path,'rt') as src:
        for row in csv.DictReader(src):
            scenario,family,p = [row[k] for k in ('scenario','family','policy')]
            data = groups[scenario][family][p]
            seed = int(row['seed'])
            assert seed not in data
            v = Counter({k:int(row[k]) for k in ('output','planned','failures','false_alarms','inspections','downtime','deadlines','post_n','labels','covered','abstain')})
            v.update(cost=float(row['cost']),post_error=float(row['post_error']),width=float(row['width']))
            assert v['output']==1200 and v['downtime']==8*v['failures']+v['planned']
            assert abs(v['cost']-3*v['planned']-28*v['failures']-0.05*v['inspections'])<1e-7
            if row['alarm']:
                v['delay']=int(row['alarm'])-int(row['onset'])
            if row['recovery']:
                v['recovery']=int(row['recovery'])
            data[seed]=v
    retry = path.name.startswith('followup')
    holdout=path.name.startswith("holdout")
    assert set(groups)==({"creep","fouling"} if holdout else set(REGIMES+HOLDS+([] if retry else ["nominal"])))
    for scenario, families in groups.items():
        assert set(families)==set(FAMILIES)
        start,n = ((12000,128) if scenario in REGIMES else (14000,512) if scenario=='nominal'
                   else (15000,512) if scenario in HOLDS[:2] else (16000,64))
        if holdout:
            start,n=20000,512
        if retry:
            start += 5000 if scenario in REGIMES else 3000
        for family,policies in list(families.items()):
            for p,rows in policies.items():
                assert set(rows)==set(range(start,start+n))
                for seed,vals in rows.items():
                    families['fleet'][p].setdefault(seed,Counter()).update(vals)
        for rows in families['fleet'].values():
            assert all(v['output']==7200 for v in rows.values())
    return groups


def compare(a,b):
    assert a.keys()==b.keys()
    delta=[round(a[s]['cost']-b[s]['cost'],7) for s in a]
    n=len(a)
    radius={64:1.99834,128:1.97883,512:1.96462,2048:1.96113}[n]*stdev(delta)/n**0.5
    counts={k:sum(a[s][k]-b[s][k] for s in a) for k in ('failures','deadlines','false_alarms')}
    return dict(n=n,mean=mean(delta),low=mean(delta)-radius,high=mean(delta)+radius,
                wins=sum(x<0 for x in delta),losses=sum(x>0 for x in delta),
                passed=mean(delta)+radius<0 and max(counts.values())<=0,**counts)


def detection(rows,changed):
    delays=[v['delay'] for v in rows.values() if 'delay' in v]
    false=sum(d<0 or not changed for d in delays)
    true=[d for d in delays if changed and d>=0]
    passed=false/len(rows)<=.05 and (not changed or
            (len(true)/len(rows)>=.9 and median(true)<=360))
    return dict(histories=len(rows),false_alarms=false,detected=len(true),
                missed=len(rows)-len(true) if changed else 0,
                median_delay=median(true) if true else None,passed=passed)


def recovery(rows):
    times=[r['recovery'] for r in rows if 'recovery' in r]
    return dict(histories=len(rows),recovered=len(times),fraction=len(times)/len(rows),
                unrecovered=len(rows)-len(times),mean_time=mean(times) if times else None,
                post_mae=sum(r['post_error'] for r in rows)/sum(r['post_n'] for r in rows),
                failures=sum(r['failures'] for r in rows),cost=sum(r['cost'] for r in rows))


def summarize(groups):
    result={}
    for name,families in groups.items():
        item=result[name]={}
        if name in REGIMES:
            item['detector']={f:detection(families[f]['fixed'],name in REGIMES[2:]) for f in FAMILIES}
            if name in REGIMES[2:]:
                comp=item['recovery']={}
                for f in [*FAMILIES,'fleet']:
                    comp[f]={p:recovery([v for k in (FAMILIES if f=='fleet' else [f])
                                         for v in families[k][p].values()]) for p in ['scaled','m18','frozen']}
                new=comp['fleet']['scaled']
                item['recovery_pass']=all(new['fraction']>old['fraction'] and new['cost']<=old['cost']
                        and new['failures']<=old['failures'] for old in [comp['fleet']['m18'],comp['fleet']['frozen']])
            continue
        for f,policies in families.items():
            a='guard' if name=='nominal' else 'scaled'
            scores=item[f]={p:compare(policies[a],rows) for p,rows in policies.items() if p!=a}
            if name=='nominal':
                scores['legacy_switch']=compare(policies['frozen'],policies['matched'])
                scores['interval_minus_frozen']=compare(policies['interval'],policies['frozen'])
                if f!='fleet':
                    scores['uncertainty']={}
                    for p in ['interval','frozen']:
                        totals=sum(policies[p].values(),Counter())
                        scores['uncertainty'][p]=dict(labels=totals['labels'],coverage=totals['covered']/totals['labels'],
                            width=totals['width']/len(policies[p]),abstentions=totals['abstain'],
                            cost=totals['cost']/len(policies[p]),deadlines=totals['deadlines'])
        item['passed']=all(item['fleet'][p]['passed'] for p in (['late'] if name=='nominal' else ['rate','exposure']))
    return result


if __name__=='__main__':
    fresh=summarize(load(ROOT/"holdout.csv.gz"))
    (ROOT/"holdout.json").write_text(json.dumps(fresh,indent=2)+"\n")
    retry=summarize(load(ROOT/'followup.csv.gz'))
    (ROOT/'followup.json').write_text(json.dumps(retry,indent=2)+'\n')
    results=summarize(load(ROOT/'pairs.csv.gz'))
    (ROOT/'study.json').write_text(json.dumps(results,indent=2)+'\n')
    for name,item in results.items():
        if name in REGIMES:
            print(name,[(f,v['false_alarms'],v['missed'],v['median_delay']) for f,v in item['detector'].items()])
            if 'recovery' in item:
                print(item['recovery_pass'],item['recovery']['fleet'])
        else:
            print(name,item['passed'],[(p,round(v['mean'],3),v['failures'],v['deadlines']) for p,v in item['fleet'].items()])
