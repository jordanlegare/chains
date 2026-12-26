"""Frozen cross-machine risk replay for M29–M31. No site connections."""
import csv
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from statistics import mean
from xml.etree import ElementTree as ET

from edp_download import FILES, ROOT, verify
from metro_replay import EVENTS, load, DAY

D = datetime.fromisoformat
HOUR = timedelta(hours=1)


def sheet(name):
    with zipfile.ZipFile(ROOT/name) as book:
        strings = [''.join(el.itertext()) for el in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        for _,row in ET.iterparse(book.open('xl/worksheets/sheet1.xml')):
            if not row.tag.endswith('}row'):
                continue
            fields = {}
            for cell in row:
                if cell.get('t')=='s':
                    fields[cell.get('r')[0]]=strings[int(cell.findtext('{*}v'))]
            if row.get('r')!='1':
                yield fields
            row.clear()


def edp():
    for name in FILES:
        verify(ROOT/name)
    failure=defaultdict(list)
    service=defaultdict(list)
    for row in sheet('failure-2017.xlsx'):
        if 'A' in row:
            failure[row['A']].append(D(row['C']))
    for row in sheet('log-2017.xlsx'):
        if row.get('D','').startswith('New SERVICE state: 1'):
            service[row['C']].append(D(row['A']))
    readings=defaultdict(dict)
    excluded=Counter()
    with (ROOT/'scada.csv').open(encoding='utf-8-sig') as src:
        reader=csv.reader(src,delimiter=';')
        columns=[v.strip() for v in next(reader)]
        rpm=columns.index('Rtr_RPM_Avg')
        wind=columns.index('Amb_WindSpeed_Avg')
        for row in reader:
            try:
                t=D(row[1])
                speed,load=float(row[rpm]),float(row[wind])
                if not (0<=speed<=40 and 0<=load<=60):
                    raise ValueError()
            except (ValueError,IndexError):
                excluded['invalid']+=1
                continue
            if t in readings[row[0]]:
                excluded['duplicate']+=1
                continue
            readings[row[0]][t]=(speed,load)
    days=defaultdict(dict)
    hours=defaultdict(dict)
    for asset,values in readings.items():
        for t,(rpm,wind) in sorted(values.items()):
            day=t.replace(hour=0,minute=0,second=0)
            v=days[asset].setdefault(day,[0,0,None])
            v[0]+=1
            v[1]+=rpm>1
            v[2]=t
            if asset in ('T01','T06','T07') and t.month>=8:
                h=hours[asset].setdefault(t.replace(minute=0,second=0),[0,0,0])
                h[0]+=1
                h[1]+=rpm
                h[2]+=wind
    return days,failure,service,hours,excluded


def metro(path):
    days=load(path)
    hours=defaultdict(dict)
    with zipfile.ZipFile(path) as z, z.open('MetroPT3(AirCompressor).csv') as src:
        rows=csv.reader(io.TextIOWrapper(src))
        header=next(rows)
        oil,current=header.index('Oil_temperature'),header.index('Motor_current')
        for row in rows:
            t=D(row[1])
            if t.month in (6,7,8):
                h=hours['metro'].setdefault(t.replace(minute=0,second=0),[0,0,0])
                h[0]+=1
                h[1]+=float(row[oil])
                h[2]+=float(row[current])>2
    return days,hours


def proxy_rows(hours,family,minimum):
    for asset,values in hours.items():
        for t,(n,y,u) in sorted(values.items()):
            if n<minimum or t+HOUR not in values:
                continue
            m,z,_=values[t+HOUR]
            if m<minimum:
                continue
            # Fixed proxies: rotor rated at 20 rpm and wind at 12 m/s.
            # Compressor command is the observed motor-on fraction.
            yield family,asset,t.isoformat(),min(1,u/n/(12 if family==0 else 1)),y/n,z/m


def windows(asset,days,start,end,failures,service,samples):
    missed=Counter()
    rows=[]
    t=start
    while t<end:
        past=[days.get(t-i*DAY) for i in (1,2)]
        today=days.get(t)
        if any(not v or v[0]<samples*0.8 for v in past):
            missed['missing_inputs']+=1
        elif any(t-DAY<=s<t for s in service):
            missed['prior_day_service']+=1
        elif not today or today[0]<samples*0.8:
            missed['incomplete_outcome']+=1
        else:
            assert past[0][2]<t
            a,b=[v[1]/v[0] for v in past]
            leads=[(e-t).total_seconds()/3600 for e in failures if t<=e<t+DAY]
            rows.append(dict(asset=asset,t=t.date().isoformat(),last=past[0][2].isoformat(),
                duty=a,change=abs(a-b),leads=leads,hours=today[1]*24/samples))
        t+=DAY
    dates=[e for e in failures if start<=e<end]
    report=dict(eligible_days=len(rows),exclusions=missed,reported_incidents=len(dates),
                service_entries=sum(start<=e<end for e in service),
                eligible_incidents=sum(len(r['leads']) for r in rows))
    return rows,report


def fit(rows,key):
    cut=sorted(r[key] for r in rows)[3*len(rows)//4]
    groups=[[bool(r['leads']) for r in rows if (r[key]>=cut)==flag] for flag in (False,True)]
    return cut,[(sum(g)+1)/(len(g)+2) for g in groups]


def evaluate(rows,key,model):
    threshold,risks=model
    bins=[]
    dates=defaultdict(Counter)
    for flag in (False,True):
        group=[r for r in rows if (r[key]>=threshold)==flag]
        bins.append(dict(n=len(group),risk=risks[flag],
            observed=mean(bool(r['leads']) for r in group) if group else None))
        for r in group:
            y=bool(r['leads'])
            dates[r['t']].update(n=1,hours=r['hours'],brier=(y-risks[flag])**2,
                false=int(flag and not y),events=len(r['leads']),hits=flag*len(r['leads']),
                lead=flag*sum(r['leads']))
    def metrics(v):
        return dict(false_per_hour=v['false']/v['hours'] if v['hours'] else None,
                    recall=v['hits']/v['events'] if v['events'] else None,
                    mean_lead_h=v['lead']/v['hits'] if v['hits'] else None,
                    brier=v['brier']/v['n'])
    total=sum(dates.values(),Counter())
    rng=random.Random(31)
    blocks=list(dates.values())
    dist=defaultdict(list)
    for _ in range(1000):
        v=Counter()
        for day in rng.choices(blocks,k=len(blocks)):
            v.update(day)
        for k,x in metrics(v).items():
            if x is not None:
                dist[k].append(x)
    ci={k:[sorted(v)[int(len(v)*q)] for q in (.025,.975)] for k,v in dist.items()}
    return dict(threshold=threshold,bins=bins,operating_hours=total['hours'],hits=total['hits'],
                provisional_false=total['false'],events=total['events'],ci95=ci,**metrics(total))


def run(path):
    days,failures,service,wind_hours,excluded=edp()
    train=[]
    splits={}
    for asset in ('T09','T11'):
        rows,splits[asset]=windows(asset,days[asset],D('2017-01-03T00:00+00:00'),D('2017-08-01T00:00+00:00'),
                                   failures[asset],service[asset],144)
        train.extend(rows)
    models={k:fit(train,k) for k in ('duty','change')}
    test=[]
    for asset in ('T01','T06','T07'):
        rows,splits[asset]=windows(asset,days[asset],D('2017-08-01T00:00+00:00'),D('2018-01-01T00:00+00:00'),
                                   failures[asset],service[asset],144)
        test.extend(rows)
    metro_days,oil_hours=metro(path)
    valid_service=[s for start,end,s in EVENTS if s and s>=end]
    # Exclude active leak windows and known repair intervals.
    for day in list(metro_days):
        if any(a<day<=max(b,c or b) for a,b,c in EVENTS):
            del metro_days[day]
    later,splits['metro']=windows('metro',metro_days,D('2020-06-01'),D('2020-09-01'),
                                  [e[0] for e in EVENTS],valid_service,8640)
    with open('target/proxies.csv','w') as dst:
        writer=csv.writer(dst)
        writer.writerow(['family','asset','time','input','initial','next'])
        writer.writerows(proxy_rows(wind_hours,0,6))
        writer.writerows(proxy_rows(oil_hours,2,288))
    result=dict(splits=splits,edp_quality=excluded,fit_days=len(train),release=False)
    for name,data in [('edp',test),('metro',later)]:
        report={k:evaluate(data,k,m) for k,m in models.items()}
        a,b=report['duty'],report['change']
        report.update(verified_negative_days=0,provisional_negative_days=sum(not r['leads'] for r in data),
                      matched_positive_recall=a['hits']==b['hits'] and a['hits']>0,
                      status='inconclusive',eligible_days=len(data))
        result[name]=report
    return result


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
