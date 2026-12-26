"""Retrospective UTC-unspecified MetroPT-3 replay. Reads the original UCI archive."""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from statistics import mean

# Company report table in Data Description_Metro.pdf. The second maintenance
# date says April 30, before the May leak. Do not silently change the month.
D = datetime.fromisoformat
EVENTS = [
    (D('2020-04-18'), D('2020-04-18T23:59'), None),
    (D('2020-05-29T23:30'), D('2020-05-30T06:00'), D('2020-04-30T12:00')),
    (D('2020-06-05T10:00'), D('2020-06-07T14:30'), D('2020-06-08T16:00')),
    (D('2020-07-15T14:30'), D('2020-07-15T19:00'), D('2020-07-16')),
]
DAY = timedelta(days=1)
SPLIT = D('2020-06-01')
ARCHIVE = 'aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a'


def load(path):
    digest = hashlib.sha256()
    with open(path,'rb') as src:
        for block in iter(lambda:src.read(1024*1024),b''):
            digest.update(block)
    if digest.hexdigest()!=ARCHIVE:
        raise ValueError('expected original UCI MetroPT-3 zip')
    days = defaultdict(lambda:[0,0,None])
    prev = None
    with zipfile.ZipFile(path) as z, z.open('MetroPT3(AirCompressor).csv') as src:
        rows = csv.reader(io.TextIOWrapper(src))
        header = next(rows)
        idx = header.index('Motor_current')
        for row in rows:
            t = D(row[1])
            current = float(row[idx])
            if (prev and prev>=t) or not math.isfinite(current):
                raise ValueError('bad timestamp or reading at '+row[1])
            prev=t
            day=days[t.replace(hour=0,minute=0,second=0)]
            day[0]+=1
            day[1]+=current>2
            day[2]=t
    return days


def evaluate(days):
    forecasts=[]
    missing=[]
    # Require at least 80% of the nominal 8,640 ten-second records per day.
    t=min(days)+DAY
    while t<=max(days):
        past=days.get(t-DAY)
        current=days.get(t)
        ongoing=any(start<t<=max(end,service or end) for start,end,service in EVENTS)
        if not past or past[0]<6912:
            missing.append([t.isoformat(),'insufficient history'])
        elif ongoing:
            missing.append([t.isoformat(),'active incident or maintenance'])
        else:
            # Issue on prior telemetry alone. Outcome availability affects scoring only.
            complete=bool(current and current[0]>=6912)
            if not complete:
                missing.append([t.isoformat(),'incomplete outcome day'])
            onset=next((s for s,_,_ in EVENTS if t<=s<t+DAY),None)
            assert past[2]<t and (onset is None or onset>=t)
            forecasts.append(dict(last_input=past[2].isoformat(),forecast=t.isoformat(),
                duty=past[1]/past[0],complete=complete,onset=onset.isoformat() if onset else None))
        t+=DAY
    train=[r for r in forecasts if r['complete'] and D(r['forecast'])+DAY<=SPLIT]
    issued=[r for r in forecasts if D(r['forecast'])>=SPLIT]
    test=[r for r in issued if r['complete']]
    cut=sorted(r['duty'] for r in train)[len(train)*3//4]
    bins=[]
    for high in (False,True):
        a=[r for r in train if (r['duty']>=cut)==high]
        b=[r for r in test if (r['duty']>=cut)==high]
        risk=(1+sum(bool(r['onset']) for r in a))/(2+len(a))
        for r in issued:
            if (r['duty']>=cut)==high:
                r.update(risk=risk,alarm=risk>=0.025)
        bins.append(dict(high=high,training=len(a),later=len(b),risk=risk,
            observed=mean(bool(r['onset']) for r in b) if b else None))
    events=[]
    for start,end,service in EVENTS:
        row=next((r for r in test if r['onset']==start.isoformat()),None)
        events.append(dict(start=start.isoformat(),end=end.isoformat(),
            service=service.isoformat() if service else None,
            service_status='missing' if not service else 'conflict' if service<end else 'reported',
            later_evaluable=bool(row),
            lead_hours=(start-D(row['forecast'])).total_seconds()/3600 if row and row['alarm'] else None))
    return dict(source='https://archive.ics.uci.edu/dataset/791/metropt+3+dataset',
        archive_sha256=ARCHIVE,release=False,rows=sum(d[0] for d in days.values()),
        split=SPLIT.isoformat(),training_days=len(train),duty_cut=cut,
        later_days=len(test),later_no_report=sum(not r['onset'] for r in test),
        alarms=sum(r['alarm'] for r in test),hits=sum(r['alarm'] and bool(r['onset']) for r in test),
        brier=mean((r['risk']-bool(r['onset']))**2 for r in test),
        calibration=bins,events=events,excluded=missing,forecasts=issued)


if __name__=='__main__':
    print(json.dumps(evaluate(load(sys.argv[1])),indent=2))
