"""Independent hydraulic coefficients and drive incident calibration. Standard library only."""
import csv
import hashlib
import io
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def archive(name, checksum):
    path = Path('target') / (name + '.zip')
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError('Unexpected archive ' + name)
    return ZipFile(path)


def hydraulics():
    # A cycle has the same load program in each leakage state. Regress mean
    # delivered flow against leakage grade at that program's operating point.
    with archive('hydraulic', '24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2') as z:
        conditions = [list(map(int, line.split())) for line in z.open('profile.txt')]
        grades = [row[2] for row in conditions]
        flows = []
        for line in z.open('FS1.txt'):
            samples = list(map(float, line.split()))
            assert len(samples) == 600
            flows.append(sum(samples)/600)
    assert len(grades) == len(flows) == 2205
    split = 1323
    train, test = grades[:split], grades[split:]
    # Exploratory refit after inspecting the cooler strata. The aggregate
    # fit and the original holdout remain visible alongside the follow-up.
    subset = [(g, y) for g,y,row in zip(train,flows,conditions) if row[0] == 20]
    x0,y0 = map(mean,zip(*subset))
    beta = sum((g-x0)*(y-y0) for g,y in subset)/sum((g-x0)**2 for g,y in subset)
    followup = dict(fit=len(subset), slope=beta, intercept=y0-beta*x0, tests=[])
    for cooler in (20,100):
        examples = [(g,y) for g,y,row in zip(test,flows[split:],conditions[split:]) if row[0]==cooler]
        followup['tests'].append(dict(cooler=cooler,n=len(examples),
            mae=mean(abs(y-y0-beta*(g-x0)) for g,y in examples),
            constant_mae=mean(abs(y-y0) for _,y in examples)))
    base = mean(flows[:split])
    center = mean(train)
    slope = sum((g-center)*(y-base) for g,y in zip(train,flows))/sum((g-center)**2 for g in train)
    intercept = base - slope*center
    rows = list(zip(test, flows[split:]))
    result = []
    for grade in range(3):
        y = [v for g,v in rows if g == grade]
        pred = intercept+slope*grade
        result.append(dict(grade=grade, n=len(y), predicted=pred, observed=mean(y),
                           mae=mean(abs(v-pred) for v in y)))
    calibrated = mean(abs(y-intercept-slope*g) for g,y in rows)
    constant = mean(abs(y-base) for _,y in rows)
    return dict(fit=split, test=len(rows), flow_unit='L/min', intercept=intercept,
                slope_per_grade=slope, grades=result, heldout_mae=calibrated,
                constant_mae=constant, lower_mae=calibrated<constant,
                exploratory=followup, longitudinal_wear_validated=False)


def drive_days(z):
    for path in sorted(p for p in z.namelist() if Path(p).stem.startswith(('2013-', '2014-')) and p.endswith('.csv')):
        day = date.fromisoformat(Path(path).stem)
        table = csv.reader(io.TextIOWrapper(z.open(path), encoding='utf8'))
        header = next(table)
        a,b = [header.index('smart_'+k+'_raw') for k in ('5','197')]
        drives = {}
        for row in table:
            if row[0] != str(day) or row[4] not in ('0','1') or not row[1]:
                raise ValueError('Invalid snapshot')
            serial = row[1]
            if serial in drives:
                raise ValueError('Duplicate drive-day')
            bucket = None
            if row[a] and row[b] and min(int(row[a]),int(row[b])) >= 0:
                bucket = 2*int(int(row[a])>0)+int(int(row[b])>0)
            drives[serial] = (int(row[4]), bucket)
        yield day, drives


def metrics(counts, risks, baseline):
    n = sum(counts[::2])
    failures = sum(counts[1::2])
    def brier(r):
        return sum((counts[2*i]-counts[2*i+1])*p*p + counts[2*i+1]*(1-p)**2
                   for i,p in enumerate(r))/n
    score = brier(risks)
    ref = brier([baseline]*4)
    return dict(brier=score, baseline_brier=ref, delta=score-ref, observed=failures/n,
                calibration_error=sum(abs(counts[2*i]*p-counts[2*i+1]) for i,p in enumerate(risks))/n)


def drives(archives):
    train = [0]*8
    last = {}
    prev = None
    split = {}
    failed = set()
    reports = {}
    for year,z in archives:
        test = []
        exclusions = Counter()
        for day, rows in drive_days(z):
            testing = year == 2014 or day.month >= 9
            counts = [0]*8 if testing else train
            if testing:
                test.append(counts)
            if prev is None or (day-prev).days != 1:
                exclusions['discontinuities_including_start'] += 1
                last = {}
            if testing:
                exclusions['missing_next_snapshot'] += sum(split[s] and not last[s][0] for s in last.keys()-rows.keys())
            for serial,(failure,_) in rows.items():
                if serial not in split:
                    split[serial] = bool(hashlib.sha256(serial.encode()).digest()[0] % 2)
                if split[serial] != testing:
                    continue
                prior = last.get(serial)
                if prior is None or prior[1] is None or serial in failed:
                    key = 'test' if testing else 'fit'
                    exclusions[key+'_no_eligible_history'] += 1
                    exclusions[key+'_excluded_failures'] += failure
                    continue
                idx = prior[1]*2
                counts[idx] += 1
                counts[idx+1] += failure
            failed.update(s for s,(f,_) in rows.items() if f)
            last,prev = rows,day
        reports[str(year)] = score(train,test,exclusions)
    return reports


def score(train,test,exclusions):
    # A calendar gap can leave a day with zero scorable pairs. Sampling
    # only those days yields an undefined Brier score.
    test = [day for day in test if sum(day[::2])]
    if not test or not sum(train[::2]):
        raise ValueError("Missing training or evaluation pairs")
    total = [sum(col) for col in zip(*test)]
    base = (sum(train[1::2])+1)/(sum(train[::2])+2)
    risks = [(train[i+1]+1)/(train[i]+2) for i in range(0,8,2)]
    bins = [dict(smart5_positive=bool(i&2), smart197_positive=bool(i&1),
                 fit_days=train[i*2], fit_failures=train[i*2+1], risk=p,
                 test_days=total[i*2], test_failures=total[i*2+1],
                 observed=total[i*2+1]/total[i*2] if total[i*2] else None)
            for i,p in enumerate(risks)]
    rng = random.Random(3301)
    samples = [metrics([sum(c) for c in zip(*rng.choices(test,k=len(test)))], risks,base)
               for _ in range(1000)]
    point = metrics(total,risks,base)
    bounds = {key:[sorted(s[key] for s in samples)[idx] for idx in (25,975)] for key in point}
    return dict(days=len(test), eligible_drive_days=sum(total[::2]), incidents=sum(total[1::2]),
                enough_incidents=sum(total[1::2])>=20, exclusions=exclusions, bins=bins,
                baseline=base, ci95=bounds, **point)


if __name__ == '__main__':
    with archive('drives','7f5a53e79b16e695b4b034955806bb3bb194534b169f6eca460dfd3dc48096fe') as y13, \
         archive('drives2014','a16ae31ab9b5ac73fcd64554e4d4d49cdbcd2a22bcae73bcebcf0426ce859ef5') as y14:
        print(json.dumps(dict(hydraulic=hydraulics(), drives=drives([(2013,y13),(2014,y14)]),
                              release=False),indent=2))
