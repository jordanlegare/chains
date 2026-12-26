"""Independent cell-level tests of M29 UPS coefficients. See cell_protocol.md."""
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.io import loadmat

DIGESTS = {
    'B0005': '0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0',
    'B0006': 'fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5',
    'B0007': 'd022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b',
}


def read(cell):
    path = Path('target') / (cell + '.mat')
    if sha256(path.read_bytes()).hexdigest() != DIGESTS[cell]:
        raise ValueError('Unexpected cell file')
    cycles = loadmat(path, simplify_cells=True)[cell]['cycle']
    total = 0.
    rows = []
    for cycle in cycles:
        if cycle['type'] != 'discharge':
            continue
        data = cycle['data']
        t = data['Time']
        v = data['Voltage_measured']
        u = np.clip(np.abs(data['Current_measured']) / 2, 0, 1)
        dt = np.diff(t)/3600
        if not np.all(dt>0) or not np.isfinite(u+v+t).all() or t[-1]<600:
            raise ValueError('Incomplete discharge')
        end = int(np.argmin(np.abs(t-600)))
        rows.append((float(data['Capacity']),float(v[0]),float(v[end]),total,dt[:end],u[:end]))
        total += float(dt @ u[:-1]**2)
    return rows


def slope(points):
    return sum(x*y for x,y in points)/sum(x*x for x,_ in points)


def response(row, aging):
    # For unit sag coefficient integrate dz/dt = 4 * (load*(1+damage)-z).
    _,_,_,hours,dt,load = row
    drop = 0.
    for step,u in zip(dt,load):
        damage = min(1., math.expm1(aging*hours))
        drop += (u*(1+damage)-drop)*(-math.expm1(-4*step))
        hours += step*u*u
    return float(drop)


def fit(rows):
    initial = rows[0][0]
    aging = slope([(r[3],math.log1p(1-r[0]/initial)) for r in rows[1:]])
    sag = slope([(response(r,aging),1-r[2]/r[1]) for r in rows])
    return aging,sag


def score(rows, aging, sag):
    q0 = rows[0][0]
    q = [abs(q0*(1-min(1.,math.expm1(aging*r[3])))-r[0]) for r in rows[1:]]
    v = [abs(r[1]*(1-sag*response(r,aging))-r[2]) for r in rows]
    return dict(capacity_mae_Ah=mean(q), voltage_mae_V=mean(v))


def run():
    cells = {name:read(name) for name in DIGESTS}
    aging,sag = fit(cells.pop('B0005'))
    report = dict(fit='B0005', aging_per_hour=aging, sag=sag, heldout={}, pack_validation=False)
    for name,rows in cells.items():
        prior = score(rows,.018,.15)
        constant = score(rows,0.,0.)
        fitted = score(rows,aging,sag)
        passed = {k:fitted[k]<min(prior[k],constant[k]) for k in fitted}
        report['heldout'][name] = dict(discharges=len(rows), initial_Ah=rows[0][0],
            prior=prior, constant=constant, fitted=fitted, lower_mae=passed)
    return report


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
