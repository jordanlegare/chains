"""Retrieve public source files for read-only field replay."""
import hashlib
from pathlib import Path
from subprocess import check_call

ROOT = Path('target/edp')
EDP = 'https://edp.com/sites/default/files/document/2025-04/'
FILES = {
    'scada.csv': ('https://zenodo.org/records/21483443/files/Wind-Turbine-SCADA-signals-2017_0.csv?download=1',
                  '578acc6d5212dd047ad65493ad3469d502fc1ada2f4f49017e7119b44c3108e6'),
    'failure-2017.xlsx': (EDP+'opendata-wind-failures-2017.xlsx',
                          '85aec8f9730874432539bffb7a370bc192e93dc901713d48e7b813c443247713'),
    'log-2017.xlsx': (EDP+'Wind%2520Turbines%2520Logs%25202017.xlsx',
                      'ea55cacb94a930e927acb190909142a7df7ea544109ca986e34e4df9d9356271'),
}


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=FILES[path.name][1]:
        raise ValueError('Unexpected EDP source file: '+str(path))


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    for name,(url,_) in FILES.items():
        path=ROOT/name
        if not path.exists():
            check_call(['curl','-fsSL','--retry','2','-o',str(path),url])
        verify(path)
