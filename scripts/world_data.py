"""Rebuild the offline economic activity extract and simplified map with Python 3."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

cache = Path(sys.argv[1])
cache.mkdir(exist_ok=True, parents=True)


def fetch(name, url):
    target = cache / name
    if not target.exists():
        urlretrieve(url, target)
    return target


ilo = fetch("ilo.csv", "https://rplumber.ilo.org/data/indicator/?id=EMP_2EMP_SEX_ECO_NB_A")
wb = fetch("wb.zip", "https://api.worldbank.org/v2/en/indicator/NV.IND.MANF.CD?downloadformat=csv")
earth = fetch("world.json", "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson")
sections = "ABCDEFGHIJKLMNOPQRS"
with zipfile.ZipFile(wb) as archive:
    filename = next(n for n in archive.namelist() if n.startswith("Metadata_Country"))
    entries = csv.DictReader(io.TextIOWrapper(archive.open(filename), encoding="utf-8-sig"))
    names = {r["Country Code"]: r["TableName"] for r in entries if r["Region"]}
names["TWN"] = "Taiwan"
series = {}
with ilo.open(encoding="utf-8-sig") as src:
    for r in csv.DictReader(src):
        code, year = r["ref_area"], int(r["time"])
        key = r["classif1"].removeprefix("ECO_ISIC4_")
        if (code in names and year <= 2024 and r["sex"] == "SEX_T"
                and len(key) == 1 and key in sections and r["obs_value"]):
            cells = series.setdefault(code, {}).setdefault(year, {})
            assert key not in cells
            cells[key] = round(float(r["obs_value"]) * 1000)

with Path("data/activity.csv").open("w", encoding="utf-8", newline="") as dest:
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow(["iso", "name", "year", *sections])
    for code, years in sorted(series.items()):
        year = max(y for y, cells in years.items() if len(cells) == len(sections))
        writer.writerow([code, names[code], year, *(years[year][s] for s in sections)])

# Equirectangular 1:110m outlines. Small territories remain accessible in the table.
paths = {}
for feature in json.loads(earth.read_text())["features"]:
    props = feature["properties"]
    code = props["ISO_A3"]
    if code == "-99":
        code = props["ADM0_A3"]
    if code == "ATA":
        continue
    geo = feature["geometry"]
    shapes = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
    paths[code] = "".join("M" + " ".join(f"{round((x+180)*3,1)},{round((85-y)*3,1)}"
                         for x, y in ring) + "Z" for poly in shapes for ring in poly)
Path("data/outlines.json").write_text(json.dumps(paths, separators=(",", ":"))+"\n")
