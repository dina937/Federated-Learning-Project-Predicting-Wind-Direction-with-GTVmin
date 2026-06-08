"""
Fetch FMI weather observations for 30 stations -> fmi_data_30.csv
=================================================================
Output schema matches your original fmi_data.csv:
    station_id, timestamp, wind_speed, wind_direction,
    temperature, humidity, air_pressure

Source : FMI open data WFS API (https://opendata.fmi.fi) -- free, no key.
Query  : fmi::observations::weather::timevaluepair
Range  : 2024-05-01 -> 2025-05-01 (one year). Edit START/END below.

RUN ON YOUR OWN MACHINE (FMI API is not reachable from the Claude sandbox):
    pip install requests pandas
    python fetch_fmi_30_stations.py

The API caps each request at ~7 days of hourly data, so the script loops
week-by-week per station. 30 stations x ~52 weeks ~= 1500 small requests;
budget 20-40 min. It retries on failure and paces requests politely.
"""

import time
import datetime as dt
from xml.etree import ElementTree as ET

import requests
import pandas as pd

# --------------------------------------------------------------------------- #
# 30 selected stations: fmisid, name, region  (balanced national coverage)
# --------------------------------------------------------------------------- #
STATIONS = [
    # Selection strategy: KEEP DENSE CLUSTERS (strong KNN-vs-FC test).
    # These are the 30 stations with the smallest nearest-neighbour distance.
    # --- Kittila fell cluster (~1 km apart) ---
    (101987, "Kittila Kenttarova",                "NC"),
    (101985, "Kittila Matorova",                  "NC"),
    (778135, "Kittila Lompolonvuoma",             "NC"),
    # --- Helsinki cluster (~2.5 km) ---
    (100971, "Helsinki Kaisaniemi",               "SC"),
    (101004, "Helsinki Kumpula",                  "SC"),
    (100996, "Helsinki Harmaja",                  "SC"),
    (101009, "Helsinki Malmi airfield",           "SC"),
    (874863, "Espoo Tapiola",                     "SC"),
    # --- Kilpisjarvi pair (~2.6 km) ---
    (102017, "Enontekio Kilpisjarvi Saana",       "NW"),
    (102016, "Enontekio Kilpisjarvi",             "NW"),
    # --- Vaasa pair (~7 km) ---
    (101485, "Vaasa Klemettila",                  "MW"),
    (101462, "Vaasa airport",                     "MW"),
    # --- Aland cluster ---
    (100917, "Jomala Jomalaby",                   "SW"),
    (100929, "Maarianhamina Lotsberget",          "SW"),
    (100909, "Lemland Nyhamn",                    "SW"),
    (151048, "Lumparland Langnas harbour",        "SW"),
    (100928, "Kumlinge",                          "SW"),
    # --- Lappeenranta cluster (~18-22 km) ---
    (101252, "Lappeenranta Hiekkapakka",          "SE"),
    (101246, "Lappeenranta Konnunsuo",            "SE"),
    (101237, "Lappeenranta airport",              "SE"),
    # --- Oulu / Ostrobothnia cluster (~30-35 km) ---
    (101786, "Oulu airport",                      "MC"),
    (101787, "Siikajoki Ruukki",                  "MC"),
    (101776, "Hailuoto Keskikyla",                "MC"),
    (100540, "Raahe Lapaluoto",                   "MC"),
    (101695, "Haapavesi Mustikkamaki",            "MC"),
    (101690, "Ylivieska airfield",                "MC"),
    # --- East lakes pairs (~40 km) ---
    (101254, "Parikkala Koitsanlahti",            "SE"),
    (101441, "Savonlinna Punkaharju Laukansaari", "SE"),
    (101609, "Juuka Niemela",                     "ME"),
    (101636, "Lieksa Lampela",                    "ME"),
]

START = "2024-05-01T00:00:00Z"
END   = "2025-05-01T00:00:00Z"
TIMESTEP_MIN = 60                       # 60 = hourly
OUT_CSV = "fmi_data_30.csv"

# FMI parameter code -> your column name
PARAMS = {
    "windspeedms":   "wind_speed",
    "winddirection": "wind_direction",
    "t2m":           "temperature",
    "rh":            "humidity",
    "p_sea":         "air_pressure",
}
WFS_URL = "https://opendata.fmi.fi/wfs"
NS = {"wml2": "http://www.opengis.net/waterml/2.0"}


def week_ranges(start_iso, end_iso, days=7):
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    cur = dt.datetime.strptime(start_iso, fmt)
    end = dt.datetime.strptime(end_iso, fmt)
    step = dt.timedelta(days=days)
    while cur < end:
        chunk_end = min(cur + step, end)
        yield cur.strftime(fmt), chunk_end.strftime(fmt)
        cur = chunk_end


def fetch_chunk(fmisid, start_iso, end_iso):
    params = {
        "service": "WFS", "version": "2.0.0", "request": "getFeature",
        "storedquery_id": "fmi::observations::weather::timevaluepair",
        "fmisid": fmisid, "starttime": start_iso, "endtime": end_iso,
        "timestep": TIMESTEP_MIN, "parameters": ",".join(PARAMS.keys()),
    }
    r = requests.get(WFS_URL, params=params, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    rows = {}
    cols = list(PARAMS.values())
    for idx, ts in enumerate(root.findall(".//wml2:MeasurementTimeseries", NS)):
        if idx >= len(cols):
            break
        col = cols[idx]
        for pt in ts.findall(".//wml2:MeasurementTVP", NS):
            t = pt.find("wml2:time", NS).text
            v = pt.find("wml2:value", NS).text
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
            rows.setdefault(t, {})[col] = v
    return rows


def fetch_station(fmisid, name):
    print(f"  {fmisid}  {name:34s} ...", end="", flush=True)
    acc = {}
    for s, e in week_ranges(START, END):
        for attempt in range(3):
            try:
                for t, vals in fetch_chunk(fmisid, s, e).items():
                    acc.setdefault(t, {}).update(vals)
                break
            except Exception as ex:
                if attempt == 2:
                    print(f"[{s[:10]}!]", end="")
                else:
                    time.sleep(2)
        time.sleep(0.3)
    print(f" {len(acc)} rows")
    out = []
    for t in sorted(acc):
        row = {"station_id": fmisid, "timestamp": t}
        for col in PARAMS.values():
            row[col] = acc[t].get(col)
        out.append(row)
    return out


def main():
    print(f"Fetching {len(STATIONS)} stations, {START[:10]} -> {END[:10]}\n")
    frames = []
    for fmisid, name, _region in STATIONS:
        frames.extend(fetch_station(fmisid, name))
    df = pd.DataFrame(frames, columns=["station_id", "timestamp", "wind_speed",
                                       "wind_direction", "temperature",
                                       "humidity", "air_pressure"])
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}: {len(df)} rows across {df['station_id'].nunique()} stations")


if __name__ == "__main__":
    main()