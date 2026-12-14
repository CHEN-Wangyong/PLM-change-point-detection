"""Read and aggregate Beijing air quality observations."""
import io
import zipfile
import numpy as np
import pandas as pd
SITES = ['Aotizhongxin', 'Dongsi', 'Guanyuan', 'Gucheng', 'Nongzhanguan', 'Tiantan', 'Wanliu', 'Wanshouxigong']
COLS = ['PM2.5', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']

def read_data(path):
    with zipfile.ZipFile(path) as outer:
        inner_names = [x for x in outer.namelist() if x.endswith('PRSA2017_Data_20130301-20170228.zip')]
        if inner_names:
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_names[0]))) as inner:
                return read_csv_members(inner)
        return read_csv_members(outer)

def read_csv_members(z):
    data = {}
    for name in z.namelist():
        if not name.endswith('.csv') or 'PRSA_Data_' not in name:
            continue
        a = pd.read_csv(z.open(name))
        station = a.station.iloc[0]
        if station not in SITES:
            continue
        a.index = pd.to_datetime(a[['year', 'month', 'day', 'hour']])
        a = a.sort_index()
        if len(a) != 35064 or not a.index.is_unique or (not (a.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()):
            raise ValueError(f'Unexpected hourly time index: {station}')
        data[station] = a[COLS]
    if set(data) != set(SITES):
        raise ValueError('Missing required stations')
    return data

def longest_complete(d):
    good = d.notna().all(axis=1)
    groups = (~good).cumsum()
    return max((x for _, x in d[good].groupby(groups[good])), key=len)

def prepare(path):
    raw = read_data(path)
    ss = {}
    for station, a in raw.items():
        a = a.dropna().reindex(a.index)
        g = a.resample('D')
        ss[station] = g.mean().where(g.count() >= 12)
    stack = pd.concat(ss, names=['station', 'date'])
    count = stack.groupby(level='date').count().iloc[:, 0]
    df = longest_complete(stack.groupby(level='date').mean().where(count >= 6, axis=0))
    df.index.name = 'date'
    for c in ['PM2.5', 'SO2', 'NO2', 'CO', 'O3']:
        df[c] = np.log1p(df[c])
    return df
