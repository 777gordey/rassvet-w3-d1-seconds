from __future__ import annotations

import argparse
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as acsv

from engine import (BASE, SEAL, SEAL_DAY, EPOCH, agg_chunk, batches, checksum,
                    collapse, flatten, month_range)
from verify import official_rows

HERE = Path(__file__).resolve().parent
RAW = HERE.parent.parent/"raw/binance/data/futures/um"
OFFICIAL = HERE.parent.parent/"market_all/klines/BTCUSDT/BTCUSDT-1m-2024-08.zip"
RAW_TYPES = dict(zip(("id", "price", "qty", "quote_qty", "time", "is_buyer_maker"),
                   (pa.int64(),pa.float64(),pa.float64(),pa.float64(),pa.int64(),pa.bool_())))

def fill_batches(path):
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members)!=1:
            raise ValueError(f"Unexpected CSV count: {path.name}")
        with archive.open(members[0]) as member:
            header = not member.readline(1024).split(b",")[0].isdigit()
        with archive.open(members[0]) as member:
            yield from acsv.open_csv(member,read_options=acsv.ReadOptions(
                    column_names=list(RAW_TYPES),block_size=16<<20,skip_rows=int(header),use_threads=False),
                    convert_options=acsv.ConvertOptions(column_types=RAW_TYPES))

def time_bounds(period):
    from datetime import date
    first,last = month_range(period) if len(period)==7 else (date.fromisoformat(period),date.fromisoformat(period))
    assert last <= SEAL_DAY
    return (first-EPOCH).days*86_400_000, ((last-EPOCH).days+1)*86_400_000-1

def source(period, feed):
    root = RAW/("daily" if len(period)==10 else "monthly")/feed/"BTCUSDT"
    path = root/f"BTCUSDT-{feed}-{period}.zip"
    sidecar = path.with_suffix(".zip.CHECKSUM")
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(path)
    current = checksum(path)
    fields = sidecar.read_text(encoding="ascii").split()
    if len(fields)!=2 or current!=fields[0].lower() or fields[1].lstrip("*")!=path.name:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return path,current

def result(period, feed, references):
    start_time = time.monotonic()
    lower, upper = time_bounds(period)
    path,digest = source(period,feed)
    parts = []
    carry = None
    seen = 0
    last_ts = last_id = None
    for batch in fill_batches(path) if feed=="trades" else batches(path,period,16<<20):
        ts,price = (batch.column(name).to_numpy() for name in
                    (("time","price") if feed=="trades" else ("transact_time","price")))
        assert ts.max() <= SEAL
        if ts.min()<lower or ts.max()>upper or (last_ts is not None and ts[0]<last_ts) or np.any(ts[1:]<ts[:-1]):
            raise ValueError(f"Timestamp order or period mismatch at {ts[:2]}")
        ids=batch.column("id" if feed=="trades" else "agg_trade_id").to_numpy()
        if (last_id is not None and ids[0]<=last_id) or np.any(ids[1:]<=ids[:-1]):
            raise ValueError(f"ID order mismatch at {ids[:2]}")
        last_ts,last_id=ts[-1],ids[-1]
        qty = batch.column("qty").to_numpy() if feed=="trades" else np.array(
            batch.column("quantity").to_numpy(zero_copy_only=False),dtype=np.float64)
        buy = ~batch.column("is_buyer_maker").to_numpy(zero_copy_only=False)
        seen+=len(ts)
        secs=agg_chunk((ts,price,qty,np.ones(len(ts),dtype=np.int64),buy),math.nan)
        mins,_=collapse(secs,60)
        parts.append(mins)
    bars,_=collapse(flatten(parts),60)
    observed={int(t):(p,v,b) for t,p,v,b in zip(bars["open_time"],bars["close"],bars["volume"],bars["taker_buy_volume"])}
    counts={"errors":0,"close":0,"base":0,"buy":0,"missing":0}
    samples=[]
    for t in sorted(references.keys() | observed.keys()):
        want,got=references.get(t),observed.get(t)
        if want and got is None and not (want[1] or want[2]):
            continue
        if want is None or got is None:
            counts["errors"]+=1
            counts["missing"]+=1
            if len(samples)<10:
                samples.append({"t":t,"want":want,"got":got})
            continue
        flags=(want[0]!=got[0],abs(want[1]-got[1])>max(want[1]*.001,5e-9),
               abs(want[2]-got[2])>max(want[2]*.001,5e-9))
        if any(flags):
            counts["errors"]+=1
            for key,flag in zip(("close","base","buy"),flags):
                counts[key]+=int(flag)
            if len(samples)<10:
                samples.append({"t":t,"want":want,"got":got})
    return dict(feed=feed, period=period, sha256=digest, zip_bytes=path.stat().st_size,
                official_minutes=len(references), tick_rows=seen, counts=counts, sample_errors=samples,
                elapsed_s=round(time.monotonic()-start_time,3))

def run(period):
    lower,upper=time_bounds(period)
    if not OFFICIAL.is_file():
        raise FileNotFoundError(OFFICIAL)
    refs={ts:r for ts,r in official_rows(OFFICIAL) if lower<=ts<=upper}
    results=[result(period,feed,refs) for feed in ("trades","aggTrades")]
    out=HERE/f"FILL_PROBE_BTC_{period}.json"
    out.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    for item in results:
        print({k:v for k,v in item.items() if k not in ("sample_errors","sha256")},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("period",choices=("2024-08","2024-08-01"))
    run(parser.parse_args().period)

