from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from decimal_volume import quantity_units

from engine import (BASE, SEAL, SEAL_DAY, EPOCH, checksum, day_for, days_between,
                    download, month_range)

KLINES = (Path(r"D:\CRYPTO\market_all\klines"), Path(r"C:\CRYPTO_market_all\klines"))

def kline_path(symbol, period, cache):
    name = f"{symbol}-1m-{period}.zip"
    for root in KLINES:
        path = root / symbol / name
        if path.is_file():
            return path
    grain = "daily" if len(period) == 10 else "monthly"
    url = f"{BASE}/{grain}/klines/{symbol}/1m/{name}"
    result = cache/name
    if not result.is_file():
        temp = result.with_suffix(".part")
        sidecar = result.with_suffix(".CHECKSUM")
        download(url, temp)
        download(url + ".CHECKSUM", sidecar)
        fields = sidecar.read_text(encoding="ascii").split()
        if len(fields) != 2 or fields[1].lstrip("*") != name or checksum(temp) != fields[0].lower():
            raise ValueError(f"Invalid official kline checksum: {name}")
        os.replace(temp, result)
    return result

def official_rows(path):
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one official minute CSV: {path}")
        with archive.open(members[0]) as member, io.TextIOWrapper(member, encoding="utf-8-sig") as file:
            for row in csv.reader(file):
                if not row or not row[0].isdigit():
                    continue
                start, end = int(row[0]), int(row[6])
                assert end <= SEAL
                if start % 60_000 or end != start + 59_999:
                    raise ValueError(f"Wrong official minute timestamp: {start}, {end}")
                yield start, (float(row[4]), float(row[5]), float(row[9]))

def official(receipt, cache):
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    symbol, month = receipt["symbol"], receipt["month"]
    if month > "2025-11":
        raise ValueError("Month beyond the seal")
    start, end = month_range(month)
    periods = [month]
    if month == "2025-11" or all(len(item["name"].rsplit(".", 1)[0].split("-aggTrades-")[-1]) == 10
                                for item in receipt["archives"]):
        periods = [str(d) for d in days_between(max(start, date.fromisoformat(receipt["official_listing"])) if "official_listing" in receipt else max(start, day_for(receipt["first_ts"])), end)]
    for period in periods:
        for ts, row in official_rows(kline_path(symbol, period, cache)):
            if not (start <= day_for(ts) <= end) or ts in records:
                raise ValueError(f"Wrong or duplicate record in official minutes: {ts}")
            records[ts] = row
    if not records:
        raise ValueError("Missing official minute coverage")
    return records

def parity_reason(want, got):
    if want is None or got is None:
        if want and got is None and not (want[1] or want[2]):
            return None
        return "missing_tick" if got is None else "missing_kline"
    return "parity" if any((
        want[0] != got[0],
        abs(want[1]-got[1]) > max(abs(want[1])*0.001, 5e-9),
        abs(want[2]-got[2]) > max(abs(want[2])*0.001, 5e-9),
    )) else None


def compare(folder, receipt, cache, flow_only=False):
    files = receipt["files"]
    summary = {"symbol": receipt["symbol"], "month": receipt["month"],
               "rows": receipt["seconds_rows"], "first_ts": receipt["first_ts"],
               "last_ts": receipt["last_ts"], "bytes": receipt["output_bytes"]}
    for kind, file in files.items():
        if flow_only and kind != "flow1m":
            continue
        path = folder / file["file"]
        footer = pq.ParquetFile(path)
        if path.stat().st_size != file["bytes"] or checksum(path) != file["sha256"] or footer.metadata.num_rows != file["rows"]:
            raise ValueError(f"Parquet transport error: {file['file']}")
        check = {"open_time", "close_time", "volume"}
        if not check <= set(footer.schema.names):
            raise ValueError(f"Incomplete schema: {file['file']}")
        count = volume = exact_bar_units = 0
        last = -1
        for batch in footer.iter_batches(columns=sorted(check)):
            ts, close, qty = (batch.column(name).to_numpy() for name in ("open_time", "close_time", "volume"))
            assert int(close.max()) <= SEAL
            if ts[0] <= last or (np.diff(ts) <= 0).any():
                raise ValueError(f"Non-monotone output timestamps: {file['file']}")
            count += len(ts)
            if kind == "1s":
                exact_bar_units += quantity_units(batch.column("volume"))
            volume = math.fsum((volume, math.fsum(qty)))
            last = int(ts[-1])
        source_units = sum(row["raw_quantity_units"] for row in receipt["stats"].values())
        if kind == "1s" and exact_bar_units != source_units:
            raise ValueError(f"Exact 1s Parquet quantity mismatch: {exact_bar_units} vs {source_units}")
        exact_qty = source_units / 100_000_000
        if count != file["rows"] or not math.isclose(volume, exact_qty, rel_tol=1e-14, abs_tol=5e-9):
            raise ValueError(f"Volume conservation failure: {kind}: {count}, {volume} vs {exact_qty}")
    references = official(receipt, cache)
    path = folder / files["flow1m"]["file"]
    flow = pq.read_table(path, columns=["open_time", "close", "volume", "taker_buy_volume"])
    rows = {r["open_time"]: (r["close"], r["volume"], r["taker_buy_volume"]) for r in flow.to_pylist()}
    errors = []
    failed_close = failed_volume = failed_buy = missing = 0
    day_base, day_buy = {}, {}
    for ts in sorted(references.keys() | rows.keys()):
        want, got = references.get(ts), rows.get(ts)
        if want and got is None and not (want[1] or want[2]):
            continue
        if want is None or got is None:
            missing += 1
            errors.append((ts, "missing_tick" if got is None else "missing_kline", want, got))
            continue
        close_bad = want[0] != got[0]
        volume_bad = abs(want[1]-got[1]) > max(abs(want[1])*0.001, 5e-9)
        buy_bad = abs(want[2]-got[2]) > max(abs(want[2])*0.001, 5e-9)
        failed_close += close_bad
        failed_volume += volume_bad
        failed_buy += buy_bad
        if parity_reason(want, got):
            errors.append((ts, "parity", want, got))
        day = str(day_for(ts))
        for store, i in ((day_base, 1), (day_buy, 2)):
            pair = store.setdefault(day, [0.0, 0.0])
            pair[0] += want[i]
            pair[1] += got[i]
    summary.update(official_minutes=len(references), compared_minutes=len(rows),
                   errors=len(errors), failed_close=failed_close, failed_volume=failed_volume,
                   failed_taker_buy=failed_buy, missing_minutes=missing,
                   worst_daily_base_relative=max((abs(a-b)/a for a, b in day_base.values() if a), default=0.),
                   worst_daily_buy_relative=max((abs(a-b)/a for a, b in day_buy.values() if a), default=0.),
                   status="FAIL" if errors else "PASS")
    return summary, errors

def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".d1tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)

def verify(folder, cache, report, flow_only=False, listing=None):
    report.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((folder/"receipt.json").read_text(encoding="utf-8"))
    if listing is not None:
        receipt["official_listing"] = listing
    summary, errors = compare(folder, receipt, cache, flow_only)
    progress = {"summary": summary, "archive_sha256": receipt["archives"], "gaps": receipt["gaps"]}
    atomic(report/"verification.json", json.dumps(progress, indent=2)+"\n")
    with (report/"minute_errors.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([("open_time", "reason", "official_close_volume_buy", "tick_close_volume_buy"),
                                     *errors])
    print(json.dumps(summary), flush=True)
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.folder, args.cache, args.report)["status"] == "PASS" else 3)

