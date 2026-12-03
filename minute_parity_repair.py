from __future__ import annotations

import csv
import io
import json
import os
import urllib.error
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine import (BASE, DAY_MS, EPOCH, SEAL, SEAL_DAY, Outputs, Thresholds,
                    agg_chunk, batches, checksum, collapse, day_for, download, flatten)
from raw_fill_probe import fill_batches
from verify import atomic, official, parity_reason, verify

HERE = Path(__file__).resolve().parent
RAW = HERE.parent.parent / "raw/binance/data/futures/um"
WIDTHS = {"1s": 1, "5s": 5, "15s": 15, "30s": 30, "flow1m": 60}
MINUTE = 60_000


def archive(symbol, day, feed, cache):
    if day > SEAL_DAY:
        raise ValueError(f"Outside the filename seal: {day}")
    name = f"{symbol}-{feed}-{day}.zip"
    url = f"{BASE}/daily/{feed}/{symbol}/{name}"
    cache.mkdir(parents=True, exist_ok=True)
    for folder in (RAW / "daily" / feed / symbol, cache):
        path = folder / name
        sidecar = path.with_suffix(".zip.CHECKSUM")
        if path.is_file() and sidecar.is_file():
            fields = sidecar.read_text(encoding="ascii").split()
            digest = checksum(path)
            if fields and fields[0].lower() == digest and fields[-1].lstrip("*") == name:
                return path, digest
    scratch = cache / f"{name}.{uuid4().hex}.part"
    sidecar = scratch.with_suffix(".CHECKSUM")
    download(url + ".CHECKSUM", sidecar)
    fields = sidecar.read_text(encoding="ascii").split()
    download(url, scratch)
    digest = checksum(scratch)
    if len(fields) != 2 or digest != fields[0].lower() or fields[1].lstrip("*") != name:
        raise ValueError(f"Invalid daily repair checksum: {scratch}")
    path = cache / name
    if path.exists():
        path = cache / f"{uuid4().hex}-{name}"
    os.rename(scratch, path)
    os.rename(sidecar, path.with_suffix(".zip.CHECKSUM"))
    return path, digest


def read_day(path, day, feed, wanted, threshold):
    start = (day - EPOCH).days * DAY_MS
    parts = []
    previous_time = previous_id = -1
    raw = feed == "trades"
    for batch in fill_batches(path) if raw else batches(path, str(day), 8 << 20):
        if not len(batch):
            continue
        def values(name):
            return batch.column(name).to_numpy(zero_copy_only=False)
        ts = values("time" if raw else "transact_time")
        ids = values("id" if raw else "agg_trade_id")
        if (ts.min() < start or ts.max() >= start + DAY_MS or ts.max() > SEAL
                or ts[0] < previous_time or (np.diff(ts) < 0).any()
                or ids[0] <= previous_id or (np.diff(ids) <= 0).any()):
            raise ValueError(f"Daily repair sequence or timestamp violation: {path.name}")
        previous_time, previous_id = ts[-1], ids[-1]
        keep = wanted[(ts - start) // MINUTE]
        if not keep.any():
            continue
        quantity = values("qty" if raw else "quantity")[keep].astype(float)
        count = (np.ones(len(quantity), dtype=np.int64) if raw else
                 (values("last_trade_id")[keep] - values("first_trade_id")[keep] + 1))
        if (count < 1).any():
            raise ValueError(f"Invalid trade count: {path.name}")
        parts.append(agg_chunk((ts[keep], values("price")[keep], quantity,
                                count, ~values("is_buyer_maker")[keep]), threshold))
    return collapse(flatten(parts), 1)[0] if parts else None


def flow_records(table):
    records = table.select(["open_time", "close", "volume", "taker_buy_volume"])
    return {t: (c, v, b) for t, c, v, b in zip(*(column.to_pylist() for column in records.columns))}


def select_minutes(seconds, good):
    mask = np.isin(seconds["open_time"] // MINUTE * MINUTE, list(good))
    return {key: value[mask] for key, value in seconds.items()}


def build_repairs(symbol, month, failed, refs, thresholds, work, no_1s):
    outputs = defaultdict(list)
    evidence = []
    remaining = set(failed)
    by_day = defaultdict(set)
    for minute in failed:
        by_day[day_for(minute)].add(minute)
    for day, minutes in sorted(by_day.items()):
        bounds = thresholds.apply(day)
        start = (day - EPOCH).days * DAY_MS
        if not str(day).startswith(month) or day > SEAL_DAY:
            raise ValueError(f"Repair outside month or seal: {day}")
        for feed in ("trades", "aggTrades"):
            if not minutes:
                break
            wanted = np.zeros(1440, dtype=bool)
            wanted[[(minute - start) // MINUTE for minute in sorted(minutes)]] = True
            try:
                path, sha = archive(symbol, day, feed, HERE / "work/daily-parity-raw")
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                evidence.append(dict(day=str(day), feed=feed, outcome="HTTP 404", attempted=sorted(minutes)))
                continue
            seconds = read_day(path, day, feed, wanted, bounds[0])
            actual = {}
            if seconds is not None:
                rows, _ = collapse(seconds, 60)
                actual = dict(zip(rows["open_time"], zip(rows["close"], rows["volume"], rows["taker_buy_volume"])))
            good = {t for t in minutes if t in actual and not parity_reason(refs.get(t), actual[t])}
            evidence.append(dict(day=str(day), feed=feed, sha256=sha, attempted=sorted(minutes), fixed=sorted(good)))
            if not good:
                continue
            folder = work / f"{day}-{feed}"
            folder.mkdir()
            writer = Outputs(SimpleNamespace(output=folder, symbol=symbol, month=month, no_1s=no_1s))
            try:
                writer.add(select_minutes(seconds, good), bounds)
            finally:
                for parquet in writer.writers.values():
                    parquet.close()
            for kind, file in writer.paths.items():
                table = pq.ParquetFile(file).read()
                if feed == "trades":
                    # Raw fills have no exchange aggregate IDs.
                    index = table.schema.get_field_index("agg_trade_count")
                    table = table.set_column(index, "agg_trade_count", pa.nulls(len(table), table.schema.field(index).type))
                outputs[kind].append(table)
            minutes -= good
            remaining -= good
    return outputs, remaining, evidence


def gap_rows(schema, flagged, width):
    starts = np.repeat(np.array(sorted(flagged), dtype=np.int64), 60 // width)
    starts += np.tile(np.arange(0, MINUTE, width * 1000), len(flagged))
    return pa.Table.from_arrays([
        pa.array(starts, type=field.type) if field.name == "open_time" else
        pa.array(starts + width * 1000 - 1, type=field.type) if field.name == "close_time" else
        pa.nulls(len(starts), type=field.type)
        for field in schema], schema=schema)


def ordered(table):
    return table.take(pc.sort_indices(table, sort_keys=[("open_time", "ascending")]))


def patch_boundary(flow, seconds_path, affected):
    if not affected:
        return flow
    seconds = pq.ParquetFile(seconds_path).read(columns=["open_time", "close"])
    ts = seconds["open_time"].to_numpy()
    closes = seconds["close"].to_numpy()
    starts = flow["open_time"].to_numpy()
    column = flow.schema.get_field_index("largest_1s_close_to_close_bp")
    result = flow.column(column).to_pylist()
    for i in np.flatnonzero(np.isin(starts, sorted(affected))):
        if flow["minute_ok"][int(i)].as_py() == 0:
            continue
        lo, hi = np.searchsorted(ts, [starts[i], starts[i] + MINUTE])
        if lo == hi:
            continue
        first = max(lo, 1)
        current = np.arange(first, hi)
        current = current[(ts[current] - ts[current - 1]) == 1000]
        finite = current[np.isfinite(closes[current]) & np.isfinite(closes[current - 1])]
        result[i] = float(np.max(np.abs(closes[finite] / closes[finite - 1] - 1) * 1e4)) if len(finite) else None
    return flow.set_column(column, flow.schema.field(column), pa.array(result, type=pa.float64()))


def rewrite(source, target, kind, additions, failed, flagged, seconds_path):
    part = pq.ParquetFile(source)
    overlay = ordered(pa.concat_tables([*additions, gap_rows(part.schema_arrow, flagged, WIDTHS[kind])]))
    times = overlay["open_time"].to_numpy()
    index = 0

    def chunks():
        nonlocal index
        for batch in part.iter_batches(batch_size=65_536):
            ts = batch.column("open_time").to_numpy()
            end = int(np.searchsorted(times, ts[-1], side="right"))
            updated = overlay.slice(index, end - index)
            baseline = batch.filter(~np.isin(ts // MINUTE * MINUTE, sorted(failed)))
            index = end
            yield ordered(pa.concat_tables([pa.Table.from_batches([baseline]), updated]))
        yield overlay.slice(index)

    schema = part.schema_arrow
    if kind == "flow1m":
        flow = pa.concat_tables(list(chunks()))
        flags = (~np.isin(flow["open_time"].to_numpy(), sorted(flagged))).astype(np.uint8)
        flow = flow.append_column("minute_ok", pa.array(flags))
        if seconds_path is not None:
            flow = patch_boundary(flow, seconds_path, failed | {t + MINUTE for t in failed})
        pq.write_table(flow, target, compression="zstd")
    else:
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for table in chunks():
                if len(table):
                    writer.write_table(table)


def precompute(folder, listing, sketch_dir):
    base = folder.parent / "runner-daily-parity"
    base.mkdir(exist_ok=True)
    cache = base / "official"
    summary = verify(folder, cache, base / "original", listing=listing)
    if not summary["errors"]:
        return
    receipt = json.loads((folder/"receipt.json").read_text(encoding="utf-8"))
    receipt["official_listing"] = listing
    refs = official(receipt, cache)
    flow = pq.ParquetFile(folder / receipt["files"]["flow1m"]["file"]).read()
    observed = flow_records(flow)
    failed = {t for t in refs.keys() | observed.keys() if parity_reason(refs.get(t), observed.get(t))}
    symbol, month = receipt["symbol"], receipt["month"]
    thresholds = Thresholds(sketch_dir, date.fromisoformat(listing), symbol=symbol, month=month)
    work = base / uuid4().hex
    work.mkdir()
    additions, flagged, evidence = build_repairs(symbol, month, failed, refs, thresholds, work,
                                                "1s" not in receipt["files"])
    manifest = dict(symbol=symbol, month=month, original_flow=receipt["files"]["flow1m"]["sha256"],
                    failed=sorted(failed), flagged=sorted(flagged), archives=evidence, files={})
    bundle = work / "runner-daily-repair.zip"
    with zipfile.ZipFile(bundle, "x", allowZip64=True) as out:
        for kind, parts in additions.items():
            shard = work / f"overlay-{kind}.parquet"
            pq.write_table(pa.concat_tables(parts), shard, compression="zstd")
            manifest["files"][kind] = dict(name=shard.name, sha256=checksum(shard))
            out.write(shard, shard.name)
        out.writestr("manifest.json", json.dumps(manifest))
    os.rename(bundle, folder / bundle.name)


def load_precomputed(folder, work, receipt, failed, refs):
    bundle = folder / "runner-daily-repair.zip"
    if not bundle.is_file():
        return None
    target = work / "runner-precomputed"
    target.mkdir()
    try:
        with zipfile.ZipFile(bundle) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if (manifest["symbol"], manifest["month"], manifest["original_flow"], set(manifest["failed"])) != (
                    receipt["symbol"], receipt["month"], receipt["files"]["flow1m"]["sha256"], failed):
                raise ValueError("Runner and local initial parity differ")
            flagged = set(manifest["flagged"])
            if not flagged <= failed:
                raise ValueError("Runner flags include an originally passing minute")
            fixed = failed - flagged
            by_kind = {}
            if set(manifest["files"]) != (set(receipt["files"]) if fixed else set()):
                raise ValueError("Runner overlay lacks an output layer")
            for kind, info in manifest["files"].items():
                name = f"overlay-{kind}.parquet"
                if info["name"] != name or kind not in WIDTHS:
                    raise ValueError("Unexpected runner overlay name")
                shard = target / name
                with archive.open(name) as incoming, shard.open("xb") as out:
                    import shutil
                    shutil.copyfileobj(incoming, out)
                if checksum(shard) != info["sha256"]:
                    raise ValueError("Runner overlay checksum mismatch")
                table = pq.ParquetFile(shard).read()
                starts = table["open_time"].to_numpy()
                ends = table["close_time"].to_numpy()
                if (set(starts // MINUTE * MINUTE) != fixed or len(starts) != len(set(starts))
                        or np.any(ends > SEAL) or np.any(ends != starts + WIDTHS[kind]*1000-1)
                        or np.any(starts % (WIDTHS[kind]*1000))):
                    raise ValueError(f"Runner overlay timestamp mismatch: {kind}")
                if kind == "flow1m" and any(parity_reason(refs[t], row) for t,row in flow_records(table).items()):
                    raise ValueError("Runner overlay fails independent local strict parity")
                by_kind[kind] = [table]
        return defaultdict(list, by_kind), flagged, manifest["archives"]
    except Exception as error:
        atomic(target/"rejected.txt", f"{type(error).__name__}: {error}\n")
        return None


def repair(folder, receipt, cache, report, summary, listing, sketch_dir):
    symbol, month = receipt["symbol"], receipt["month"]
    refs = official(receipt, cache)
    flow_path = folder / receipt["files"]["flow1m"]["file"]
    flow = pq.ParquetFile(flow_path).read()
    observed = flow_records(flow)
    failed = {t for t in refs.keys() | observed.keys() if parity_reason(refs.get(t), observed.get(t))}
    if len(failed) != summary["errors"]:
        raise ValueError("Initial parity disagrees with verifier")
    work = report / f"repair-{uuid4().hex}"
    work.mkdir(parents=True)
    thresholds = Thresholds(sketch_dir, date.fromisoformat(listing), symbol=symbol, month=month)
    prepared = load_precomputed(folder, work, receipt, failed, refs)
    if prepared is None:
        prepared = build_repairs(symbol, month, failed, refs, thresholds, work, "1s" not in receipt["files"])
    additions, flagged, evidence = prepared
    summary["repair_compute"] = "github" if (work/"runner-precomputed").is_dir() and not (
        work/"runner-precomputed/rejected.txt").is_file() else "local"
    repaired = {t: values for t, values in observed.items() if t not in failed}
    for table in additions["flow1m"]:
        repaired.update(flow_records(table))
    still_bad = {t for t in refs.keys() | repaired.keys()
                 if parity_reason(refs.get(t), repaired.get(t))}
    if not still_bad.issubset(flagged) or any(t in repaired for t in flagged):
        raise ValueError("Post-repair strict parity disagrees with the flag set")
    active = sum(volume > 0 for _, volume, _ in refs.values())
    if not active:
        raise ValueError("No reference minutes with trading")
    share = len(flagged) / active
    output = {}
    seconds_path = None
    for kind in sorted(receipt["files"], key=lambda k: WIDTHS[k]):
        info = receipt["files"][kind]
        target = work / info["file"]
        if failed or kind == "flow1m":
            rewrite(folder / info["file"], target, kind, additions[kind], failed, flagged, seconds_path)
        else:
            os.link(folder / info["file"], target)
        reader = pq.ParquetFile(target)
        if kind == "1s":
            seconds_path = target
        if kind == "flow1m":
            published = reader.read()
            actual = flow_records(published.filter(pc.equal(published["minute_ok"], 1)))
            if actual != repaired:
                raise ValueError("Published flow differs from the verified repair")
            if set(published.filter(pc.equal(published["minute_ok"], 0))["open_time"].to_pylist()) != flagged:
                raise ValueError("Published minute flags differ from repair decisions")
        output[kind] = dict(file=info["file"], bytes=target.stat().st_size,
                            rows=reader.metadata.num_rows, sha256=checksum(target))
    with io.StringIO(newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["open_time", "utc_day", "reason", "official_close_volume_buy", "original_close_volume_buy"])
        for t in sorted(flagged):
            writer.writerow([t, day_for(t), parity_reason(refs.get(t), observed.get(t)), refs.get(t), observed.get(t)])
        atomic(HERE / f"FAILED_MINUTES_{symbol}_{month}.csv", file.getvalue())
    summary.update(status="READY_DEGRADED" if share > .01 else "READY",
                   failing_before=len(failed), failing_after=len(flagged),
                   flagged_share=share, trading_minutes=active, compared_minutes=output["flow1m"]["rows"],
                   bytes=sum(info["bytes"] for info in output.values()))
    if "1s" in output:
        summary["rows"] = output["1s"]["rows"]
    atomic(work / "parity-repair.json", json.dumps(dict(summary=summary, archives=evidence, files=output), indent=2))
    return work, output, summary



if __name__ == "__main__":
    import sys
    precompute(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
