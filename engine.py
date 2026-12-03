from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from decimal_volume import quantity_units

if os.name == "nt":
    for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[setting] = "1"

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as acsv
import pyarrow.parquet as pq

if os.name == "nt":
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

BASE = "https://data.binance.vision/data/futures/um"
SEAL = 1763164799999
SEAL_DAY = date(2025, 11, 14)
EPOCH = date(1970, 1, 1)
DAY_MS = 86_400_000
BINS_PER_DOUBLING = 256
SCALE = 100_000_000
UNITS = pa.decimal128(28, 8)
TRADE_TYPES = dict(zip(
    ("agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"),
    (pa.int64(), pa.float64(), UNITS, pa.int64(), pa.int64(), pa.int64(), pa.bool_()),
))
MAX_FIELDS = ("high", "max_trade_qty")
SUM_FIELDS = ("volume", "quote_volume", "taker_buy_volume", "trade_count", "agg_trade_count",
              "large_print_count", "large_print_volume")
KINDS = (1, 5, 15, 30, 60)

def day_for(ts):
    return EPOCH + timedelta(days=int(ts) // DAY_MS)

def month_range(month):
    start = date.fromisoformat(month + "-01")
    return start, min(SEAL_DAY, start.replace(day=calendar.monthrange(start.year, start.month)[1]))

def days_between(start, end):
    return [start + timedelta(days=i) for i in range((end-start).days+1)]

def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def download(url, output):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as response, output.open("wb") as file:
                shutil.copyfileobj(response, file, 1 << 20)
            return
        except (OSError, urllib.error.URLError) as exc:
            if getattr(exc, "code", None) in (403, 404) or attempt == 2:
                raise
            time.sleep(2**attempt)

def raw_archive(symbol, period, cache, raw_roots):
    grain = "daily" if len(period) == 10 else "monthly"
    if (grain == "daily" and date.fromisoformat(period) > SEAL_DAY) or (
            grain == "monthly" and period >= "2025-11"):
        raise ValueError(f"Outside the filename seal: {period}")
    name = f"{symbol}-aggTrades-{period}.zip"
    url = f"{BASE}/{grain}/aggTrades/{symbol}/{name}"
    location = next((path for root in raw_roots
                     for path in (root / grain / "aggTrades" / symbol / name, root / symbol / name)
                     if path.is_file()), None)
    cached = cache / name
    published_sidecar = cache / (name + ".CHECKSUM")

    def expected(path):
        fields = path.read_text(encoding="ascii").strip().split()
        if len(fields) != 2 or not re.fullmatch(r"[a-fA-F0-9]{64}", fields[0]) or fields[1].lstrip("*") != name:
            raise ValueError(f"Wrong checksum sidecar: {path.name}")
        return fields[0].lower()

    def public_sidecar():
        if not published_sidecar.is_file():
            temp = published_sidecar.with_suffix(".part")
            download(url + ".CHECKSUM", temp)
            expected(temp)
            os.replace(temp, published_sidecar)
        return expected(published_sidecar)

    wanted = None
    if location is not None:
        local_sidecar = location.with_suffix(".zip.CHECKSUM")
        try:
            wanted = expected(local_sidecar) if local_sidecar.is_file() else public_sidecar()
            local_digest = checksum(location)
            if local_digest == wanted:
                return location, local_digest
            print(f"Checksum mismatch on existing source, preserved: {location.name}", flush=True)
        except ValueError as exc:
            print(f"Existing source checksum invalid, preserved: {exc}", flush=True)
    wanted = public_sidecar()
    if cached.is_file():
        cached_digest = checksum(cached)
        if cached_digest == wanted:
            return cached, cached_digest
        os.replace(cached, cache / f"{name}.invalid-{cached_digest[:12]}")
    temporary = cached.with_suffix(".part")
    download(url, temporary)
    digest = checksum(temporary)
    if digest != wanted:
        os.replace(temporary, cache / f"{name}.invalid-{digest[:12]}")
        raise ValueError(f"ZIP checksum mismatch: {name}; got {digest}; expected {wanted}")
    os.replace(temporary, cached)
    return cached, digest

def archives(args):
    start, end = month_range(args.month)
    if args.month == "2025-11" or args.daily:
        periods = [str(d) for d in days_between(max(start, args.listing), end)]
    else:
        periods = [args.month]
    for period in periods:
        try:
            raw = raw_archive(args.symbol, period, args.cache, args.raw_root)
        except urllib.error.HTTPError as error:
            if len(period) == 7 and error.code in (403, 404) and month_range(period)[0] <= args.listing <= end:
                for day in days_between(max(start, args.listing), end):
                    yield str(day), raw_archive(args.symbol, str(day), args.cache, args.raw_root)
                continue
            raise
        yield period, raw

def batches(path, period, block_size):
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected a single CSV in {path.name}")
        with archive.open(members[0]) as member:
            header = not member.readline(1024).split(b",")[0].isdigit()
        start_day = date.fromisoformat(period) if len(period) == 10 else month_range(period)[0]
        end_day = start_day if len(period) == 10 else month_range(period)[1]
        lower = (start_day - EPOCH).days * DAY_MS
        upper = ((end_day - EPOCH).days+1) * DAY_MS - 1
        with archive.open(members[0]) as member:
            batches = acsv.open_csv(member, read_options=acsv.ReadOptions(
                column_names=list(TRADE_TYPES), block_size=block_size, skip_rows=int(header), use_threads=False),
                convert_options=acsv.ConvertOptions(column_types=TRADE_TYPES))
            for batch in batches:
                ts = batch.column("transact_time").to_numpy()
                assert int(ts.max()) <= SEAL
                if ts.min() < lower or ts.max() > upper:
                    raise ValueError(f"Timestamp outside {period}: {ts.min()}..{ts.max()}")
                yield batch

class ArchiveSequenceError(ValueError):
    """The exchange archive violates timestamp or aggregate-ID ordering."""


class MissingTickDays(ValueError):
    def __init__(self, days):
        self.days = days
        super().__init__("Missing tick days: " + ", ".join(str(day) for day in days))

def input_batches(args, archive_log):
    def stream(period, path, digest):
        archive_log.append({"name": path.name, "sha256": digest, "bytes": path.stat().st_size})
        yield from batches(path, period, args.block_mib << 20)

    for period, (path, digest) in archives(args):
        if len(period) != 7 or not args.repair_day:
            for batch in stream(period, path, digest):
                yield path, batch
            continue
        first, last = month_range(period)
        if any(day < max(first,args.listing) or day > last for day in args.repair_day):
            raise ValueError(f"Repair date outside {period}")
        pending = iter(sorted(set(args.repair_day)))
        next_day = next(pending, None)
        def repaired(day):
            new_path, new_digest = raw_archive(args.symbol, str(day), args.cache, args.raw_root)
            for batch in stream(str(day),new_path,new_digest):
                yield new_path, batch
        for batch in stream(period, path, digest):
            ts = batch.column("transact_time").to_numpy()
            starts = boundaries(ts//DAY_MS)
            for lo,hi in zip(starts,np.r_[starts[1:],len(ts)]):
                observed = day_for(ts[lo])
                while next_day is not None and next_day < observed:
                    yield from repaired(next_day)
                    next_day = next(pending,None)
                if next_day == observed:
                    raise ValueError(f"Daily repair would duplicate existing monthly ticks for {observed}")
                yield path,batch.slice(int(lo),int(hi-lo))
        while next_day is not None:
            yield from repaired(next_day)
            next_day = next(pending,None)

def hist_update(counter, values):
    codes = np.floor(np.log2(values) * BINS_PER_DOUBLING).astype(np.int32)
    amin = int(codes.min())
    counts = np.bincount(codes - amin)
    for index in np.flatnonzero(counts):
        counter[int(index)+amin] += int(counts[index])

def quantile_bin(hist, q, *, upper=False):
    rank = max(1, math.ceil(sum(hist.values()) * q))
    cumulative = 0
    for code, count in sorted(hist.items()):
        cumulative += count
        if cumulative >= rank:
            return 2 ** ((code + (1.0 if upper else 0.5)) / BINS_PER_DOUBLING)
    raise ValueError("A rolling histogram is empty")

class Thresholds:
    def __init__(self, path, listing, *, symbol=None, month=None):
        self.listing = listing
        self.days = {}
        self.first = None
        self.trade = Counter()
        self.second = Counter()
        if path:
            files = sorted(path.glob("*.json"))
            if month is not None:
                start, end = month_range(month)
                first_input = max(listing, max(listing,start)-timedelta(days=30))
                # The build also verifies that pass 1 covered each output date. Thresholds still use only prior days.
                wanted = {f"{symbol}_{str(d)[:7]}.json" for d in days_between(first_input,end)}
                files = [file for file in files if file.name in wanted]
            for file in files:
                payload = json.loads(file.read_text(encoding="utf-8"))
                for day, sketch in payload["days"].items():
                    key = date.fromisoformat(day)
                    if month is not None and not first_input <= key <= end:
                        continue
                    normalized = {kind: Counter({int(k): v for k, v in sketch[kind].items()})
                                  for kind in ("trade", "second")}
                    if key in self.days and self.days[key] != normalized:
                        raise ValueError(f"Conflicting sketches: {day}")
                    self.days[key] = normalized

    def apply(self, day):
        if day < self.listing + timedelta(days=30):
            return math.nan, math.nan, math.nan
        first = day - timedelta(days=30)
        previous = day - timedelta(days=1)
        if self.first is not None and first == self.first + timedelta(days=1):
            self.trade.subtract(self.days[self.first]["trade"])
            self.second.subtract(self.days[self.first]["second"])
            lookback = [previous]
        else:
            self.trade.clear()
            self.second.clear()
            lookback = days_between(first, previous)
        for needed in lookback:
            if needed not in self.days:
                raise ValueError(f"Missing prior-day sketch {needed} for {day}")
            self.trade.update(self.days[needed]["trade"])
            self.second.update(self.days[needed]["second"])
        self.trade = +self.trade
        self.second = +self.second
        self.first = first
        active_median = quantile_bin(self.second, 0.5)
        active = sum(self.second.values())
        total = 30 * 86_400
        zeros = total-active
        clock_median = 0. if zeros >= total // 2 else quantile_bin(self.second, (total//2-zeros)/active)
        return quantile_bin(self.trade, 0.99, upper=True), 10 * active_median, 10 * clock_median

def boundaries(keys):
    return np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]

def flatten(parts):
    if len(parts) == 1:
        return parts[0]
    return {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}

def collapse(rows, width):
    keys = rows["open_time"] // (1000*width)
    starts = boundaries(keys)
    ends = np.r_[starts[1:]-1, len(keys)-1]
    result = {"open_time": keys[starts] * (1000*width), "open": rows["open"][starts],
              "low": np.minimum.reduceat(rows["low"], starts), "close": rows["close"][ends]}
    for field in MAX_FIELDS:
        result[field] = np.maximum.reduceat(rows[field], starts)
    for field in SUM_FIELDS:
        result[field] = np.add.reduceat(rows[field], starts)
    return result, starts

def agg_chunk(chunk, threshold):
    ts, price, qty, count, buy = chunk
    start = boundaries(ts//1000)
    end = np.r_[start[1:]-1, len(ts)-1]
    large = qty > threshold
    return {"open_time": ts[start]//1000 * 1000, "open": price[start],
            "high": np.maximum.reduceat(price, start), "low": np.minimum.reduceat(price, start),
            "close": price[end], "max_trade_qty": np.maximum.reduceat(qty, start),
            "volume": np.add.reduceat(qty, start), "quote_volume": np.add.reduceat(price*qty, start),
            "taker_buy_volume": np.add.reduceat(np.where(buy, qty, 0), start),
            "trade_count": np.add.reduceat(count, start), "agg_trade_count": end-start+1,
            "large_print_count": np.add.reduceat(large, start),
            "large_print_volume": np.add.reduceat(np.where(large, qty, 0), start)}

class Outputs:
    def __init__(self, args):
        self.args = args
        self.writers = {}
        self.paths = {}
        self.rows = Counter()
        self.previous_close = None
        self.previous_ts = None

    def add(self, seconds, thresholds):
        threshold, burst, clock_burst = thresholds
        previous = np.r_[np.nan if self.previous_close is None else self.previous_close, seconds["close"][:-1]]
        body = np.abs(seconds["close"] / seconds["open"] - 1) * 1e4
        gap_move = np.abs(seconds["close"] / previous - 1) * 1e4
        previous_ts = np.r_[seconds["open_time"][0] if self.previous_ts is None else self.previous_ts,
                            seconds["open_time"][:-1]]
        gap_move[seconds["open_time"] - previous_ts != 1000] = np.nan
        self.previous_close = seconds["close"][-1]
        self.previous_ts = seconds["open_time"][-1]
        for width in KINDS:
            if width == 1 and self.args.no_1s:
                continue
            rows, starts = (seconds.copy(), None) if width == 1 else collapse(seconds, width)
            rows["close_time"] = rows["open_time"] + width*1000 - 1
            assert rows["close_time"].max() <= SEAL
            rows["vwap"] = rows["quote_volume"] / rows["volume"]
            rows["taker_sell_volume"] = rows["volume"] - rows["taker_buy_volume"]
            rows["cvd_window"] = rows["taker_buy_volume"] - rows["taker_sell_volume"]
            rows["warmup"] = np.full(len(rows["volume"]), math.isnan(threshold))
            rows["large_print_qty_threshold"] = np.full(len(rows["volume"]), threshold)
            if width == 60:
                rows["large_print_volume_share"] = rows["large_print_volume"] / rows["volume"]
                rows["burst_seconds"] = np.add.reduceat(seconds["volume"] > burst, starts)
                rows["largest_1s_move_bp"] = np.maximum.reduceat(body, starts)
                rows["largest_1s_close_to_close_bp"] = np.fmax.reduceat(gap_move, starts)
                rows["burst_seconds_clock_median"] = np.add.reduceat(seconds["volume"] > clock_burst, starts)
                rows["burst_volume_threshold"] = np.full(len(rows["volume"]), burst)
            threshold_fields = ["large_print_count", "large_print_volume", "large_print_qty_threshold"]
            if width == 60:
                threshold_fields += ["large_print_volume_share", "burst_seconds",
                                     "burst_seconds_clock_median", "burst_volume_threshold"]
            for field in threshold_fields:
                rows[field] = pa.array(rows[field], mask=rows["warmup"])
            table = pa.table(rows)
            key = "flow1m" if width == 60 else f"{width}s"
            if key not in self.writers:
                stub = f"{self.args.symbol}_{self.args.month}"
                file = self.args.output / (f"{stub}.parquet" if width == 60 else f"{stub}_{key}.parquet")
                self.paths[key] = file
                self.writers[key] = pq.ParquetWriter(file, table.schema, compression="zstd",
                    use_dictionary=["warmup"], write_statistics=True)
            self.writers[key].write_table(table)
            self.rows[key] += len(table)

    def close(self):
        for writer in self.writers.values():
            writer.close()

def engine(args):
    start = time.monotonic()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    thresholds = Thresholds(args.sketches, args.listing, symbol=args.symbol, month=args.month)
    pass1 = args.phase == "sketch"
    if not pass1 and args.sketches is None:
        raise ValueError("Pass 2 needs pass-1 sketches")
    histograms, archives_used, stats = {}, [], {}
    outputs = Outputs(args)
    day_parts = []
    day_hist = Counter()
    day_raw_unit_sum = 0
    day_ticks = 0
    day = None
    last_ts = last_id = None
    first_ts = None
    gaps = []
    current_threshold = (math.nan, math.nan, math.nan)

    def finish_day():
        if not day_parts:
            return
        seconds, _ = collapse(flatten(day_parts), 1)
        raw_total = day_raw_unit_sum / SCALE
        bar_total = math.fsum(seconds["volume"])
        if not math.isclose(raw_total, bar_total, rel_tol=1e-14, abs_tol=0.5/SCALE):
            raise ValueError(f"Tick quantity conservation failed on {day}: {raw_total} vs {bar_total}")
        bar_units = quantity_units(seconds["volume"])
        if bar_units != day_raw_unit_sum:
            raise ValueError(f"Exact tick quantity mismatch on {day}: {bar_units} vs {day_raw_unit_sum}")
        key = str(day)
        stats[key] = {"tick_rows": day_ticks, "seconds_rows": len(seconds["volume"]),
                      "raw_quantity_units": day_raw_unit_sum, "seconds_quantity_units": bar_units, "seconds_quantity": bar_total}
        if pass1:
            second_hist = Counter()
            hist_update(second_hist, seconds["volume"])
            histograms[key] = {"trade": dict(day_hist), "second": dict(second_hist)}
        else:
            outputs.add(seconds, current_threshold)
        day_parts.clear()
        day_hist.clear()
        print(f"{args.phase} {args.symbol} {day}: {day_ticks} ticks, {len(seconds['volume'])} seconds", flush=True)

    try:
        for path, batch in input_batches(args, archives_used):
            ts = batch.column("transact_time").to_numpy()
            aid = batch.column("agg_trade_id").to_numpy()
            if first_ts is None:
                first_ts = int(ts[0])
            if (last_ts is not None and ts[0] < last_ts) or np.any(ts[1:] < ts[:-1]):
                raise ArchiveSequenceError(f"Timestamp reversal in {path.name} near {int(ts[0])}")
            if (last_id is not None and aid[0] <= last_id) or np.any(aid[1:] <= aid[:-1]):
                raise ArchiveSequenceError(f"Repeated or reversed aggregate IDs in {path.name} near {int(aid[0])}")
            if last_ts is not None and ts[0]-last_ts > 60_000:
                gaps.append([last_ts, int(ts[0])])
            for i in np.flatnonzero(np.diff(ts) > 60_000):
                gaps.append([int(ts[i]), int(ts[i+1])])
            last_ts, last_id = int(ts[-1]), int(aid[-1])
            price = batch.column("price").to_numpy()
            qty_arrow = batch.column("quantity")
            qty = pc.cast(qty_arrow, pa.float64()).to_numpy()
            count = batch.column("last_trade_id").to_numpy() - batch.column("first_trade_id").to_numpy() + 1
            buy = ~batch.column("is_buyer_maker").to_numpy(zero_copy_only=False)
            if np.any(~np.isfinite(price) | ~np.isfinite(qty) | (price <= 0) | (qty <= 0) | (count <= 0)):
                raise ValueError(f"Malformed values in {path.name}")
            starts = boundaries(ts//DAY_MS)
            for low, high in zip(starts, np.r_[starts[1:], len(ts)]):
                this_day = day_for(ts[low])
                if this_day != day:
                    finish_day()
                    day, day_ticks, day_raw_unit_sum = this_day, 0, 0
                    if not pass1:
                        if day not in thresholds.days:
                            raise ValueError(f"Missing same-day pass-1 receipt for {day}")
                        current_threshold = thresholds.apply(day)
                day_ticks += int(high-low)
                day_raw_unit_sum += int(pc.sum(qty_arrow.slice(int(low), int(high-low))).as_py()*SCALE)
                if pass1:
                    hist_update(day_hist, qty[low:high])
                day_parts.append(agg_chunk(tuple(a[low:high] for a in (ts, price, qty, count, buy)),
                                           current_threshold[0]))
        finish_day()
    finally:
        outputs.close()
    if first_ts is None:
        raise ValueError("No tick observations")
    required_start, required_end = month_range(args.month)
    required_start = max(args.listing, required_start)
    missing=[day for day in days_between(required_start,required_end) if str(day) not in stats]
    if missing:
        raise MissingTickDays(missing)
    for day_name in stats:
        if date.fromisoformat(day_name) < required_start:
            raise ValueError(f"Trades precede declared listing day: {day_name}")
    receipt = {"symbol": args.symbol, "month": args.month, "phase": args.phase, "listing": str(args.listing),
               "archives": archives_used, "stats": stats, "first_ts": first_ts, "last_ts": last_ts,
               "gaps": gaps, "tick_rows": sum(row["tick_rows"] for row in stats.values()),
               "seconds_rows": sum(row["seconds_rows"] for row in stats.values()),
               "zip_bytes": sum(a["bytes"] for a in archives_used)}
    if pass1:
        output = args.output / f"{args.symbol}_{args.month}.json"
        data = {"days": histograms, "receipt": receipt, "source": BASE, "bins_per_doubling": BINS_PER_DOUBLING}
        output.write_text(json.dumps(data, separators=(",", ":"))+"\n", encoding="utf-8")
    receipt["files"] = {key: {"file": file.name, "rows": outputs.rows[key],
        "bytes": file.stat().st_size, "sha256": checksum(file)} for key, file in outputs.paths.items()}
    receipt["output_bytes"] = sum(f["bytes"] for f in receipt["files"].values())
    receipt["runtime_s"] = round(time.monotonic()-start, 3)
    (args.output/"receipt.json").write_text(json.dumps(receipt, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"{args.symbol} {args.month}: {receipt['tick_rows']} ticks, {receipt['seconds_rows']} 1s rows, "
          f"{receipt['zip_bytes']} ZIP bytes, {receipt['output_bytes']} Parquet bytes, {receipt['runtime_s']} s", flush=True)

def run_with_repairs(args):
    args.repair_day = []
    try:
        try:
            engine(args)
        except MissingTickDays as error:
            if args.daily or args.month == "2025-11":
                raise
            args.repair_day = error.days
            print(f"Monthly archive left empty dates. Trying checksummed daily repairs for "
                  f"{args.symbol} {args.month}: {', '.join(map(str,error.days))}", flush=True)
            engine(args)
    except ArchiveSequenceError as error:
        if args.daily or args.month == "2025-11":
            raise
        print(f"Monthly archive order failed. Rebuilding the full month from checksummed daily archives: "
              f"{args.symbol} {args.month}. {error}", flush=True)
        args.daily = True
        args.repair_day = []
        engine(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("sketch", "build"))
    parser.add_argument("symbol")
    parser.add_argument("month")
    parser.add_argument("--listing", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sketches", type=Path)
    parser.add_argument("--no-1s", action="store_true")
    parser.add_argument("--daily", action="store_true")
    parser.add_argument("--block-mib", type=int, default=32)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Z0-9]+", args.symbol) or not re.fullmatch(r"\d{4}-\d{2}", args.month) or args.month > "2025-11":
        parser.error("Invalid symbol or month outside the seal")
    run_with_repairs(args)
