import json
import os
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

from engine import checksum, download
from verify import verify

def run():
    env = os.environ
    phase, symbol, month, listing = (env[v] for v in ("PHASE", "SYMBOL", "MONTH", "LISTING"))
    out, cache, sketches = Path("out"), Path("cache"), Path("sketches")
    sketches.mkdir(exist_ok=True)
    no_1s = env.get("NO_1S") == "true"
    daily = env.get("DAILY") == "true"

    def engine(which, which_month, folder, extra=()):
        cmd = [sys.executable, "-u", "engine.py", which, symbol, which_month, "--listing", listing,
               "--cache", str(cache), "--output", str(folder), *extra]
        folder.mkdir(parents=True,exist_ok=True)
        from collections import deque
        last_lines=deque(maxlen=6)
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                              errors="replace") as work:
            for line in work.stdout:
                print(line,end="",flush=True)
                last_lines.append(line)
            status=work.wait()
        if status:
            raise RuntimeError(f"Engine exit {status} in {which} {symbol} {which_month}:\n"+"".join(last_lines))

    if phase == "pilot":
        engine("sketch", "2021-04", sketches)
        (sketches/"receipt.json").rename(out/"pilot-April-receipt.json")
        for raw in cache.glob(f"{symbol}-aggTrades-2021-04.zip"):
            raw.unlink()
        engine("sketch", month, sketches)
        (sketches/"receipt.json").rename(out/"pilot-May-sketch-receipt.json")
        engine("build", month, out, ["--sketches", str(sketches)])
        for sketch in sketches.glob("*.json"):
            sketch.rename(out/sketch.name)
        return
    if phase == "build":
        for i, item in enumerate(json.loads(env.get("SKETCH_INPUTS") or "null") or []):
            temp = sketches / f"bundle-{i}.zip"
            download(item["url"], temp)
            if checksum(temp) != item["sha256"]:
                raise ValueError(f"Bad release bundle checksum: {item['url']}")
            with zipfile.ZipFile(temp) as archive:
                for name in archive.namelist():
                    if name != Path(name).name or not name.startswith(symbol + "_") or not name.endswith(".json"):
                        continue
                    target = sketches / name
                    data = archive.read(name)
                    if target.is_file() and target.read_bytes() != data:
                        raise ValueError(f"Conflicting release sketch: {name}")
                    target.write_bytes(data)
        engine(phase, month, out, ["--sketches", str(sketches)]
               + (["--no-1s"] if no_1s else []) + (["--daily"] if daily else []))
        if env.get("FULL_ARTIFACT") == "true":
            try:
                subprocess.run([sys.executable, "-u", "minute_parity_repair.py", str(out), listing,
                                str(sketches)], check=True, timeout=3600)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print(f"Runner repair overlay unavailable; sending full original artifact: {exc}", flush=True)
        else:
            try:
                parity = verify(out, cache/"official", out/"runner-check")
            except Exception as exc:
                print(f"Runner reference check unavailable, transferring full artifact: {exc}", flush=True)
            else:
                if parity["status"] == "FAIL":
                    receipt = json.loads((out/"receipt.json").read_text(encoding="utf-8"))
                    (out/"runner-parity-fail.json").write_text(json.dumps(parity)+"\n", encoding="utf-8")
                    for kind, row in receipt["files"].items():
                        path = out/row["file"]
                        if kind != "flow1m" and path.resolve().is_relative_to(out.resolve()):
                            path.unlink()
    else:
        engine(phase, month, out, ["--daily"] if daily else [])

if __name__ == "__main__":
    Path("out").mkdir(exist_ok=True)
    try:
        run()
    except Exception:
        Path("out/error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise

