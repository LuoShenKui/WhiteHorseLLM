#!/usr/bin/env python3
"""One local run of the White Horse continual-learning experiment."""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import mlx.core as mx
from whr.engine import BASE, LAYERS, LORA, BATCH, log, write_json
from whr.experiment import STEPS, baseline, isolate, merge, new_skill, sequential, stage
from whr.tasks import OLD, SIZES, create_dataset


def main():
    parser = argparse.ArgumentParser(description="白马模型 WHR-01 本机训练、合并与盲测")
    parser.add_argument("--resume", type=Path, help="恢复指定运行目录中已完成的阶段")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    mx.set_cache_limit(512 * 1024**2)
    run = args.resume or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.resume:
        metadata = json.loads((run / "run.json").read_text())
    else:
        run.mkdir(parents=True, exist_ok=False)
        metadata = dict(start=time.time(), seed=args.seed, model=str(BASE), device=mx.device_info(),
                        steps=STEPS, layers=LAYERS, lora=LORA, batch=BATCH, sizes=SIZES)
        write_json(run / "run.json", metadata)
        create_dataset(run / "data", args.seed)
    seed = metadata["seed"]
    log("白马模型 WHR-01", folder=str(run), seed=seed)
    base = stage(run, "base", baseline)
    stage(run, "seq", sequential, seed, False)
    iso = {t: stage(run, f"iso_{t}", isolate, seed+i, t, base) for i, t in enumerate(OLD)}
    write_json(run / "routes.json", {t: row["route"] for t, row in iso.items()})
    stage(run, "full", sequential, seed, True)
    v1 = run / "TIES-v1"
    v2 = run / "白马模型"
    ties = stage(run, "ties", merge, 0.5, 1.0, "ties", v1)
    stage(run, "t6", new_skill, seed+5, v1, v2, "t6", ties)
    if not (run / "primary_time.json").exists():
        write_json(run / "primary_time.json", {"seconds": time.time() - metadata["start"]})
    stage(run, "mean", merge, None, 1.0, "mean")
    from whr.replay import supplements
    from whr.report import report
    supplements(run, seed, v1)
    report(run)


if __name__ == "__main__":
    main()
