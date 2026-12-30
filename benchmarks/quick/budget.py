"""Short-budget sensitivity for the two MorphTree versions. Requires run.py results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as bench

SECONDS = 1
TOLERANCE = 0.05


def worker(args):
    import numpy as np
    from threadpoolctl import threadpool_limits

    case, name = args.worker
    task = bench.TASKS[case]
    regression = task == "regression"
    (x, y, test, truth), split = bench.dataset(case, args.data)
    model, version, library = bench.create(name, regression, args)
    model.set_params(time_budget=SECONDS)
    if model.get_params()["time_budget"] != SECONDS:
        raise ValueError("Unexpected time budget")
    row = dict(dataset=case, task=task, model=name, version=version, native_sha256=library,
               split_sha256=split, status="error")
    with threadpool_limits(limits=1):
        try:
            t, c = time.perf_counter(), time.process_time()
            try:
                model.fit(x, y)
            finally:
                row.update(fit_s=time.perf_counter()-t, fit_cpu_s=time.process_time()-c)
            report = model.report_
            row.update(training_status=report["status"], family=model.model_.family,
                       rounds=model.model_.params.n_estimators,
                       trials=sum(e["event"] == "OPTUNA_COMPLETE" for e in report["events"]))
            if not regression and not np.array_equal(model.classes_, np.unique(y)):
                raise ValueError("Unexpected class order")
            output = np.asarray(model.predict(test) if regression else model.predict_proba(test),
                                dtype=np.float64)
            labels = None if regression else np.asarray(model.predict(test)).reshape(-1)
            bench.metrics(row, truth, labels, output)
            row.update(prediction_sha256=bench.array_hash(output),
                       status="ok" if report["status"] == "COMPLETED" else "partial")
        except Exception as exc:
            row["error"] = type(exc).__name__
    print(json.dumps(row, allow_nan=False, sort_keys=True), flush=True)


def schedule(args):
    primary = json.loads((args.out / "results.json").read_bytes())
    original = primary["environment"]
    if original["script_sha256"] != bench.digest(Path(bench.__file__).read_bytes()):
        raise ValueError("Use the same comparison script for both runs")
    by_key = {(r["dataset"], r["model"]): r for r in primary["rows"]}
    report = dict(seconds=SECONDS, relative_cpu_tolerance=TOLERANCE,
                  script_sha256=bench.digest(Path(__file__).read_bytes()),
                  environment=original, paired=[], rows=[])
    for i, case in enumerate(bench.TASKS):
        # Reverse the relative order of the two releases from the main run.
        names = bench.MODELS[:2]
        pair = []
        for name in (names if i % 2 else names[::-1]):
            base = by_key[case, name]
            command = [sys.executable, "-BsP", str(Path(__file__).resolve()),
                       "--worker", case, name, "--data", str(args.data),
                       "--mt220-root", str(args.mt220_root), "--mt230-root", str(args.mt230_root)]
            try:
                raw = subprocess.run(command, capture_output=True, text=True, timeout=40, check=True)
                row = json.loads(raw.stdout.splitlines()[-1])
                for field in ("dataset", "model", "split_sha256", "version", "native_sha256"):
                    if row[field] != base[field]:
                        raise ValueError(f"Different {field} in short-budget run")
            except (subprocess.SubprocessError, IndexError, KeyError, ValueError) as exc:
                row = dict(dataset=case, model=name, status="error", error=type(exc).__name__)
            print(case, name, row["status"], row.get("fit_cpu_s"), row.get("error", ""), flush=True)
            pair.append(row)
        report["rows"].extend(pair)
        if all(r["status"] in ("ok", "partial") for r in pair):
            low, high = sorted(r["fit_cpu_s"] for r in pair)
            if 0 < low and high <= low * (1 + TOLERANCE):
                report["paired"].append(case)
    with (args.out / "budget.json").open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    os.environ.update(dict.fromkeys(bench.THREADS, "1"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mt220-root", type=Path, required=True)
    parser.add_argument("--mt230-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker:
        worker(options)
    elif (options.out / "budget.json").exists():
        parser.error("Choose a fresh output directory with its own results.json")
    else:
        schedule(options)
