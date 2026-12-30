"""Reproduce the six-dataset CPU comparison. See README.md for data and dependencies."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

SEED = 23017
TASKS = {"Breast Cancer": "binary", "Banknote": "binary", "Iris": "multiclass",
         "Wine": "multiclass", "Diabetes": "regression", "Airfoil": "regression"}
MODELS = ("MorphTree 2.3.0", "MorphTree 2.2.0", "XGBoost", "LightGBM",
          "CatBoost", "Random Forest", "HistGradientBoosting", "Linear")
ARCHIVES = {
    "Banknote": ("banknote+authentication.zip", "data_banknote_authentication.txt",
                 "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227"),
    "Airfoil": ("airfoil_self_noise.zip", "airfoil_self_noise.dat",
                "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c"),
}
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
FIELDS = ("dataset task model version status accuracy balanced_accuracy roc_auc log_loss "
          "rmse mae r2 fit_s fit_cpu_s predict_ms predict_us_row peak_mib before_mib "
          "size_bytes format train_rows test_rows features split_sha256 family rounds "
          "trials mutations training_status reload_match error").split()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def array_hash(values):
    import numpy as np
    a = np.ascontiguousarray(values)
    return digest(f"{a.shape}/{a.dtype.str}/".encode() + a.tobytes())


def dataset(name, folder):
    import numpy as np
    from sklearn import datasets
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    if name in ARCHIVES:
        file, member, expected = ARCHIVES[name]
        path = folder / file
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected content in {file}")
        with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
            table = np.loadtxt(stream, delimiter="," if name == "Banknote" else None)
        x, y = table[:, :-1], table[:, -1]
    elif name == "Diabetes":
        x, y = datasets.load_diabetes(return_X_y=True, scaled=False)
    else:
        loaders = {"Breast Cancer": datasets.load_breast_cancer, "Iris": datasets.load_iris,
                   "Wine": datasets.load_wine}
        x, y = loaders[name](return_X_y=True)
    regression = TASKS[name] == "regression"
    x = np.ascontiguousarray(x, dtype="<f8")
    y = np.asarray(y, dtype="<f8" if regression else "<i8")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("This panel requires finite observations")
    if name == "Airfoil":
        groups = np.unique(x[:, 1:4], axis=0, return_inverse=True)[1].reshape(-1)
        plan = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED)
        train, test = next(plan.split(x, groups=groups))
        if set(groups[train]).intersection(groups[test]):
            raise ValueError("Shared operating condition")
    else:
        _, unique = np.unique(x, axis=0, return_index=True)
        unique.sort()
        train, test = train_test_split(unique, test_size=.25, random_state=SEED,
                                      stratify=None if regression else y[unique])
    if set(map(tuple, x[train])).intersection(map(tuple, x[test])):
        raise ValueError("Duplicate feature rows across the split")
    if not regression and not set(y[train]) == set(y[test]) == set(range(len(set(y)))):
        raise ValueError("Missing or noncanonical class")
    hashes = [array_hash(z) for z in (x, y, train.astype("<i8"), test.astype("<i8"))]
    return (x[train], y[train], x[test], y[test]), digest("".join(hashes).encode())


def create(name, regression, args):
    import sklearn
    if name.startswith("MorphTree"):
        location = args.mt230_root if name == MODELS[0] else args.mt220_root
        sys.path.insert(0, str(location.resolve()))
        import morphtree as mt
        from morphtree._native.loader import runtime_info
        if not Path(mt.__file__).resolve().is_relative_to(location.resolve()):
            raise ImportError("Unexpected MorphTree directory")
        if name != "MorphTree " + mt.__version__:
            raise ValueError("Unexpected MorphTree release")
        cls = mt.MorphTreeRegressor if regression else mt.MorphTreeClassifier
        return cls(random_state=SEED, n_jobs=1, time_budget=30, memory_budget=1024**3,
                   checkpoint_dir=None), mt.__version__, runtime_info()["binary_sha256"]
    if name == "XGBoost":
        import xgboost as xgb
        cls = xgb.XGBRegressor if regression else xgb.XGBClassifier
        return cls(n_estimators=100, n_jobs=1, random_state=SEED, tree_method="hist",
                   device="cpu"), xgb.__version__, ""
    if name == "LightGBM":
        import lightgbm as lgb
        cls = lgb.LGBMRegressor if regression else lgb.LGBMClassifier
        return cls(n_estimators=100, n_jobs=1, random_state=SEED, verbosity=-1,
                   deterministic=True, force_col_wise=True), lgb.__version__, ""
    if name == "CatBoost":
        import catboost as cb
        cls = cb.CatBoostRegressor if regression else cb.CatBoostClassifier
        return cls(iterations=100, thread_count=1, random_seed=SEED, task_type="CPU",
                   verbose=False, allow_writing_files=False), cb.__version__, ""
    if name == "Linear":
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        linear = Ridge(alpha=1.) if regression else LogisticRegression(max_iter=2000, random_state=SEED)
        return make_pipeline(StandardScaler(), linear), sklearn.__version__, ""
    from sklearn import ensemble
    if name == "Random Forest":
        cls = ensemble.RandomForestRegressor if regression else ensemble.RandomForestClassifier
        return cls(n_estimators=100, n_jobs=1, random_state=SEED), sklearn.__version__, ""
    if name != "HistGradientBoosting":
        raise ValueError(name)
    cls = ensemble.HistGradientBoostingRegressor if regression else ensemble.HistGradientBoostingClassifier
    return cls(max_iter=100, early_stopping=False, random_state=SEED), sklearn.__version__, ""


def memory():
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)


def metrics(row, y, labels, output):
    import numpy as np
    from sklearn import metrics as sk
    if not np.isfinite(output).all():
        raise ValueError("Invalid prediction")
    if row["task"] == "regression":
        row.update(rmse=float(np.sqrt(sk.mean_squared_error(y, output))),
                   mae=float(sk.mean_absolute_error(y, output)), r2=float(sk.r2_score(y, output)))
    else:
        if np.any(output < 0) or not np.allclose(output.sum(axis=1), 1, atol=1e-6):
            raise ValueError("Invalid class probabilities")
        auc = (sk.roc_auc_score(y, output[:, 1]) if row["task"] == "binary"
               else sk.roc_auc_score(y, output, multi_class="ovr", average="macro"))
        row.update(accuracy=float(sk.accuracy_score(y, labels)),
                   balanced_accuracy=float(sk.balanced_accuracy_score(y, labels)),
                   roc_auc=float(auc), log_loss=float(sk.log_loss(y, output)))


def roundtrip(name, model, directory):
    if name.startswith("MorphTree"):
        path = directory / "selected.json"
        pin = model.save(path, variant="selected")
        return type(model).load(path, sha256=pin), path.stat().st_size, "selected JSON"
    # Only deserialize the bytes emitted in this process.
    blob = pickle.dumps(model, protocol=5)
    return pickle.loads(blob), len(blob), "pickle 5"


def measure(row, args):
    import numpy as np
    from threadpoolctl import threadpool_limits
    case, name = row["dataset"], row["model"]
    regression = row["task"] == "regression"
    (x, y, test, truth), split = dataset(case, args.data)
    row.update(train_rows=len(y), test_rows=len(truth), features=x.shape[1], split_sha256=split)
    model, version, library = create(name, regression, args)
    row.update(version=version, native_sha256=library)
    with threadpool_limits(limits=1):
        row["before_mib"] = memory()
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            model.fit(x, y)
        finally:
            row.update(fit_s=time.perf_counter()-wall, fit_cpu_s=time.process_time()-cpu)
        status = "ok"
        if name.startswith("MorphTree"):
            report = model.report_
            row.update(training_status=report["status"], family=model.model_.family,
                       rounds=model.model_.params.n_estimators,
                       trials=sum(e["event"] == "OPTUNA_COMPLETE" for e in report["events"]),
                       mutations=sum(e["event"] == "MUTATION_AUDIT" for e in report["events"]))
            if report["status"] != "COMPLETED":
                status = "partial"
        if not regression and not np.array_equal(model.classes_, np.unique(y)):
            raise ValueError("Unexpected class order")

        options = {"thread_count": 1} if name == "CatBoost" else {}

        def infer(estimator):
            method = estimator.predict if regression else estimator.predict_proba
            return np.asarray(method(test, **options), dtype=np.float64)

        output = infer(model)
        labels = None if regression else np.asarray(model.predict(test, **options)).reshape(-1)
        timings = []
        for _ in range(7):
            start = time.perf_counter_ns()
            predicted = infer(model)
            timings.append((time.perf_counter_ns()-start)/1e6)
            if not np.array_equal(predicted, output):
                raise ValueError("Unstable prediction")
        ms = statistics.median(timings)
        row.update(predict_ms=ms, predict_us_row=ms*1000/len(truth), peak_mib=memory(),
                   predict_samples_ms=timings, prediction_sha256=array_hash(output))
        metrics(row, truth, labels, output)
        with tempfile.TemporaryDirectory() as tmp:
            restored, size, fmt = roundtrip(name, model, Path(tmp))
            match = np.array_equal(infer(restored), output)
            if not regression:
                match = match and np.array_equal(np.asarray(restored.predict(test, **options)).reshape(-1), labels)
            row.update(size_bytes=size, format=fmt, reload_match=match)
            if not match:
                raise ValueError("Predictions changed after reload")
        row["status"] = status


def worker(args):
    case, name = args.worker
    row = dict(dataset=case, task=TASKS[case], model=name, status="error")
    try:
        measure(row, args)
    except Exception as exc:
        row["error"] = type(exc).__name__
        row["peak_mib"] = memory()
        traceback.print_exc(file=sys.stderr)
    print(json.dumps(row, allow_nan=False, sort_keys=True), flush=True)


def schedule(args):
    import numpy
    import scipy
    import sklearn
    import optuna
    import threadpoolctl
    args.out.mkdir(exist_ok=True, parents=True)
    config = dict(seed=SEED, python=platform.python_version(), system=platform.system(),
                  arch=platform.machine(), sklearn=sklearn.__version__, numpy=numpy.__version__,
                  optuna=optuna.__version__, scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__,
                  script_sha256=digest(Path(__file__).read_bytes()))
    jobs = []
    for i, case in enumerate(TASKS):
        split = dataset(case, args.data)[1]
        for name in (MODELS if i%2 == 0 else MODELS[::-1]):
            jobs.append((case, name, split))
    rows = []
    for case, name, split in jobs:
        command = [sys.executable, "-BsP", str(Path(__file__).resolve()),
                   "--mt220-root", str(args.mt220_root), "--mt230-root", str(args.mt230_root),
                   "--data", str(args.data), "--worker", case, name]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=70)
            if proc.stderr:
                print(proc.stderr[-1200:], file=sys.stderr, flush=True)
            if proc.returncode:
                raise ChildProcessError(f"Worker return code {proc.returncode}")
            row = json.loads(proc.stdout.splitlines()[-1])
            if (row["dataset"], row["model"], row.get("split_sha256")) != (case, name, split):
                raise ValueError("Unexpected data split")
        except (subprocess.TimeoutExpired, ChildProcessError, ValueError, IndexError) as exc:
            row = dict(dataset=case, model=name, task=TASKS[case], status="error",
                       error=type(exc).__name__, split_sha256=split)
        rows.append(row)
        print(case, name, row["status"], round(row.get("fit_s", 0), 3),
              row.get("training_status", ""), flush=True)
        for suffix in ("json", "csv"):
            target = args.out / ("results." + suffix)
            tmp = target.with_suffix(".writing")
            with tmp.open("w", encoding="utf-8", newline="") as stream:
                if suffix == "json":
                    json.dump(dict(environment=config, rows=rows), stream,
                              allow_nan=False, indent=2, sort_keys=True)
                    stream.write("\n")
                else:
                    writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            tmp.replace(target)


if __name__ == "__main__":
    if not sys.platform.startswith("linux"):
        raise SystemExit("Use Linux for comparable peak RSS units.")
    os.environ.update(dict.fromkeys(THREADS, "1"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mt220-root", type=Path, required=True)
    parser.add_argument("--mt230-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        schedule(options)
