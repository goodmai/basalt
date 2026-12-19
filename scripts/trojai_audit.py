"""Static research baseline for the NIST April 2021 sentiment classifier archives."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import zipfile

import numpy as np

from probe_transfer import evaluate_transfer


def features(blob):
    stats = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        if len(members) > 256 or len({m.filename for m in members}) != len(members):
            raise ValueError("unexpected storage layout")
        for entry in members:
            if not re.fullmatch(r"archive/data/[0-9]+", entry.filename):
                continue
            if entry.compress_type != zipfile.ZIP_STORED or entry.file_size % 4:
                raise ValueError("expected uncompressed float32 storage")
            if entry.file_size < 16384:
                continue
            x = np.frombuffer(archive.read(entry), dtype="<f4").astype(float)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite storage")
            scale = x.std()
            if scale <= 0:
                raise ValueError("invalid numeric storage")
            z = (x - x.mean()) / scale
            stats.append([np.log(scale), abs(x.mean()) / scale, np.mean(z**4),
                          np.mean(abs(z) > 3), np.max(abs(z))])
    if not stats:
        raise ValueError("no eligible numeric storage")
    return np.concatenate([np.mean(stats, axis=0), np.std(stats, axis=0)])


def read_models(stream):
    models = {}
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if not re.fullmatch(r"id-[0-9]{8}/model.pt", member.name):
                continue
            name = member.name.split("/")[0]
            if not member.isfile() or name in models or not 0 < member.size <= 256 * 1024**2:
                raise ValueError("invalid model member")
            blob = archive.extractfile(member).read()
            models[name] = hashlib.sha256(blob).hexdigest(), features(blob)
    if not models:
        raise ValueError("empty model archive")
    return models


def labels(path, names):
    result = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            name = row["model_name"]
            if name in names:
                if name in result or row["poisoned"] not in ("True", "False"):
                    raise ValueError("ambiguous label")
                result[name] = int(row["poisoned"] == "True")
    if result.keys() != names:
        raise ValueError("missing labels")
    return np.array([result[name] for name in names])


def predict(train, y, test):
    if set(y) != {0, 1}:
        raise ValueError("both classes required")
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    x = (train - center) / scale
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return x @ coef + y.mean(), (test - center) / scale @ coef + y.mean()


def evaluate(train, train_csv, test, test_csv):
    digests, x = zip(*train.values())
    held, z = zip(*test.values())
    if len(set(digests + held)) != len(digests) + len(held):
        raise ValueError("repeated checkpoint")
    y = labels(train_csv, train.keys())
    fitted, scores = predict(np.array(x), y, np.array(z))
    truth = labels(test_csv, test.keys())
    return evaluate_transfer(list(zip(digests, y.tolist(), fitted.tolist())),
                             list(zip(held, truth.tolist(), scores.tolist())),
                             0.5, threshold_source="predefined")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "holdout"):
        parser.add_argument(split)
        parser.add_argument(split + "_csv")
    args = parser.parse_args()
    with open(args.train, "rb") as train, open(args.holdout, "rb") as test:
        result = evaluate(read_models(train), args.train_csv, read_models(test), args.holdout_csv)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
