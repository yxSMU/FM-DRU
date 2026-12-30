"""Prepare the official splits or read an existing PCA-15 cache."""

import gzip
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BASE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"


def fetch(folder, name):
    file = folder / name
    if not file.exists():
        from tempfile import NamedTemporaryFile

        with (
            urlopen(BASE + name, timeout=90) as response,
            NamedTemporaryFile(dir=folder, delete=False) as tmp,
        ):
            tmp.write(response.read())
        Path(tmp.name).replace(file)
    return file


def raw(folder, dataset):
    if dataset == "mnist":
        with np.load(fetch(folder, "mnist.npz")) as z:
            return [z[k] for k in ("x_train", "y_train", "x_test", "y_test")]
    arrays = []
    for prefix, n in [("train", 60000), ("t10k", 10000)]:
        for suffix, header in [
            ("images-idx3-ubyte", (2051, n, 28, 28)),
            ("labels-idx1-ubyte", (2049, n)),
        ]:
            with gzip.open(fetch(folder, f"{prefix}-{suffix}.gz")) as stream:
                if (
                    struct.unpack(">" + "I" * len(header), stream.read(4 * len(header)))
                    != header
                ):
                    raise ValueError("Invalid Fashion-MNIST IDX header")
                arrays.append(
                    np.frombuffer(stream.read(), np.uint8).reshape(header[1:])
                )
    return arrays


def prepare(folder, dataset, pair=None):
    folder = Path(folder) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("pca15" + ("_" + "".join(map(str, pair)) if pair else "") + ".npz")
    if not path.exists():
        x, y, t, u = raw(folder, dataset)
        if pair:
            i, j = np.isin(y, pair), np.isin(u, pair)
            x, y, t, u = x[i], y[i], t[j], u[j]
        x = x.reshape(-1, 784).astype(np.float32) / 255
        t = t.reshape(-1, 784).astype(np.float32) / 255
        mean = x.mean(0)
        x -= mean
        cov = x.T @ x
        if pair:
            cov /= len(x) - 1
        _, v = np.linalg.eigh(cov)
        axes = v[:, -15:][:, ::-1]
        # Orient each eigenvector by its largest loading, matching the training caches.
        signs = {
            "mnist": [1, -1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, -1],
            "fashion": [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1, 1, -1],
        }
        pivot = np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(15)])
        orientation = signs[dataset]
        if pair:
            orientation = np.ones(15)
            if dataset == "fashion" and pair == [2, 4]:
                orientation = [-1, 1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1]
        axes *= pivot * np.asarray(orientation)
        x, t = x @ axes, (t - mean) @ axes
        scale = np.maximum(x.std(0), 1e-6)
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            np.savez_compressed(
                tmp,
                train_x=np.tanh(x / scale),
                train_y=y,
                test_x=np.tanh(t / scale),
                test_y=u,
            )
        Path(tmp.name).replace(path)
    return path


def select(path, dataset, labels, split):
    with np.load(path) as z:
        x, y, t, u = [z[k] for k in ("train_x", "train_y", "test_x", "test_y")]
    if x.shape != (len(y), 15) or t.shape != (len(u), 15):
        raise ValueError("Expected 15 features")
    rng = np.random.default_rng(0)

    def balanced(targets, count, seed):
        r = np.random.default_rng(seed)
        idx = np.concatenate(
            [
                r.choice(np.flatnonzero(targets == c), count, replace=False)
                for c in labels
            ]
        )
        r.shuffle(idx)
        return idx

    if split == "binary" and not (dataset == "mnist" and labels == [0, 1]):
        i, j = balanced(y, 5376, 0), balanced(u, 768, 1)
    else:
        i, j = [], []
        for c in labels:
            i.extend(rng.permutation(np.flatnonzero(y == c))[:5376])
            if split != "full":
                j.extend(rng.permutation(np.flatnonzero(u == c))[:768])
        if split == "full":
            if dataset == "fashion":
                i = rng.permutation(i)
            j = np.arange(len(u))
    if len(i) != 5376 * len(labels) or (
        split != "full" and len(j) != 768 * len(labels)
    ):
        raise ValueError("Insufficient samples")
    return (
        x[i],
        np.searchsorted(labels, y[i]).astype("int32"),
        t[j],
        np.searchsorted(labels, u[j]).astype("int32"),
    )
