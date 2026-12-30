"""Run one configuration per process or iterate over a paper experiment."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import circuit as q
from . import data, mlp
from .experiments import registry


def objective(scores, y, task):
    if task.loss == "mlp":
        return -jax.nn.log_softmax(scores)[jnp.arange(len(y)), y].mean()
    target = jax.nn.one_hot(y, scores.shape[1])
    if task.loss == "bce":
        p = jnp.clip(scores, 1e-7, 1 - 1e-7)
        return -jnp.mean(target * jnp.log(p) + (1 - target) * jnp.log1p(-p))
    true = scores[jnp.arange(len(y)), y]
    rival = jnp.max(jnp.where(target.astype(bool), -jnp.inf, scores), axis=1)
    return jax.nn.relu(task.margin - true + rival).mean()


def train(task, args, seed):
    folder = args.out / args.layout / task.name / f"seed{seed}"
    settings = {
        "task": asdict(task),
        "seed": seed,
        "epochs": args.epochs,
        "layout": args.layout,
        "lr": 0.001,
        "batch": 256,
    }
    if (folder / "done.json").exists() and json.loads(
        (folder / "config.json").read_text()
    ) == settings:
        print("Already complete", folder)
        return
    if folder.exists():
        raise FileExistsError(f"Existing run at {folder}. Choose another --out.")
    labels = list(map(int, task.digits))
    k = len(labels)
    pair = labels if task.split == "binary" and task.dataset == "fashion" else None
    cache = data.prepare(args.data, task.dataset, pair)
    x, y, t, u = data.select(cache, task.dataset, labels, task.split)
    x, y, t = map(jnp.asarray, (x, y, t))
    key = jax.random.PRNGKey(seed)
    classical = task.loss == "mlp"
    paper = args.layout == "paper"
    if classical:
        params = mlp.init_params(key, k)
        predict = mlp.logits
    else:
        params = q.init_params(
            key, task.depth, readout=not paper and task.split != "binary"
        )

        def predict(w, batch):
            return jax.vmap(
                lambda row: q.quantum_probs(w, row, tail=task.tail, paper=paper)
            )(batch)[:, :k]

    def loss(w, bx, by):
        return objective(predict(w, bx), by, task)

    @jax.jit
    def epoch(w, opt, batches, features, targets):
        def step(carry, idx):
            w, opt = carry
            value, g = jax.value_and_grad(loss)(w, features[idx], targets[idx])
            return q.adam_update(w, g, opt, 0.001, wrap=not classical), value

        return jax.lax.scan(step, (w, opt), batches)

    evaluate = jax.jit(predict)
    opt = q.init_adam(params)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(settings, indent=2))
    print(folder, jax.devices(), sum(a.size for a in params.values()), flush=True)
    best = -1
    with (folder / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "test_accuracy"])
        for e in range(1, args.epochs + 1):
            key, shuffle = jax.random.split(key)
            batches = jax.random.permutation(shuffle, len(y)).reshape(-1, 256)
            (params, opt), losses = epoch(params, opt, batches, x, y)
            value = float(losses.mean())
            if not np.isfinite(value):
                raise FloatingPointError(e)
            acc = ""
            if e == 1 or e % 10 == 0 or e == args.epochs:
                pred = np.concatenate(
                    [
                        np.asarray(evaluate(params, t[i : i + 256])).argmax(1)
                        for i in range(0, len(u), 256)
                    ]
                )
                acc = float((pred == u).mean())
                best = max(best, acc)
                print(e, value, acc, flush=True)
            writer.writerow([e, value, acc])
            f.flush()
    np.savez_compressed(folder / "predictions.npz", y=u, pred=pred)
    (folder / "done.json").write_text(json.dumps({"final": acc, "peak": best}))


def main():
    groups = registry()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=groups)
    p.add_argument("--list", action="store_true")
    p.add_argument("--index", type=int)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--layout", choices=["server", "paper"], default="server")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    tasks = groups[args.suite]
    if args.epochs < 1 or any(s < 0 for s in args.seeds):
        p.error("Invalid epochs or seed")
    if args.index is not None and not 0 <= args.index < len(tasks):
        p.error("Index out of range")
    for i, task in enumerate(tasks):
        if args.index is not None and args.index != i:
            continue
        if args.list:
            print(i, task.name)
            continue
        for seed in args.seeds:
            train(task, args, seed)


if __name__ == "__main__":
    main()
