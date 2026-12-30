# FM-DRU

## Quick start

Use Python 3.11. Run commands from the repository root. CPU execution is sufficient for the tests. For GPU training, install a JAX build compatible with the target CUDA environment and check the devices before starting.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import jax; print(jax.devices())"
python -m unittest discover -s tests
```

**Choose what to train.** Each experiment group (such as `table2`) contains several configurations. You can train just one. By default, [train.py](fmdru/train.py) runs seeds 0–4 for 1,000 epochs each. The examples below are alternatives.

**1. Find a configuration.** Add `--list` to any training command in the table below to print the available indices without starting training.

```bash
python -m fmdru.train table2 --list
```

| Table 2 index | Dataset | Classes | Margin |
| --- | --- | --- | --- |
| 0 | MNIST | 0–3 | 0.30 |
| 1 | MNIST | 0–7 | 0.10 |
| 2 | Fashion-MNIST | 0–7 | 0.10 |
| 3 | Fashion-MNIST | 0–8 | 0.10 |

**2. Train a single configuration.** Use `--index` to select a row and `--seeds` to choose one or more seeds. For example, these commands all select MNIST digits 0–3. Run only the command you need.

```bash
# Optional one-epoch check in a separate output directory
python -m fmdru.train table2 --index 0 --seeds 0 --epochs 1 --out runs/smoke

# Train seed 0 for 1,000 epochs
python -m fmdru.train table2 --index 0 --seeds 0

# Train all five seeds for this configuration only
python -m fmdru.train table2 --index 0
```

**3. Train a whole group.** Omit `--index` to run every configuration in the selected group. For example, `python -m fmdru.train table2` runs four configurations with five seeds each (20 runs). Each command below starts training for one group.

| Paper | Experiment | Train all configurations |
| --- | --- | --- |
| Table 1 | Binary classification on MNIST and Fashion-MNIST | `python -m fmdru.train table1` |
| Table 2 | Four-, eight- and nine-class classification | `python -m fmdru.train table2` |
| Table 3 | Ten-class classification on both datasets | `python -m fmdru.train table3` |
| Table 4 | FM-DRU vs. large-scale MLP | `python -m fmdru.train table4` |
| Table 5 and Fig. 2 | Block depth × loss function and confusion matrices | `python -m fmdru.train table5` |
| Fig. 3 | Circuit depth (1, 5, 10, 15 or 20 layers) | `python -m fmdru.train fig3` |
| Fig. 4 | CNOT ring after each layer vs. at the end of each block | `python -m fmdru.train fig4` |
| Fig. 5 | Margin sweep | `python -m fmdru.train fig5` |

**4. Summarize results.** Once every configuration in a group has finished for the requested seeds, run the matching report command. Replace `table2` with the group you trained.

```bash
python -m fmdru.report table2
```

Reports use seeds 0–4 by default. If you trained only seed 0 for every configuration, add `--seeds 0`. If you changed `--out`, pass the same directory to the report command. For a single configuration, check `history.csv` for per-epoch metrics and `done.json` for final and peak accuracy in each seed directory under `runs/server/` (default layout).

[Experiment configurations](fmdru/experiments.py) · [Data and PCA](fmdru/data.py) · [quantum circuit and Adam](fmdru/circuit.py) · [MLP](fmdru/mlp.py) · [metrics and plots](fmdru/report.py).

The first run downloads the public Keras dataset files over HTTPS under `data/`. Use `--data DIR` for another cache location. Offline users can supply the original `mnist/mnist.npz` or four Fashion-MNIST IDX gzip files under `fashion/` within that directory. The code fits PCA on training images only. Do not commit the data or run directories.
