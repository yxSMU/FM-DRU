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

All experiments use [train.py](fmdru/train.py). Choose a suite from [experiments.py](fmdru/experiments.py). The commands below list configurations and their zero-based indices without starting training.

| Paper | Experiment | List configurations |
| --- | --- | --- |
| Table 1 | Binary classification on MNIST and Fashion-MNIST | `python -m fmdru.train table1 --list` |
| Table 2 | Four-, eight- and nine-class classification | `python -m fmdru.train table2 --list` |
| Table 3 | Ten-class classification on both datasets | `python -m fmdru.train table3 --list` |
| Table 4 | FM-DRU vs. large-scale MLP | `python -m fmdru.train table4 --list` |
| Table 5 and Fig. 2 | Block depth × loss function and confusion matrices | `python -m fmdru.train table5 --list` |
| Fig. 3 | Circuit depth (1, 5, 10, 15 or 20 layers) | `python -m fmdru.train fig3 --list` |
| Fig. 4 | CNOT ring after each layer vs. at the end of each block | `python -m fmdru.train fig4 --list` |
| Fig. 5 | Margin sweep | `python -m fmdru.train fig5 --list` |

Replace `table5` below with any suite name from the table. Use `--index` to select one configuration or omit it to train the entire suite.

```bash
suite=table5

# Check one configuration with a single epoch in a separate directory.
python -m fmdru.train "$suite" --index 0 --seeds 0 --epochs 1 --out runs/smoke

# Train every configuration with seeds 0–4 for 1,000 epochs each.
python -m fmdru.train "$suite"

# Summarize the completed suite and generate plots where available.
python -m fmdru.report "$suite"
```

[Data and PCA](fmdru/data.py) · [quantum circuit and Adam](fmdru/circuit.py) · [MLP](fmdru/mlp.py) · [metrics and plots](fmdru/report.py).

The first run downloads the public Keras dataset files over HTTPS under `data/`. Use `--data DIR` for another cache location. Offline users can supply the original `mnist/mnist.npz` or four Fashion-MNIST IDX gzip files under `fashion/` within that directory. The code fits PCA on training images only. Do not commit the data or run directories.
