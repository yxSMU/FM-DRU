# FM-DRU

JAX research code for **Enhancing Data Re-uploading Quantum Classifiers through Fourier Coefficient Flexibility and Margin-Based Learning**.

Train a five-qubit classifier on MNIST and Fashion-MNIST, compare it with a two-hidden-layer MLP, and run the depth, loss, entanglement and margin ablations. The repository includes source code and experiment definitions only. It does not contain trained weights, data, logs, or infrastructure credentials.

![FM-DRU training framework, enhanced variational block, and class separation during training](assets/framework.png)

## Quick start

Use Python 3.11. Run commands from the repository root. CPU execution is sufficient for the tests. For GPU training, install a JAX build compatible with the target CUDA environment and check the devices before starting.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import jax; print(jax.devices())"
python -m unittest discover -s tests
python -m fmdru.train table5 --list
python -m fmdru.train table5 --index 0 --seeds 0 --epochs 1 --out runs/smoke
```

The first run downloads the public Keras dataset files over HTTPS under `data/`. Use `--data DIR` for another cache location. Offline users can supply the original `mnist/mnist.npz` or four Fashion-MNIST IDX gzip files under `fashion/` within that directory. The code fits PCA on training images only. Do not commit the data or run directories.

## Experiment map

| Paper | CLI suite | Configurations before seeds | Coverage |
|---|---|---:|---|
| Table 1 | table1 | 10 | Binary class pairs on both datasets |
| Table 2 | table2 | 4 | MNIST 4/8 and Fashion-MNIST 8/9 classes |
| Table 3 | table3 | 2 | Full ten-class tests |
| Table 4 | table4 | 20 | FM-DRU and 15–256–128–K ReLU MLP with cross-entropy |
| Table 5 and Fig. 2 | table5 | 4 | BCE vs. margin at R=1 and 10, confusion matrices |
| Fig. 3 | fig3 | 15 | R=1, 5, 10, 15, 20 |
| Fig. 4 | fig4 | 6 | Ring after each ROT layer vs. only at the block end |
| Fig. 5 | fig5 | 56 | Six task-specific margin grids |

The comparison methods cited from other articles are not implemented. Figure 1 is a schematic. See [experiment definitions](fmdru/experiments.py) for the exact class lists, margins and split names. Digits such as `358` mean labels 3, 5 and 8 in ascending order.

## Training and evaluation

```bash
# Full five-run joint ablation and its report
python -m fmdru.train table5
python -m fmdru.report table5

# Use the same pattern for other suites
python -m fmdru.train fig4
python -m fmdru.report fig4

# Select a specific configuration and seed for a GPU worker
python -m fmdru.train fig5 --list
CUDA_VISIBLE_DEVICES=0 python -m fmdru.train fig5 --index 0 --seeds 0
```

By default a suite runs all its configurations sequentially with seeds 0–4 for 1,000 epochs. Use distinct indices or seeds for parallel jobs. Prepare the data once before starting several workers. Matched completed tasks are reused across suites. An incomplete run or conflicting configuration is never overwritten. Use a fresh `--out` for a different epoch budget. The trainer does not save weights or support resuming an interrupted run.

## Reporting

Use the `*.summary.csv` file for the main accuracy comparison. For Tables 1–4 and Figures 3–5, take the highest recorded test accuracy within each run, then report the mean and sample standard deviation of those peaks. For Table 5 and Figure 2, use final predictions so that accuracy and the class metrics describe the same checkpoint.

Each configuration and seed produces a config, loss history, final predictions, and completion record in `runs/<layout>/`. To report a subset of seeds, pass the same `--seeds` to both commands. Reports require all configurations of the selected suite. CSV values are percentages with sample SD across runs (undefined for one run). Plots are generated for table5 and fig3–fig5. The detailed CSV retains final and peak accuracy. Evaluation occurs at epoch 1, every 10 epochs, and the last epoch. Precision, recall and F1 are macro-averaged within each run. A peak selected on test data is an exploratory statistic and can be optimistic.

## Circuit conventions

Use the default layout for the main experiments. Pass the same `--layout` to training and reporting.

- `server` (default) follows the archived implementation. Each of 20 blocks applies R variational layers and then affine encoding. An RZ–RY readout follows the last block except in the historical binary protocol. At R=10 this gives 3,610 parameters with readout or 3,600 without it.
- `paper` is an optional encoding-first variant retained for compatibility. Each block encodes before its R variational layers and there is no separate readout. This changes the circuit and is not expected to reproduce the server weights.

Each qubit receives three consecutive PCA features, with independent trainable scale and bias per block. ROT applies RZ, RY, RZ in time order. CNOTs follow 0→1→2→3→4→0. Wire 0 is most significant. The class scores are the first K of 32 Born probabilities, without renormalization. The hinge loss is max(0, m − p_true + max_other). BCE clips to [1e-7, 1−1e-7] and averages over examples and classes. JAX differentiates the state-vector simulation. Adam uses learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8 and batch size 256. Quantum parameters are wrapped after updates.

## Data and reproduction limits

- Each task selects 5,376 training examples per class. The balanced split samples 768 test examples per class using a single interleaved random stream with seed 0. Full ten-class benchmarks use all 10,000 test images. The ten-class ablation uses 7,680.
- Historical binary runs use separate stratified draws with seeds 0 and 1, except MNIST 0/1, which uses the interleaved stream. Fashion binary tasks fit PCA within the selected pair. Other runs use the entire training split. PCA coordinates are scaled by training standard deviations and passed through tanh. The orientation constants in data.py fix the arbitrary signs of the components against reference preprocessing.
- This is a consolidated implementation. Per-task settings missing from the manuscript or archives use explicit defaults, including margin 0.30 for Table 1 and five runs for each suite. Historical runs differed in seed counts and evaluation cadence. Verify these choices before claiming exact replication. Regenerating PCA, changing accelerator or JAX version, and using scan instead of unrolled gates can change floating-point results and subsequent optimization trajectories.
- No original benchmark result is hard-coded. The source package omits the unrelated scheduling, finite-shot and exploratory experiments.
