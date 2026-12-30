# FM-DRU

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
