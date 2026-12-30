"""Small differentiable circuit check, without downloads."""

import unittest

import jax
import jax.numpy as jnp

from fmdru import circuit as q


class Gradient(unittest.TestCase):
    def test_gradient(self):
        p = q.init_params(jax.random.PRNGKey(2), 2, False, 1)
        x = jnp.linspace(-1.0, 1.0, 15)

        def score(w):
            return q.quantum_probs(w, x, paper=True)[0]

        g = jax.grad(score)(p)
        self.assertTrue(all(jnp.isfinite(v).all() for v in g.values()))
        self.assertGreater(float(jnp.linalg.norm(g["theta_rep"])), 0.0)


class Sampling(unittest.TestCase):
    def test_mnist_binary_split(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np

        from fmdru.data import select

        with TemporaryDirectory() as root:
            path = Path(root) / "pca.npz"
            np.savez(
                path,
                train_x=np.zeros((11000, 15)),
                test_x=np.zeros((1800, 15)),
                train_y=np.repeat([0, 1], 5500),
                test_y=np.repeat([0, 1], 900),
            )
            _, y, _, u = select(path, "mnist", [0, 1], "binary")
            np.testing.assert_array_equal(np.bincount(y), [5376, 5376])
            np.testing.assert_array_equal(np.bincount(u), [768, 768])
