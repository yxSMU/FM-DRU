import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fmdru import circuit as q
from fmdru import mlp
from fmdru.experiments import Task, registry
from fmdru.report import metrics
from fmdru.train import objective


class Core(unittest.TestCase):
    def test_gates(self):
        for n in range(32):
            state = jnp.eye(32)[n].reshape((2,) * 5)
            ref = n
            for i in range(5):
                if ref & (16 >> i):
                    ref ^= 16 >> ((i + 1) % 5)
            self.assertEqual(int(q._cnot_ring(state).argmax()), ref)

    def test_topology(self):
        key = jax.random.PRNGKey(1)
        for r, readout, num in [(1, True, 910), (10, False, 3600), (10, True, 3610)]:
            p = q.init_params(key, r, readout)
            self.assertEqual(sum(v.size for v in p.values()), num)
        x = jnp.arange(15) / 10
        p = q.init_params(key, 1, True, 2)
        a = q.quantum_probs(p, x)
        self.assertAlmostEqual(float(a.sum()), 1, places=5)
        np.testing.assert_allclose(a, q.quantum_probs(p, x, tail=True), atol=1e-6)
        self.assertEqual(sum(v.size for v in mlp.init_params(key, 10).values()), 38282)

    def test_scores(self):
        p = jnp.array([[0.1, 0.35, 0.2], [0.05, 0.2, 0.05]])
        y = jnp.array([1, 0])
        self.assertAlmostEqual(
            float(objective(p, y, Task("mnist", "012", 0.2))), 0.2, places=6
        )
        target = np.eye(3)[y]
        b = -(target * np.log(p) + (1 - target) * np.log1p(-p)).mean()
        self.assertAlmostEqual(
            float(objective(p, y, Task("mnist", "012", loss="bce"))), b, places=6
        )

    def test_metrics(self):
        m, c = metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
        np.testing.assert_allclose(m, [75, 100 * 5 / 6, 75, 100 * 11 / 15])
        np.testing.assert_allclose(c.sum(1), 100)

    def test_registry(self):
        suites = registry()
        self.assertEqual(list(map(len, suites.values())), [10, 4, 2, 20, 4, 15, 6, 56])
        for tasks in suites.values():
            self.assertEqual(len(tasks), len({t.name for t in tasks}))
            for t in tasks:
                self.assertEqual(sorted(set(t.digits)), list(t.digits))
