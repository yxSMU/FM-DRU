"""Two-hidden-layer ReLU baseline."""

import jax
import jax.numpy as jnp


def init_params(key, classes):
    widths = (15, 256, 128, classes)
    keys = jax.random.split(key, 3)
    dimensions = zip(widths, widths[1:], keys)
    params = {}
    for index, (fan_in, fan_out, layer_key) in enumerate(dimensions, 1):
        params[f"w{index}"] = jax.random.normal(
            layer_key, (fan_in, fan_out)
        ) * jnp.sqrt(2.0 / fan_in)
        params[f"b{index}"] = jnp.zeros((fan_out,), dtype=jnp.float32)
    return params


def logits(params, inputs):
    hidden = jax.nn.relu(inputs @ params["w1"] + params["b1"])
    hidden = jax.nn.relu(hidden @ params["w2"] + params["b2"])
    return hidden @ params["w3"] + params["b3"]
