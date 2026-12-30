from typing import NamedTuple

import jax
import jax.numpy as jnp

N_QUBITS = 5

STATE_SIZE = 32
FEATURES_PER_QUBIT = 3
READOUT_FEATURES_PER_QUBIT = 2
N_REUPLOADS = 20
PARAMETER_LAYER_DEPTH = 10


def _apply_cnot(state, control, target):
    bits = jnp.arange(STATE_SIZE)
    control_mask = 1 << (N_QUBITS - 1 - control)
    target_mask = 1 << (N_QUBITS - 1 - target)
    flipped = jnp.where((bits & control_mask) != 0, bits ^ target_mask, bits)
    return state.reshape(-1)[flipped].reshape((2,) * N_QUBITS)


def _apply_single_qubit_gate(state, gate, wire):
    state = jnp.moveaxis(state, wire, 0)
    state = jnp.tensordot(gate, state, axes=([1], [0]))
    return jnp.moveaxis(state, 0, wire)


def _rot(alpha, beta, gamma):
    return _rz(gamma) @ _ry(beta) @ _rz(alpha)


def _ry(angle):
    half = angle / 2
    return jnp.array(
        [[jnp.cos(half), -jnp.sin(half)], [jnp.sin(half), jnp.cos(half)]],
        dtype=jnp.complex64,
    )


def _rz(angle):
    half = angle / 2
    return jnp.array(
        [[jnp.exp(-1j * half), 0.0], [0.0, jnp.exp(1j * half)]],
        dtype=jnp.complex64,
    )


def encoding_layer(state, inputs, weights, biases):
    constant_inputs = jax.lax.stop_gradient(
        inputs.reshape(N_QUBITS, FEATURES_PER_QUBIT)
    )
    features = weights * constant_inputs + biases
    for qubit in range(N_QUBITS):
        state = _apply_single_qubit_gate(state, _rot(*features[qubit]), qubit)
    return state


def _cnot_ring(state):
    for control in range(N_QUBITS):
        state = _apply_cnot(state, control, (control + 1) % N_QUBITS)
    return state


def quantum_probs(params, inputs, *, tail=False, paper=False):
    """Full Born distribution. Wire 0 is the most significant bit."""
    initial = jnp.zeros((2,) * N_QUBITS, dtype=jnp.complex64).at[(0,) * N_QUBITS].set(1)

    def block(state, layer):
        angles, w, b = layer
        if paper:
            state = encoding_layer(state, inputs, w, b)

        def rotate(state, weights):
            for q in range(N_QUBITS):
                state = _apply_single_qubit_gate(state, _rot(*weights[q]), q)
            if not tail:
                state = _cnot_ring(state)
            return state, None

        state, _ = jax.lax.scan(rotate, state, angles)
        if tail:
            state = _cnot_ring(state)
        if not paper:
            state = encoding_layer(state, inputs, w, b)
        return state, None

    state, _ = jax.lax.scan(
        block,
        initial,
        (params["theta_rep"], params["encoding_w"], params["encoding_b"]),
    )
    if "phi_read_rot" in params:
        for q, (a, b) in enumerate(params["phi_read_rot"]):
            state = _apply_single_qubit_gate(state, _ry(b) @ _rz(a), q)
    return jnp.abs(state.reshape(-1)) ** 2


def wrap_to_pi(values):
    return (values + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


class AdamState(NamedTuple):
    step: jnp.ndarray
    m: dict
    v: dict


def init_adam(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return AdamState(jnp.array(0, dtype=jnp.int32), zeros, zeros)


def adam_update(params, grads, state, lr, wrap=True):
    step = state.step + 1
    b1, b2, eps = 0.9, 0.999, 1e-8

    new_params, new_m, new_v = {}, {}, {}
    for name, value in params.items():
        grad = grads[name]
        m = b1 * state.m[name] + (1.0 - b1) * grad
        v = b2 * state.v[name] + (1.0 - b2) * grad * grad
        mh = m / (1.0 - b1**step)
        vh = v / (1.0 - b2**step)
        updated = value - lr * mh / (jnp.sqrt(vh) + eps)
        new_params[name] = wrap_to_pi(updated) if wrap else updated
        new_m[name], new_v[name] = m, v
    return new_params, AdamState(step, new_m, new_v)


def init_params(
    key, depth=PARAMETER_LAYER_DEPTH, readout=True, circuit_layers=N_REUPLOADS
):
    """Initialize trainable rotations and identity affine maps."""
    theta_key, readout_key = jax.random.split(key)
    params = {
        "theta_rep": 0.01
        * jax.random.normal(
            theta_key,
            (circuit_layers, depth, N_QUBITS, 3),
            dtype=jnp.float32,
        ),
        "phi_read_rot": 0.01
        * jax.random.normal(
            readout_key,
            (N_QUBITS, READOUT_FEATURES_PER_QUBIT),
            dtype=jnp.float32,
        ),
        "encoding_w": jnp.ones(
            (circuit_layers, N_QUBITS, FEATURES_PER_QUBIT),
            dtype=jnp.float32,
        ),
        "encoding_b": jnp.zeros(
            (circuit_layers, N_QUBITS, FEATURES_PER_QUBIT),
            dtype=jnp.float32,
        ),
    }

    if not readout:
        del params["phi_read_rot"]
    return params
