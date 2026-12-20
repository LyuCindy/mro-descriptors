"""Niobate paired random streams and native ApolloX sampling adapter."""

import ast
import hashlib
import inspect
import textwrap
from types import FunctionType, SimpleNamespace

import numpy as np

from .cell_protocol import AuditedCell

BATCH_SIZE = 25
NATOMS = 176
SEED_NAMESPACES = {"NT4": "NT4-20261108-v1", "NT8": "NT8-strict-replication-v1"}


def random_seed(system, target, attempt, stream):
    key = f"{SEED_NAMESPACES[system]}/{target}/{attempt:03d}/{stream}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


LATENT_DIM = 128
SIGMAS = 50
LANGEVIN = SimpleNamespace(n_step_each=100, step_lr=1e-4, min_sigma=0.0, save_traj=False, disable_bar=False)
NOISE_STEPS = SIGMAS * LANGEVIN.n_step_each


def array_sha(array):
    return hashlib.sha256(np.asarray(array, dtype="<f4", order="C").tobytes()).hexdigest()


def shared_inputs(system, target, protocol, attempts, latent_dim=LATENT_DIM, n_atoms=NATOMS, noise_steps=NOISE_STEPS):
    shape = (len(attempts), n_atoms, 3)
    latent = np.empty((len(attempts), latent_dim), dtype=np.float32)
    initial = np.empty(shape, dtype=np.float32)
    noise = np.empty((noise_steps, *shape), dtype=np.float32)
    records = []
    for index, attempt in enumerate(attempts):
        seeds = {stream: random_seed(system, target, attempt, stream) for stream in ("latent", "initial", "langevin")}
        latent[index] = np.random.Generator(np.random.PCG64(seeds["latent"])).standard_normal(latent_dim, dtype=np.float32)
        initial[index] = np.random.Generator(np.random.PCG64(seeds["initial"])).random((n_atoms, 3), dtype=np.float32)
        draws = np.random.Generator(np.random.PCG64(seeds["langevin"])).standard_normal((noise_steps, n_atoms, 3), dtype=np.float32)
        noise[:, index] = draws
        records.append(dict(attempt_id=attempt, target=target, batch_id=(attempt - 1) // BATCH_SIZE + 1,
                            latent_seed=seeds["latent"], initial_coords_seed=seeds["initial"],
                            noise_seed=seeds["langevin"], latent_sha256=array_sha(latent[index]),
                            initial_coords_sha256=array_sha(initial[index]), langevin_noise_sha256=array_sha(draws),
                            random_input_protocol=protocol))
    return latent, initial.reshape(-1, 3), noise.reshape(noise_steps, -1, 3), records


class AuditedTorch:
    """Replace only the two random draws in a private copy of the native method."""

    def __init__(self, torch, initial, noise):
        self.torch = torch
        self.initial = initial
        self.noise = noise
        self.initial_used = False
        self.step = 0

    def __getattr__(self, name):
        if name.startswith(("rand", "normal", "bernoulli", "multinomial")):
            raise ValueError(f"Unexpected native random method: {name}")
        return getattr(self.torch, name)

    def rand(self, shape, *, device):
        if self.initial_used or tuple(map(int, shape)) != tuple(self.initial.shape) or device != self.initial.device:
            raise ValueError("Native initial-coordinate random request changed")
        self.initial_used = True
        return self.initial

    def randn_like(self, source):
        if not self.initial_used or self.step >= len(self.noise) or source.shape != self.initial.shape:
            raise ValueError("Native Langevin random request changed")
        if source.dtype != self.noise.dtype or source.device != self.noise.device:
            raise ValueError("Native Langevin random dtype or device changed")
        result = self.noise[self.step]
        self.step += 1
        return result


def native_method(model):
    native = inspect.unwrap(model.langevin_dynamics.__func__)
    source = textwrap.dedent(inspect.getsource(native))
    random_calls = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr.startswith(("rand", "normal", "bernoulli", "multinomial")):
                random_calls.append(ast.unparse(node.func))
    if sorted(random_calls) != ["torch.rand", "torch.randn_like"]:
        raise ValueError(f"Unexpected native sampler random operations: {random_calls}")
    return native, hashlib.sha256(source.encode()).hexdigest()


def sample(model, props, numbers, system, target, attempts, mode, cell, lattice_params_to_matrix_torch):
    """Run one batch with normalised descriptor tensors and ordered atomic numbers.

    Use predicted for A, scaled for B and reference for full-cell conditioning.
    A must still be rescaled with late_rescale() before fixed-cell relaxation.
    """
    import torch

    if mode not in ("predicted", "scaled", "reference"):
        raise ValueError(mode)
    attempts = list(attempts)
    numbers = list(map(int, numbers))
    if len(numbers) != NATOMS or not attempts or len(set(attempts)) != len(attempts):
        raise ValueError("Check atom count and attempt IDs")
    model.eval()
    method, method_sha = native_method(model)
    latent, initial, noise, records = shared_inputs(system, target, SEED_NAMESPACES[system], attempts)
    for row in records:
        row.update(sigma_sha256=array_sha(model.sigmas.detach().cpu().numpy()), method_sha256=method_sha)
    counts = torch.full((len(attempts),), NATOMS, dtype=torch.long, device=model.device)
    atom_types = torch.tensor(numbers, device=model.device).repeat(len(attempts))
    conditions = {key: value.repeat(len(attempts), 1) for key, value in props.items()}
    conditions["composition"] = (atom_types, counts)
    with torch.no_grad():
        conditioned = model.zgivenc(torch.as_tensor(latent, device=model.device), model.multiemb(conditions))
        draws = AuditedTorch(torch, torch.as_tensor(initial, device=model.device), torch.as_tensor(noise, device=model.device))
        context = AuditedCell(model, torch, lattice_params_to_matrix_torch, {"cell_mode": mode}, cell,
                              method.__globals__["frac_to_cart_coords"], method.__globals__["cart_to_frac_coords"])
        scope = dict(method.__globals__, torch=draws,
                     frac_to_cart_coords=context.frac_to_cart, cart_to_frac_coords=context.cart_to_frac)
        sampler = FunctionType(method.__code__, scope, method.__name__, method.__defaults__, method.__closure__)
        outputs = sampler(context, conditioned, LANGEVIN, counts, atom_types)
        cell_records = context.receipts(outputs, len(attempts))
    if not draws.initial_used or draws.step != NOISE_STEPS:
        raise ValueError(f"Native sampler did not consume exactly {NOISE_STEPS} Langevin inputs")
    if outputs["num_atoms"].tolist() != [NATOMS] * len(attempts) or outputs["atom_types"].tolist() != numbers * len(attempts):
        raise ValueError("Native sampler changed the frozen atom counts or order")
    return outputs, records, cell_records
