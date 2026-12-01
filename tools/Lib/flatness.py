"""Participating-client estimate of FedGF flatness discrepancy (paper Eq. 7).

For the uploaded local models w_i and their aggregated global model w, compute
abs(S_global - sum_i n_i / sum_j n_j * S_i), where S is the increase in mean
cross-entropy inside an L2 parameter ball. The global objective uses the union
of the same participating clients' data, not the test set or all 100 clients.

Sharpness defaults to a single SAM perturbation along the normalized gradient.
With multiple steps, projected gradient ascent keeps the largest loss visited,
including the unperturbed point. It is not an exact
solution of the nonconvex inner maximization. Augmented batches are cached once
per measurement so the baseline and perturbed objectives use identical inputs.

Reference: https://proceedings.mlr.press/v235/lee24aa.html
"""

from contextlib import contextmanager
from copy import deepcopy
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from fedlab.utils.serialization import SerializationTool


@contextmanager
def _measurement_rng(device, loaders, seed):
    """Keep diagnostic sampling/augmentation out of the training RNG stream."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    generators = {}
    for loader in loaders:
        for owner in (loader, getattr(loader, 'sampler', None)):
            generator = getattr(owner, 'generator', None)
            if generator is not None and id(generator) not in generators:
                generators[id(generator)] = (generator, generator.get_state())
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.random.default_generator.manual_seed(seed)
            for generator, _ in generators.values():
                generator.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            for generator, state in generators.values():
                generator.set_state(state)


def _objective(model, batches, parameters, with_gradient):
    """Compute sample-weighted mean loss and, optionally, its full gradient."""
    count = sum(target.numel() for _, target in batches)
    total_loss = torch.zeros((), device=parameters[0].device)
    gradient = torch.zeros_like(parameters_to_vector(parameters)) if with_gradient else None
    for inputs, target in batches:
        with torch.set_grad_enabled(with_gradient):
            loss = F.cross_entropy(model(inputs), target, reduction='sum') / count
        total_loss.add_(loss.detach())
        if with_gradient:
            grads = torch.autograd.grad(loss, parameters, allow_unused=True)
            offset = 0
            for parameter, grad in zip(parameters, grads):
                size = parameter.numel()
                if grad is not None:
                    gradient[offset:offset + size].add_(grad.reshape(-1))
                offset += size
    return total_loss.item(), gradient


@torch.no_grad()
def _set_parameters(parameters, values):
    offset = 0
    for parameter in parameters:
        size = parameter.numel()
        parameter.copy_(values[offset:offset + size].view_as(parameter))
        offset += size


def _sharpness(model, batches, rho, steps):
    if rho == 0:
        return 0.0
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError('Sharpness requires trainable model parameters')
    base = parameters_to_vector(parameters).detach().clone()
    delta = torch.zeros_like(base)
    step_size = rho if steps == 1 else 2 * rho / steps
    baseline = None
    best = None
    for _ in range(steps):
        value, gradient = _objective(model, batches, parameters, with_gradient=True)
        if baseline is None:
            baseline = best = value
        best = max(best, value)
        norm = gradient.norm()
        if norm.item() == 0:
            break
        delta.add_(gradient, alpha=step_size / norm.item())
        delta.mul_(torch.clamp(rho / delta.norm().clamp_min(1e-12), max=1.0))
        _set_parameters(parameters, base + delta)
    value, _ = _objective(model, batches, parameters, with_gradient=False)
    return max(best, value) - baseline


def flatness_discrepancy(model, client_parameters, client_loaders, rho,
                         steps=1, seed=0):
    """Measure current uploaded clients only, without changing training state.

    client_parameters and client_loaders must have matching client order.
    Every sample of each supplied loader is used, weighted by sample count.
    Evaluation uses a model copy in eval mode, preserving original parameters,
    gradients, buffers, module modes, optimizer state, and sampling RNG states.
    """
    if rho < 0 or steps < 1:
        raise ValueError('rho must be nonnegative and steps must be positive')
    if not client_loaders or len(client_parameters) != len(client_loaders):
        raise ValueError('Provide matching, nonempty client models and loaders')
    start = perf_counter()
    device = next(model.parameters()).device
    with _measurement_rng(device, client_loaders, seed), torch.enable_grad():
        probe = deepcopy(model).eval()
        probe.zero_grad(set_to_none=True)
        cached = [
            [(inputs.to(device), target.to(device)) for inputs, target in loader]
            for loader in client_loaders
        ]
        counts = [sum(target.numel() for _, target in batches) for batches in cached]
        if any(count == 0 for count in counts):
            raise ValueError('Cannot measure sharpness on an empty client loader')
        total = sum(counts)
        all_batches = [batch for batches in cached for batch in batches]
        global_sharpness = _sharpness(probe, all_batches, rho, steps)
        local_sharpness = 0.0
        for weights, batches, count in zip(client_parameters, cached, counts):
            SerializationTool.deserialize_model(probe, weights)
            local_sharpness += count / total * _sharpness(probe, batches, rho, steps)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return {
            'flatness_discrepancy': abs(global_sharpness - local_sharpness),
            'global_sharpness': global_sharpness,
            'local_sharpness': local_sharpness,
            'flatness_num_clients': len(client_loaders),
            'flatness_num_samples': total,
            'flatness_time': perf_counter() - start,
        }
