"""Single-host data parallelism for the upstream OGBench CRL update."""

import time

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


BENCHMARK_WARMUP = 50


class DataParallelCRL:
    def __init__(self, devices, batch_size):
        device_count = len(devices)
        if not device_count or batch_size <= 0 or batch_size % device_count:
            raise ValueError('The global batch size must be positive and divisible by the device count')
        mesh = Mesh(np.asarray(devices, dtype=object), ('batch',))
        self.batch_sharding = NamedSharding(mesh, PartitionSpec('batch'))
        self.replicated = NamedSharding(mesh, PartitionSpec())
        shardings = (self.replicated, self.batch_sharding)

        # Trace the original losses with their global shapes. XLA partitions the batch and
        # supplies the collectives required for all-pairs logits, actor normalization and gradients.
        self._update = jax.jit(
            lambda agent, batch: agent.update(batch),
            in_shardings=shardings,
            out_shardings=(self.replicated, self.replicated),
        )
        self._validation = jax.jit(
            lambda agent, batch: agent.total_loss(batch, grad_params=None)[1],
            in_shardings=shardings,
            out_shardings=self.replicated,
        )

    def place_agent(self, agent):
        return jax.device_put(agent, self.replicated)

    def update(self, agent, batch):
        return self._update(agent, jax.device_put(batch, self.batch_sharding))

    def validation(self, agent, batch):
        return self._validation(agent, jax.device_put(batch, self.batch_sharding))

    @staticmethod
    def on_device(agent, device):
        replica = jax.tree.map(lambda value: value.addressable_data(0), agent)
        return jax.device_put(replica, device)


def benchmark_updates(agent, update, sample_batch, batch_size, measured_updates):
    """Time the sample, transfer and update loop without evaluations or checkpoint I/O."""
    start = time.perf_counter()
    agent, metrics = update(agent, sample_batch(batch_size))
    jax.block_until_ready((agent, metrics))
    first_update = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(BENCHMARK_WARMUP - 1):
        agent, metrics = update(agent, sample_batch(batch_size))
    jax.block_until_ready((agent, metrics))
    warmup = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(measured_updates):
        agent, metrics = update(agent, sample_batch(batch_size))
    jax.block_until_ready((agent, metrics))
    elapsed = time.perf_counter() - start

    return dict(warmup_updates=BENCHMARK_WARMUP, measured_updates=measured_updates,
                first_update_seconds=first_update, remaining_warmup_seconds=warmup,
                measured_seconds=elapsed, updates_per_second=measured_updates / elapsed)
