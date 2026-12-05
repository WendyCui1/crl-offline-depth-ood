"""Offline adaptation of Wang et al.'s Scaling CRL learner (Apache-2.0).

Source: wang-kevin3290/scaling-crl, commit 17acb519ddc4325c8662b1f8c68ed6a5f31857fc.
The learner consumes fixed OGBench transitions and uses OGBench's trainer interface.
"""

from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
from flax.training.train_state import TrainState


class ResidualBackbone(nn.Module):
    width: int
    depth: int

    @nn.compact
    def __call__(self, x):
        init = nn.initializers.lecun_uniform()
        x = nn.Dense(self.width, kernel_init=init)(x)
        x = nn.swish(nn.LayerNorm()(x))
        for block in range(self.depth // 4):
            h = x
            for layer in range(4):
                name = f'block_{block}_{layer}'
                h = nn.Dense(self.width, kernel_init=init, name=name)(h)
                h = nn.swish(nn.LayerNorm(name=f'{name}_norm')(h))
            x = x + h
        return x


class ScalingActor(nn.Module):
    width: int
    depth: int
    action_dim: int

    @nn.compact
    def __call__(self, observations, goals):
        x = ResidualBackbone(self.width, self.depth)(jnp.concatenate((observations, goals[..., :2]), axis=-1))
        init = nn.initializers.lecun_uniform()
        mean = nn.Dense(self.action_dim, kernel_init=init, name='mean')(x)
        log_std = nn.Dense(self.action_dim, kernel_init=init, name='log_std')(x)
        return mean, -5.0 + 3.5 * (1.0 + jnp.tanh(log_std))


class Encoder(nn.Module):
    width: int
    depth: int
    latent_dim: int

    @nn.compact
    def __call__(self, x):
        x = ResidualBackbone(self.width, self.depth)(x)
        return nn.Dense(self.latent_dim, kernel_init=nn.initializers.lecun_uniform())(x)


class ScalingCritic(nn.Module):
    width: int
    depth: int
    latent_dim: int

    @nn.compact
    def __call__(self, observations, actions, goals):
        phi = Encoder(self.width, self.depth, self.latent_dim, name='phi')
        psi = Encoder(self.width, self.depth, self.latent_dim, name='psi')
        return phi(jnp.concatenate((observations, actions), axis=-1)), psi(goals[..., :2])


class ScalingGCDataset:
    """Draw one shared goal per transition using the author's geometric weights."""

    def __init__(self, dataset, config):
        self.dataset = dataset
        self.episode_ends = np.flatnonzero(dataset['terminals'] > 0)
        self.discount = config['discount']
        if not 0 < self.discount < 1 or not self.episode_ends.size or self.episode_ends[-1] != dataset.size - 1:
            raise ValueError('Expected a discount in (0, 1) and complete dataset trajectories')

    def sample(self, batch_size, idxs=None):
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)
        ends = self.episode_ends[np.searchsorted(self.episode_ends, idxs)]
        remaining = ends - idxs
        # Invert the CDF of weights [1e-5, gamma, gamma**2, ..., gamma**remaining].
        self_weight = 1e-5
        log_discount = np.log(self.discount)
        future_mass = -self.discount * np.expm1(remaining * log_discount) / (1 - self.discount)
        draw = np.random.rand(len(idxs)) * (future_mass + self_weight)
        future_draw = np.maximum(draw - self_weight, 0) * (1 - self.discount) / self.discount
        offsets = 1 + np.floor(np.log1p(-future_draw) / log_discount).astype(int)
        offsets = np.where(draw < self_weight, 0, np.minimum(offsets, remaining))
        goals = self.dataset['observations'][idxs + offsets]
        return dict(observations=self.dataset['observations'][idxs], actions=self.dataset['actions'][idxs],
                    actor_goals=goals, value_goals=goals)


class ScalingCRLAgent(flax.struct.PyTreeNode):
    rng: Any
    actor: TrainState
    critic: TrainState
    entropy: TrainState
    target_entropy: float = flax.struct.field(pytree_node=False)
    logsumexp_penalty: float = flax.struct.field(pytree_node=False)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        depth = config['depth']
        if depth <= 0 or depth % 4:
            raise ValueError('Scaling CRL depth must be a positive multiple of four')
        rng, actor_key, critic_key = jax.random.split(jax.random.PRNGKey(seed), 3)
        action_dim = ex_actions.shape[-1]
        actor = ScalingActor(config['width'], depth, action_dim)
        critic = ScalingCritic(config['width'], depth, config['latent_dim'])
        # The original models are initialized with all-ones examples of the corresponding shapes.
        observations = jnp.ones((1, ex_observations.shape[-1]), dtype=jnp.float32)
        actions = jnp.ones((1, action_dim), dtype=jnp.float32)
        actor_state = TrainState.create(apply_fn=actor.apply, params=actor.init(actor_key, observations, observations),
                                        tx=optax.adam(config['actor_lr']))
        critic_state = TrainState.create(apply_fn=critic.apply,
                                         params=critic.init(critic_key, observations, actions, observations),
                                         tx=optax.adam(config['critic_lr']))
        entropy_state = TrainState.create(apply_fn=None, params={'log_alpha': jnp.asarray(0.0, dtype=jnp.float32)},
                                          tx=optax.adam(config['entropy_lr']))
        return cls(rng, actor_state, critic_state, entropy_state,
                   -config['entropy_param'] * action_dim, config['logsumexp_penalty'])

    def actor_loss(self, params, batch, seed):
        observations, goals = batch['observations'], batch['actor_goals']
        mean, log_std = self.actor.apply_fn(params, observations, goals)
        std = jnp.exp(log_std)
        raw_actions = mean + std * jax.random.normal(seed, shape=mean.shape, dtype=mean.dtype)
        actions = jnp.tanh(raw_actions)
        log_prob = jax.scipy.stats.norm.logpdf(raw_actions, loc=mean, scale=std)
        log_prob = (log_prob - jnp.log(1 - actions**2 + 1e-6)).sum(axis=-1)
        phi, psi = self.critic.apply_fn(self.critic.params, observations, actions, goals)
        q = -jnp.linalg.norm(phi - psi, axis=-1)
        return jnp.mean(jnp.exp(self.entropy.params['log_alpha']) * log_prob - q), log_prob

    def critic_loss(self, params, batch):
        phi, psi = self.critic.apply_fn(params, batch['observations'], batch['actions'], batch['value_goals'])
        logits = -jnp.linalg.norm(phi[:, None, :] - psi[None, :, :], axis=-1)
        info_nce = jnp.mean(jax.nn.logsumexp(logits, axis=1) - jnp.diag(logits))
        normalizer = jax.nn.logsumexp(logits + 1e-6, axis=1)
        return info_nce + self.logsumexp_penalty * jnp.mean(normalizer**2)

    def entropy_loss(self, params, log_prob):
        return jnp.exp(params['log_alpha']) * jnp.mean(jax.lax.stop_gradient(-log_prob - self.target_entropy))

    def metrics(self, actor_loss, log_prob, critic_loss, entropy_loss):
        return {
            'actor/actor_loss': actor_loss,
            'actor/sample_entropy': -log_prob.mean(),
            'critic/contrastive_loss': critic_loss,
            'entropy/loss': entropy_loss,
            'entropy/log_alpha': self.entropy.params['log_alpha'],
        }

    @jax.jit
    def update(self, batch):
        rng, actor_key = jax.random.split(self.rng)
        (actor_loss, log_prob), actor_grad = jax.value_and_grad(self.actor_loss, has_aux=True)(
            self.actor.params, batch, actor_key
        )
        entropy_loss, entropy_grad = jax.value_and_grad(self.entropy_loss)(self.entropy.params, log_prob)
        critic_loss, critic_grad = jax.value_and_grad(self.critic_loss)(self.critic.params, batch)
        updated = self.replace(rng=rng, actor=self.actor.apply_gradients(grads=actor_grad),
                               entropy=self.entropy.apply_gradients(grads=entropy_grad),
                               critic=self.critic.apply_gradients(grads=critic_grad))
        return updated, self.metrics(actor_loss, log_prob, critic_loss, entropy_loss)

    @jax.jit
    def total_loss(self, batch, grad_params=None):
        """Report validation losses through OGBench's agent interface."""
        actor_loss, log_prob = self.actor_loss(self.actor.params, batch, self.rng)
        critic_loss = self.critic_loss(self.critic.params, batch)
        entropy_loss = self.entropy_loss(self.entropy.params, log_prob)
        return actor_loss + critic_loss + entropy_loss, self.metrics(actor_loss, log_prob, critic_loss, entropy_loss)

    @jax.jit
    def sample_actions(self, observations, goals, seed, temperature=0.0):
        mean, log_std = self.actor.apply_fn(self.actor.params, observations, goals)
        noise = jax.random.normal(seed, shape=mean.shape, dtype=mean.dtype)
        return jnp.tanh(mean + temperature * jnp.exp(log_std) * noise)


def get_config():
    return ml_collections.ConfigDict(dict(
        agent_name='scaling_crl', dataset_class='ScalingGCDataset', discrete=False, frame_stack=None,
        depth=4, width=256, latent_dim=64, batch_size=256, discount=0.99,
        actor_lr=3e-4, critic_lr=3e-4, entropy_lr=3e-4, entropy_param=0.5, logsumexp_penalty=0.1,
    ))
