"""Pure JAX Soft Actor-Critic with batched collection and on-device replay."""
from dataclasses import dataclass
from functools import partial

from flax import linen as nn, struct
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax

from .env import ACTION_DIM, OBS_DIM, EnvState, obs_dim, reset, step_auto_reset
from .ppo import evaluate_policy, sample_action

F, I = jnp.float32, jnp.int32


@dataclass(frozen=True)
class SACConfig:
    num_envs: int = 64
    capacity: int = 262_144
    batch_size: int = 256
    warmup_steps: int = 10_240  # transitions, not vector steps
    updates_per_step: int = 16
    chunk_size: int = 64
    hidden_sizes: tuple = (256, 256)
    learning_rate: float = 3e-4
    alpha_lr: float = 3e-4
    initial_alpha: float = .1
    target_entropy: float = -float(ACTION_DIM)
    gamma: float = .99
    tau: float = .005
    reward_scale: float = .02
    max_grad_norm: float = 1.

    def __post_init__(self):
        object.__setattr__(self, 'hidden_sizes', tuple(self.hidden_sizes))
        if (min(self.num_envs, self.batch_size, self.updates_per_step, self.chunk_size,
                self.initial_alpha, self.reward_scale, self.max_grad_norm,
                self.learning_rate, self.alpha_lr, *self.hidden_sizes) <= 0
                or self.capacity < self.batch_size or self.warmup_steps < 0
                or not 0 < self.tau <= 1 or not 0 <= self.gamma <= 1):
            raise ValueError('Invalid SAC dimensions or hyperparameters')


class Actor(nn.Module):
    hidden_sizes: tuple = (256, 256)

    @nn.compact
    def __call__(self, obs):
        x = obs
        for width in self.hidden_sizes:
            x = nn.silu(nn.LayerNorm()(nn.Dense(width)(x)))
        mean = nn.Dense(ACTION_DIM, name='mean')(x)
        log_std = nn.Dense(ACTION_DIM, name='log_std')(x)
        return mean, jnp.clip(log_std, -5., 2.)


class TwinCritic(nn.Module):
    hidden_sizes: tuple = (256, 256)

    @nn.compact
    def __call__(self, obs, action):
        def q(name):
            x = jnp.concatenate((obs, action), axis=-1)
            for i, width in enumerate(self.hidden_sizes):
                x = nn.Dense(width, name=f'{name}_dense_{i}')(x)
                x = nn.silu(nn.LayerNorm(name=f'{name}_norm_{i}')(x))
            return nn.Dense(1, name=name)(x)[..., 0]

        return q('Q1'), q('Q2')


@struct.dataclass
class ReplayBatch:
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    next_obs: jax.Array
    terminated: jax.Array
    truncated: jax.Array


@struct.dataclass
class ReplayBuffer:
    data: ReplayBatch
    ptr: jax.Array
    size: jax.Array

    @classmethod
    def create(cls, capacity=262_144, obs_dim=OBS_DIM):
        if min(capacity, obs_dim) < 1:
            raise ValueError('Empty replay buffer')
        data = ReplayBatch(jnp.zeros((capacity, obs_dim), F),
                           jnp.zeros((capacity, ACTION_DIM), F), jnp.zeros(capacity, F),
                           jnp.zeros((capacity, obs_dim), F), jnp.zeros(capacity, bool),
                           jnp.zeros(capacity, bool))
        return cls(data, I(0), I(0))

    @property
    def capacity(self):
        return self.data.obs.shape[0]

    def add(self, batch):
        """Keep the newest transitions, even for a batch larger than capacity."""
        n = batch.obs.shape[0]
        skip = max(0, n-self.capacity)
        slots = (self.ptr + jnp.arange(skip, n, dtype=I)) % self.capacity
        data = jax.tree.map(lambda buf, x: buf.at[slots].set(x[skip:]), self.data, batch)
        return self.replace(data=data, ptr=(self.ptr+n) % self.capacity,
                            size=jnp.minimum(self.size+n, self.capacity))

    def sample(self, key, batch_size):
        idx = jax.random.randint(key, (batch_size,), 0, self.size, dtype=I)
        return jax.tree.map(lambda x: x[idx], self.data)


ReplayBufferState = ReplayBuffer


@struct.dataclass
class SACTrainState:
    actor: TrainState
    critic: TrainState
    target_params: dict
    temperature: TrainState

    @property
    def alpha(self):
        return jnp.exp(self.temperature.params['log_alpha'])


@struct.dataclass
class SACRunner:
    train_state: SACTrainState
    env_state: EnvState
    obs: jax.Array
    key: jax.Array
    buffer: ReplayBuffer
    env_steps: jax.Array
    episode_return: jax.Array


def _optimizer(config, lr):
    return optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(lr))


@partial(jax.jit, static_argnames=('config',))
def init_sac_runner(key, params, flow, config=SACConfig()):
    rng, ka, kq, ke = jax.random.split(key, 4)
    dim = obs_dim(params)
    dummy = jnp.zeros((1, dim), F)
    actor, critic = Actor(config.hidden_sizes), TwinCritic(config.hidden_sizes)
    actor_params = actor.init(ka, dummy)['params']
    q_params = critic.init(kq, dummy, jnp.zeros((1, ACTION_DIM), F))['params']
    tx = _optimizer(config, config.learning_rate)
    pi = TrainState.create(apply_fn=actor.apply, params=actor_params, tx=tx)
    q = TrainState.create(apply_fn=critic.apply, params=q_params, tx=tx)
    alpha = TrainState.create(apply_fn=None, params={'log_alpha': jnp.log(F(config.initial_alpha))},
                              tx=_optimizer(config, config.alpha_lr))
    ts = SACTrainState(pi.replace(step=I(0)), q.replace(step=I(0)), q_params,
                       alpha.replace(step=I(0)))
    obs, states = jax.vmap(reset, (0, None, None))(
        jax.random.split(ke, config.num_envs), params, flow)
    return SACRunner(ts, states, obs, rng, ReplayBuffer.create(config.capacity, dim),
                     I(0), jnp.zeros(config.num_envs, F))


def _sample(actor, params, obs, key):
    mean, log_std = actor.apply_fn({'params': params}, obs)
    action, _, logp = sample_action(key, mean, log_std)
    return action, logp


def sac_target(batch, next_q, next_logp, alpha, config):
    """Only absorbing terminals remove the soft bootstrap. Timeouts keep it."""
    continuation = jnp.where(batch.terminated, 0., next_q-alpha*next_logp)
    return jax.lax.stop_gradient(config.reward_scale*batch.reward + config.gamma*continuation)


def _learn(state, batch, key, cfg):
    kt, ka = jax.random.split(key)
    actor, critic = state.actor, state.critic
    next_act, logp = _sample(actor, actor.params, batch.next_obs, kt)
    q1, q2 = critic.apply_fn({'params': state.target_params}, batch.next_obs, next_act)
    target = sac_target(batch, jnp.minimum(q1, q2), logp, state.alpha, cfg)

    def critic_loss(weights):
        q1, q2 = critic.apply_fn({'params': weights}, batch.obs, batch.action)
        return .5*jnp.mean((q1-target)**2 + (q2-target)**2)

    q_loss, grad = jax.value_and_grad(critic_loss)(critic.params)
    critic = critic.apply_gradients(grads=grad)

    def actor_loss(weights):
        action, logp = _sample(actor, weights, batch.obs, ka)
        q1, q2 = critic.apply_fn({'params': critic.params}, batch.obs, action)
        return (state.alpha*logp - jnp.minimum(q1, q2)).mean(), logp.mean()

    (pi_loss, avg_logp), grad = jax.value_and_grad(actor_loss, has_aux=True)(actor.params)
    actor = actor.apply_gradients(grads=grad)
    # Gradient of -log(alpha) * stop_gradient(log pi + target_entropy).
    signal = -jax.lax.stop_gradient(avg_logp + cfg.target_entropy)
    temperature = state.temperature.apply_gradients(grads={'log_alpha': signal})
    temperature = temperature.replace(
        params={'log_alpha': jnp.clip(temperature.params['log_alpha'], -16., 5.)})
    targets = jax.tree.map(lambda old, new: old + cfg.tau*(new-old),
                           state.target_params, critic.params)
    trained = SACTrainState(actor, critic, targets, temperature)
    stats = jnp.stack((q_loss, pi_loss, -avg_logp, target.mean()))
    return trained, stats


def _collect(runner, p, flow, cfg):
    key, ka, ke, ktrain = jax.random.split(runner.key, 4)
    ts = runner.train_state
    action = jax.lax.cond(
        runner.env_steps < cfg.warmup_steps,
        lambda k: jax.random.uniform(k, (cfg.num_envs, ACTION_DIM), F, -1., 1.),
        lambda k: _sample(ts.actor, ts.actor.params, runner.obs, k)[0], ka)
    obs, env, reward, done, info = jax.vmap(step_auto_reset, (0, 0, 0, None, None))(
        jax.random.split(ke, cfg.num_envs), runner.env_state, action, p, flow)
    # terminal_obs is the physical successor, also on nonterminal steps.
    batch = ReplayBatch(runner.obs, action, reward, info['terminal_obs'],
                        info['terminated'], info['truncated'])
    buffer = runner.buffer.add(batch)
    steps = runner.env_steps + cfg.num_envs
    ready = (steps >= cfg.warmup_steps) & (buffer.size >= cfg.batch_size)

    def update(state, rng):
        kb, kl = jax.random.split(rng)
        return _learn(state, buffer.sample(kb, cfg.batch_size), kl, cfg)

    def optimize(k):
        trained, stats = jax.lax.scan(update, ts, jax.random.split(k, cfg.updates_per_step))
        return trained, stats.mean(axis=0)

    ts, stats = jax.lax.cond(ready, optimize, lambda _: (ts, jnp.zeros(4, F)), ktrain)
    ret = runner.episode_return + reward
    n = done.sum(dtype=I)
    denom = jnp.maximum(n, 1)
    metrics = dict(env_steps=steps, updates=ts.actor.step, alpha=ts.alpha,
                   critic_loss=stats[0], actor_loss=stats[1], entropy=stats[2],
                   target_q=stats[3], reward=reward.mean(), rpm=info['thruster_rpm'].mean(),
                   completed=n, success_rate=info['goal_reached'].sum()/denom,
                   episode_return=jnp.where(done, ret, 0.).sum()/denom,
                   episode_length=jnp.where(done, runner.env_state.step_idx+1, 0).sum()/denom)
    return SACRunner(ts, env, obs, key, buffer, steps, jnp.where(done, 0., ret)), metrics


@partial(jax.jit, static_argnames=('config', 'num_steps'))
def sac_train_chunk(runner, params, flow, config=SACConfig(), num_steps=None):
    """Outer scan collects vector steps, inner scan updates from random replay."""
    length = config.chunk_size if num_steps is None else num_steps
    return jax.lax.scan(lambda r, _: _collect(r, params, flow, config),
                        runner, None, length=length)


def evaluate_sac_policy(key, params, flow, train_state, **kwargs):
    """Deterministic tanh(mean), same metrics and trace as evaluate_policy."""
    if isinstance(train_state, SACRunner):
        train_state = train_state.train_state
    if isinstance(train_state, SACTrainState):
        train_state = train_state.actor
    return evaluate_policy(key, params, flow, train_state, **kwargs)
