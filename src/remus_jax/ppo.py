"""PureJaxRL-style compiled PPO. Only checkpoint I/O and JSON conversion run on host."""
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path

from flax import linen as nn, serialization, struct
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .env import (ACTION_DIM, OBS_DIM, STEP_SECONDS, EnvState, action_to_control,
                  obs_dim, reset, step, step_auto_reset)
from .radar import default_sonar_directions
from .pid import PIDState, pid_action

F = jnp.float32
I = jnp.int32


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 256
    num_rollout_steps: int = 128
    num_epochs: int = 4
    num_minibatches: int = 8
    total_updates: int = 500
    chunk_size: int = 10
    hidden_sizes: tuple = (128, 128)
    activation: str = 'tanh'
    learning_rate: float = 3e-4
    max_grad_norm: float = .5
    gamma: float = .99
    gae_lambda: float = .95
    clip_eps: float = .2
    vf_coef: float = .5
    ent_coef: float = .003
    reward_scale: float = .02
    clip_vloss: bool = False
    min_lr_ratio: float = .05
    gru_hidden_size: int = 128
    sequence_length: int = 16

    def __post_init__(self):
        object.__setattr__(self, 'hidden_sizes', tuple(self.hidden_sizes))
        if min(self.num_envs, self.num_rollout_steps, self.num_epochs,
               self.num_minibatches, self.total_updates, self.chunk_size) < 1:
            raise ValueError('All counts must be positive')
        if self.batch_size % self.num_minibatches:
            raise ValueError('Rollout size must be divisible by num_minibatches')
        if min(self.gru_hidden_size, self.sequence_length) < 1:
            raise ValueError('Invalid recurrent dimensions')
        if self.activation not in ('tanh', 'silu'):
            raise ValueError('Choose tanh or silu')
        if self.reward_scale <= 0 or not 0. <= self.min_lr_ratio <= 1.:
            raise ValueError('Invalid reward_scale or min_lr_ratio')

    @property
    def batch_size(self):
        return self.num_envs * self.num_rollout_steps


class ActorCritic(nn.Module):
    hidden_sizes: tuple = (128, 128)
    activation: str = 'tanh'

    @nn.compact
    def __call__(self, obs):
        activation = {'tanh': nn.tanh, 'silu': nn.silu}[self.activation]

        def tower(name, outputs, gain):
            x = obs
            for i, width in enumerate(self.hidden_sizes):
                x = activation(nn.Dense(width, name=f'{name}_{i}',
                                        kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(x))
            return nn.Dense(outputs, name=name,
                            kernel_init=nn.initializers.orthogonal(gain))(x)

        mean = tower('actor', ACTION_DIM, .01)
        value = tower('critic', 1, 1.)[..., 0]
        log_std = self.param('log_std', nn.initializers.constant(-.5), (ACTION_DIM,), F)
        return mean, jnp.clip(log_std, -3., .5), value


class RecurrentActorCritic(nn.Module):
    hidden_size: int = 128
    hidden_sizes: tuple = (128, 128)
    activation: str = 'tanh'

    @nn.compact
    def __call__(self, obs, h):
        activation = {'tanh': nn.tanh, 'silu': nn.silu}[self.activation]
        x = activation(nn.Dense(self.hidden_size, name='encoder')(obs))
        h, x = nn.GRUCell(features=self.hidden_size, name='memory')(h, x)
        mean, log_std, value = ActorCritic(self.hidden_sizes, self.activation)(x)
        return mean, jnp.broadcast_to(log_std, mean.shape), value, h


def reset_hidden(h, done):
    """done[t] clears the state passed to the *next* observation."""
    return jnp.where(done[..., None], jnp.zeros_like(h), h)


def _gru_sequence(apply_fn, weights, obs, h0, done):
    """Replay a batch of contiguous sequences with truncated backpropagation."""
    def advance(h, inputs):
        x, boundary = inputs
        mean, log_std, v, h = apply_fn({'params': weights}, x, h)
        return reset_hidden(h, boundary), (mean, log_std, v)

    return jax.lax.scan(advance, h0, (obs, done))


def squashed_log_prob(mean, log_std, latent):
    """Density of tanh(latent). Store the latent so no inverse tanh is needed."""
    z = (latent-mean)*jnp.exp(-log_std)
    normal = -.5*(z*z + math.log(2*math.pi)) - log_std
    log_det = 2*(math.log(2.) - latent - jax.nn.softplus(-2*latent))
    return (normal-log_det).sum(axis=-1)


def sample_action(key, mean, log_std):
    latent = mean + jnp.exp(log_std)*jax.random.normal(key, mean.shape, dtype=F)
    return jnp.tanh(latent), latent, squashed_log_prob(mean, log_std, latent)


@struct.dataclass
class RunningMeanStd:
    mean: jax.Array
    var: jax.Array
    count: jax.Array

    @classmethod
    def create(cls, dim=OBS_DIM):
        return cls(jnp.zeros(dim, F), jnp.ones(dim, F), F(1e-4))

    def update(self, batch):
        x = batch.reshape((-1, self.mean.shape[0]))
        n = F(x.shape[0])
        count = self.count + n
        delta = x.mean(axis=0) - self.mean
        mean = self.mean + delta*(n/count)
        m2 = self.var*self.count + x.var(axis=0)*n + delta**2*self.count*(n/count)
        return RunningMeanStd(mean, jnp.maximum(m2/count, 0.), count)

    def normalize(self, obs):
        return jnp.clip((obs-self.mean)*jax.lax.rsqrt(self.var+1e-6), -10., 10.)


class PPOTrainState(TrainState):
    rms: RunningMeanStd


class GRUTrainState(PPOTrainState):
    hidden_size: int = struct.field(pytree_node=False)


@struct.dataclass
class Runner:
    train_state: PPOTrainState
    env_state: EnvState
    obs: jax.Array
    key: jax.Array
    episode_return: jax.Array
    update_idx: jax.Array
    h: jax.Array = None


@struct.dataclass
class Transition:
    obs: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    terminal_value: jax.Array
    completed_return: jax.Array
    completed_length: jax.Array
    success: jax.Array
    rpm: jax.Array
    h: jax.Array = None


def _schedule(cfg):
    return optax.linear_schedule(cfg.learning_rate, cfg.learning_rate * cfg.min_lr_ratio,
                                 cfg.total_updates * cfg.num_epochs * cfg.num_minibatches)


@partial(jax.jit, static_argnames=('config',))
def init_runner(key, params, flow, config=PPOConfig()):
    return _init_runner(key, params, flow, config, False)


@partial(jax.jit, static_argnames=('config',))
def init_gru_runner(key, params, flow, config=PPOConfig()):
    return _init_runner(key, params, flow, config, True)


def _init_runner(key, params, flow, config, recurrent):
    rng, network_key, env_key = jax.random.split(key, 3)
    dim = obs_dim(params)
    dummy = jnp.zeros((1, dim), F)
    if recurrent:
        model = RecurrentActorCritic(config.gru_hidden_size, config.hidden_sizes, config.activation)
        h = jnp.zeros((config.num_envs, config.gru_hidden_size), F)
        weights = model.init(network_key, dummy, h[:1])['params']
        state_cls, extra = GRUTrainState, dict(hidden_size=config.gru_hidden_size)
    else:
        model = ActorCritic(config.hidden_sizes, config.activation)
        h = None
        weights = model.init(network_key, dummy)['params']
        state_cls, extra = PPOTrainState, {}
    tx = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                     optax.adam(_schedule(config), eps=1e-5))
    ts = state_cls.create(apply_fn=model.apply, params=weights, tx=tx,
                          rms=RunningMeanStd.create(dim), **extra).replace(step=I(0))
    obs, states = jax.vmap(reset, (0, None, None))(
        jax.random.split(env_key, config.num_envs), params, flow)
    return Runner(ts, states, obs, rng, jnp.zeros(config.num_envs, F), I(0), h)


def compute_gae(rewards, values, last_value, terminated, truncated, terminal_values,
                gamma=.99, gae_lambda=.95):
    """Time-major GAE. At a timeout use V(pre-reset obs) and cut the trace."""
    def backward(carry, inputs):
        gae, next_v = carry
        reward, v, term, trunc, terminal_v = inputs
        bootstrap = jnp.where(term, 0., jnp.where(trunc, terminal_v, next_v))
        delta = reward + gamma*bootstrap - v
        gae = delta + gamma*gae_lambda*jnp.where(term | trunc, 0., gae)
        return (gae, v), gae

    _, advantages = jax.lax.scan(backward, (jnp.zeros_like(last_value), last_value),
                                 (rewards, values, terminated, truncated, terminal_values),
                                 reverse=True)
    return advantages, values + advantages


def _rollout(runner, p, flow, cfg):
    ts = runner.train_state

    def policy(obs, h):
        inputs = ts.rms.normalize(obs)
        if h is not None:
            return ts.apply_fn({'params': ts.params}, inputs, h)
        return (*ts.apply_fn({'params': ts.params}, inputs), None)

    def sample(carry, _):
        state, obs, key, ret, h = carry
        key, ka, ke = jax.random.split(key, 3)
        mean, log_std, value, next_h = policy(obs, h)
        action, latent, logp = sample_action(ka, mean, log_std)
        obs2, state2, reward, done, info = jax.vmap(
            step_auto_reset, (0, 0, 0, None, None))(
                jax.random.split(ke, cfg.num_envs), state, action, p, flow)
        # Skip the extra critic pass on timesteps without time-limit truncations.
        terminal_v = jax.lax.cond(jnp.any(info['truncated']),
                                  lambda x: policy(x, next_h)[2], lambda _: jnp.zeros_like(value),
                                  info['terminal_obs'])
        ret = ret + reward
        transition = Transition(obs, latent, logp, value, reward, info['terminated'],
                                info['truncated'], terminal_v, jnp.where(done, ret, 0.),
                                jnp.where(done, state.step_idx+1, 0), info['goal_reached'],
                                info['thruster_rpm'], h)
        # Bootstrap a timeout with its own memory, then clear before auto-reset.
        if next_h is not None:
            next_h = reset_hidden(next_h, done)
        return (state2, obs2, key, jnp.where(done, 0., ret), next_h), transition

    initial = (runner.env_state, runner.obs, runner.key, runner.episode_return, runner.h)
    (state, obs, key, ret, h), tr = jax.lax.scan(sample, initial, None,
                                                 length=cfg.num_rollout_steps)
    scaled_rewards = tr.reward * F(cfg.reward_scale)
    advantages, targets = compute_gae(scaled_rewards, tr.value, policy(obs, h)[2], tr.terminated,
                                       tr.truncated, tr.terminal_value, cfg.gamma, cfg.gae_lambda)
    return runner.replace(env_state=state, obs=obs, key=key, episode_return=ret, h=h), tr, advantages, targets


def _optimize(ts, key, batch, cfg):
    def minibatch(carry, data):
        state, rng = carry
        rng, entropy_key = jax.random.split(rng)
        recurrent = isinstance(state, GRUTrainState)
        if recurrent:
            # Shuffle sequence IDs only. Restore time-major order for the GRU.
            h0 = data[-1]
            obs, latent, old_logp, old_v, adv, target, done = (
                x.swapaxes(0, 1) for x in data[:-1])
        else:
            obs, latent, old_logp, old_v, adv, target = data

        def loss_fn(weights):
            if recurrent:
                _, (mean, log_std, v) = _gru_sequence(state.apply_fn, weights, obs, h0, done)
            else:
                mean, log_std, v = state.apply_fn({'params': weights}, obs)
            logp = squashed_log_prob(mean, log_std, latent)
            log_ratio = jnp.clip(logp-old_logp, -20., 20.)
            ratio = jnp.exp(log_ratio)
            clipped = jnp.clip(ratio, 1-cfg.clip_eps, 1+cfg.clip_eps)
            actor = -jnp.minimum(ratio*adv, clipped*adv).mean()
            if cfg.clip_vloss:
                v_clip = old_v + jnp.clip(v-old_v, -cfg.clip_eps, cfg.clip_eps)
                critic = .5*jnp.maximum((v-target)**2, (v_clip-target)**2).mean()
            else:
                critic = .5*((v-target)**2).mean()
            # Reparameterized entropy estimate of the *squashed* policy.
            entropy = -sample_action(entropy_key, mean, log_std)[2].mean()
            loss = actor + cfg.vf_coef*critic - cfg.ent_coef*entropy
            return loss, dict(loss=loss, policy_loss=actor, value_loss=critic,
                              entropy=entropy, approx_kl=(ratio-1-log_ratio).mean(),
                              clip_fraction=(jnp.abs(ratio-1) > cfg.clip_eps).astype(F).mean())

        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        return (state.apply_gradients(grads=grads), rng), metrics

    def epoch(carry, _):
        state, rng = carry
        rng, kp = jax.random.split(rng)
        indices = jax.random.permutation(kp, batch[0].shape[0]).reshape(cfg.num_minibatches, -1)
        batches = jax.tree.map(lambda x: x[indices], batch)
        return jax.lax.scan(minibatch, (state, rng), batches)

    (ts, key), stats = jax.lax.scan(epoch, (ts, key), None, length=cfg.num_epochs)
    return ts, key, jax.tree.map(jnp.mean, stats)


def _sequence_batch(batch, tr, cfg):
    # Short smoke rollouts may be smaller than the preferred chunk size.
    length = min(cfg.sequence_length, cfg.num_rollout_steps)
    while cfg.num_rollout_steps % length or cfg.batch_size % (length*cfg.num_minibatches):
        length -= 1

    def chunks(x):
        # [time, env, ...] -> [env * chunks_per_env, length, ...]
        return x.swapaxes(0, 1).reshape((-1, length) + x.shape[2:])

    sequences = jax.tree.map(chunks, (*batch, tr.terminated | tr.truncated))
    return (*sequences, chunks(tr.h)[:, 0])


def _update(runner, p, flow, cfg):
    runner, tr, adv, target = _rollout(runner, p, flow, cfg)
    ts = runner.train_state
    adv = (adv-adv.mean())*jax.lax.rsqrt(adv.var()+1e-8)
    # Freeze the same normalization statistics through collection and every epoch.
    batch = (ts.rms.normalize(tr.obs), tr.latent, tr.log_prob, tr.value, adv, target)
    if tr.h is None:
        flat = jax.tree.map(lambda x: x.reshape((cfg.batch_size,)+x.shape[2:]), batch)
    else:
        flat = _sequence_batch(batch, tr, cfg)
    trained, rng, metrics = _optimize(ts, runner.key, flat, cfg)
    trained = trained.replace(rms=ts.rms.update(tr.obs))
    n = (tr.terminated | tr.truncated).sum(dtype=I)
    denom = jnp.maximum(n, 1).astype(F)
    metrics = dict(metrics, update=runner.update_idx+1, learning_rate=_schedule(cfg)(ts.step),
                   reward=tr.reward.mean(), rpm=tr.rpm.mean(), completed=n,
                   episode_return=tr.completed_return.sum()/denom,
                   episode_length=tr.completed_length.sum().astype(F)/denom,
                   success_rate=tr.success.sum().astype(F)/denom)
    return runner.replace(train_state=trained, key=rng, update_idx=runner.update_idx+1), metrics


@partial(jax.jit, static_argnames=('config', 'num_updates'))
def train_chunk(runner, params, flow, config=PPOConfig(), num_updates=None):
    """Run consecutive updates on device. Only scalar series accompany the carry."""
    length = config.chunk_size if num_updates is None else num_updates
    return jax.lax.scan(lambda r, _: _update(r, params, flow, config),
                        runner, None, length=length)


def train_gru_chunk(runner, params, flow, config=PPOConfig(), num_updates=None):
    if runner.h is None:
        raise ValueError('Use init_gru_runner for recurrent training')
    return train_chunk(runner, params, flow, config, num_updates)


def train_ppo(key, params, flow, config=PPOConfig()):
    """Host convenience wrapper. The final partial chunk never overtrains."""
    runner = init_runner(key, params, flow, config)
    history = []
    for i in range(0, config.total_updates, config.chunk_size):
        n = min(config.chunk_size, config.total_updates-i)
        runner, metrics = train_chunk(runner, params, flow, config, n)
        history.append(jax.device_get(metrics))
    return runner, jax.tree.map(lambda *xs: np.concatenate(xs), *history)


_REASONS = ('goal', 'out_of_bounds', 'collision', 'attitude', 'timeout')


@partial(jax.jit, static_argnames=('num_episodes',))
def make_evaluation_batch(key, params, flow, num_episodes=128):
    """Sample once for paired comparisons without replaying PRNG keys."""
    return jax.vmap(reset, (0, None, None))(
        jax.random.split(key, num_episodes), params, flow)


@partial(jax.jit, static_argnames=('num_episodes', 'horizon', 'trajectory_index', 'random_policy'))
def _evaluate(key, params, flow, train_state, rpm, num_episodes, horizon, trajectory_index,
              initial_batch, random_policy=False):
    obs, state = initial_batch
    recurrent = isinstance(train_state, GRUTrainState)
    h = jnp.zeros((num_episodes, train_state.hidden_size), F) if recurrent else None
    pid = PIDState(jnp.zeros((num_episodes, 3), F))
    totals = jnp.zeros((num_episodes, 6), F)
    reasons = jnp.zeros(num_episodes, I)
    idx = trajectory_index

    def advance(carry, _):
        state, obs, pid, rng, h, totals, reasons = carry
        rng, ka, ks = jax.random.split(rng, 3)
        if random_policy:
            action = jax.random.uniform(ka, (num_episodes, ACTION_DIM), F, -1., 1.)
        elif train_state is None:
            action, pid = jax.vmap(pid_action, (0, 0, None, None))(state, pid, params, rpm)
        else:
            weights = {'params': train_state.params}
            if recurrent:
                mean, _, _, h = train_state.apply_fn(weights, train_state.rms.normalize(obs), h)
            elif hasattr(train_state, 'rms'):
                mean, _, _ = train_state.apply_fn(weights, train_state.rms.normalize(obs))
            else:  # SAC uses raw bounded observations.
                mean, _ = train_state.apply_fn(weights, obs)
            action = jnp.tanh(mean)
        obs2, s, reward, done, info = jax.vmap(step, (0, 0, 0, None, None))(
            jax.random.split(ks, num_episodes), state, action, params, flow)
        active = reasons == 0
        increments = jnp.stack((reward, jnp.ones_like(reward), info['thruster_rpm'],
                                info['thruster_sq'], info['step_distance'],
                                info['current_assist']), axis=-1)
        totals = totals + jnp.where(active[:, None], increments, 0.)
        reasons = jnp.where(active & done, info['reason'], reasons)
        if recurrent:
            h = reset_hidden(h, done | ~active)
        trace = None
        if idx is not None:
            trace = dict(valid=active[idx], step=s.step_idx[idx], eta=s.eta[idx], nu=s.nu[idx],
                         state_dot=s.state_dot[idx], current_ned=s.current_ned[idx],
                         nu_c=s.nu_c[idx], goal=s.goal[idx], action=action[idx],
                         control=action_to_control(action[idx], params), u_actual=s.u_actual[idx],
                         reward=reward[idx], done=done[idx], reason=info['reason'][idx],
                         delta_d=s.delta_d[idx], step_distance=info['step_distance'][idx],
                         current_assist=info['current_assist'][idx],
                         reward_terms=jax.tree.map(lambda x: x[idx], info['reward_terms']))
            trace['sonar_dists'] = info['sonar_dists'][idx]
            if params.strict_docking:
                trace['dock_speed_ok'] = info['dock_speed_ok'][idx]
                trace['dock_heading_ok'] = info['dock_heading_ok'][idx]
        return (s, obs2, pid, rng, h, totals, reasons), trace

    initial = (state, obs, pid, key, h, totals, reasons)
    (*_, totals, reasons), trace = jax.lax.scan(advance, initial, None, length=horizon)
    ret, length, rpm_sum, energy, distance, assist = totals.T
    metrics = dict(success_rate=(reasons == 1).astype(F).mean(), mean_return=ret.mean(),
                   mean_length=length.mean(), mean_total_rpm=rpm_sum.mean(),
                   mean_total_rpm_sq=energy.mean(), mean_distance=distance.mean(),
                   mean_speed=(distance/jnp.maximum(length*STEP_SECONDS, 1e-6)).mean(),
                   mean_current_assist=(assist/jnp.maximum(length, 1)).mean(),
                   unfinished=(reasons == 0).astype(F).mean(),
                   termination={name: (reasons == i).astype(F).mean()
                                for i, name in enumerate(_REASONS, 1)})
    if idx is not None:
        trace = dict(initial=jax.tree.map(lambda x: x[idx], state), steps=trace,
                     obstacles=params.obstacles_xyr, sonar_enabled=jnp.asarray(params.use_sonar),
                     sonar_max_range=F(params.sonar_max_range), tol=F(params.tol),
                     safety_radius=F(params.safety_radius))
    return metrics, trace


def evaluate_policy(key, params, flow, train_state=None, *, rpm=450.,
                    num_episodes=128, trajectory_index=0, horizon=None, initial_batch=None,
                    random_policy=False):
    """Batched deterministic PPO, PID, or random policy. A trace has a valid mask after termination."""
    if num_episodes < 1 or (trajectory_index is not None and not 0 <= trajectory_index < num_episodes):
        raise ValueError('Invalid episode count or replay index')
    if horizon is None:
        horizon = int(params.max_steps)
    if initial_batch is None:
        key, kr = jax.random.split(key)
        initial_batch = make_evaluation_batch(kr, params, flow, num_episodes)
    if initial_batch[0].shape != (num_episodes, obs_dim(params)) or horizon < 1:
        raise ValueError('Invalid evaluation batch or horizon')
    return _evaluate(key, params, flow, train_state, F(rpm), num_episodes,
                     horizon, trajectory_index, initial_batch, random_policy)


def evaluate_gru_policy(key, params, flow, train_state, **kwargs):
    if isinstance(train_state, Runner):
        train_state = train_state.train_state
    if not isinstance(train_state, GRUTrainState):
        raise ValueError('Expected a recurrent PPO train state')
    return evaluate_policy(key, params, flow, train_state, **kwargs)


def save_checkpoint(path, train_state):
    """Persist network, optimizer and observation moments, without executable objects."""
    Path(path).write_bytes(serialization.to_bytes(jax.device_get(train_state)))


def load_checkpoint(path, template):
    return jax.device_put(serialization.from_bytes(template, Path(path).read_bytes()))


def evaluation_json(result):
    """Convert one completed evaluation, discarding all padding after first done."""
    metrics, trace = jax.device_get(result)
    data = {'metrics': jax.tree.map(lambda x: np.asarray(x).tolist(), metrics)}
    if trace is not None:
        valid = trace['steps']['valid']
        data['initial'] = jax.tree.map(lambda x: np.asarray(x).tolist(),
                                       serialization.to_state_dict(trace['initial']))
        steps = dict(trace['steps'])
        slots = np.asarray(trace.get('obstacles', np.empty((0, 3))))
        active = slots[slots[:, 2] > 0]
        if trace.get('sonar_enabled', False) or len(active) > 1:
            data.update(obstacles=active.tolist(), sonar_max_range=float(trace['sonar_max_range']),
                        sonar_enabled=bool(trace['sonar_enabled']), tol=float(trace['tol']),
                        safety_radius=float(trace['safety_radius']),
                        sonar_directions=np.asarray(default_sonar_directions()).tolist())
        else:
            steps.pop('sonar_dists', None)
        data['trajectory'] = jax.tree.map(lambda x: np.asarray(x)[valid].tolist(), steps)
    return data
