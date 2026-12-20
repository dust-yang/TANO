"""Uni-RL model, continuous state, reward and rollout implementation."""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend

# Uni-RL gradient matching differentiates policy gradients. Math attention
# supports the required second-order derivatives on CPU and CUDA.
torch.backends.mha.set_fastpath_enabled(False)

from dataset import compute_device, MAX_LAG, WINDOW, N_CANDIDATES
DEVICE = compute_device()

from torch.nn import functional as F
from scipy.special import ndtr, ndtri

H = 6
GAMMA = 0.95
A = np.arange(N_CANDIDATES)
ALPHA = 0.005
cent = np.arange(N_CANDIDATES, dtype=np.float32)
lo = np.maximum(0, cent - 0.5)
hi = np.minimum(MAX_LAG, cent + 0.5)
SIG = 0.18
_legendre_nodes, _legendre_weights = np.polynomial.legendre.leggauss(5)
nodes = (lo[:, None] + hi[:, None]) / 2 + (hi - lo)[:, None] * _legendre_nodes / 2
weights = (hi - lo)[:, None] * _legendre_weights / 2
N = torch.tensor(nodes, dtype=torch.float32, device=DEVICE)
W = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
C = torch.tensor(cent, device=DEVICE)
L = torch.tensor(lo, device=DEVICE)
U = torch.tensor(hi, device=DEVICE)

# Reward coefficients calibrated on the held-out DL reference windows.
PATH_COEFFICIENTS = (2.058996079775591, 3.0551381590806614)
EXPLORATION_RATE = 0.1
HISTORY = 3
TOKEN_DIM = 66 + N_CANDIDATES  # action, presence, 40 I/O summaries, 24 relation features, candidate probabilities
CONTEXT_DIM = 243  # decision context with zero padding


def batch(rows):
    return [np.stack(values) for values in zip(*rows)]


def sample(buffer, rng, count):
    return [buffer[index] for index in rng.integers(len(buffer), size=count)]


def interp_np(values, action):
    action = float(np.clip(action, 0, MAX_LAG))
    index = min(int(action), MAX_LAG-1)
    weight = action - index
    return (1 - weight) * values[index] + weight * values[index + 1]


def interp(values, actions):
    actions = actions.clamp(0, MAX_LAG)
    index = actions.floor().long().clamp(max=MAX_LAG-1)
    weight = (actions - index).unsqueeze(-1)
    index = index.unsqueeze(-1).expand(-1, -1, values.shape[-1])
    return values.gather(1, index) * (1 - weight) + values.gather(1, index + 1) * weight


def state(record, index, history, rem=0):
    count = len(record['sc'])
    index = min(index, count - 1)
    base_delay = int(record['sc'][index].argmax())
    base = np.array([base_delay / MAX_LAG, rem / H], dtype='f')
    hist = np.zeros((HISTORY, TOKEN_DIM), 'f')
    n = min(len(history), HISTORY, index)
    if n:
        hist[-n:, 0] = np.asarray(history[-n:]) / MAX_LAG
        hist[-n:, 1] = 1
        hist[-n:, 2:] = record['history_features'][index-n:index]
    context = np.r_[base, hist.ravel()].astype('f')
    features = np.c_[
        record['sc'][index] - record['sc'][index].max(),
        record['em'][index], record['raw'][index], (A - base_delay) / MAX_LAG,
    ].astype('f')
    return context, features


def base_rewards(record, index):
    values = record["local"][index].copy()
    anchor = record["anchors"][index]
    if anchor >= 0:
        values -= 0.25 * 0.15
        values[anchor] += 0.25 * (0.375 + 0.15)
    weights = np.asarray((float(record['omega'][index]) * float(record['beta1'][index]),
                          float(record['omega2'][index]) * float(record['beta2'][index]))) * np.asarray(PATH_COEFFICIENTS)
    return np.r_[values, weights].astype('f')


def reward(record, index, history, action):
    values = base_rewards(record, index)
    result = float(interp_np(values[:N_CANDIDATES], action))
    if history:
        result -= values[-2] * ((action - history[-1]) / MAX_LAG) ** 2
    if len(history) > 1:
        result -= values[-1] * ((action - 2.0 * history[-1] + history[-2]) / (2*MAX_LAG)) ** 2
    return result


def immediate(context, reward_vector, actions):
    hist = context[:, 2:].reshape(-1, HISTORY, TOKEN_DIM)
    previous = hist[:, -1, 0:1] * MAX_LAG
    previous_previous = hist[:, -2, 0:1] * MAX_LAG
    return interp(reward_vector[:, :N_CANDIDATES, None], actions).squeeze(-1) - reward_vector[:, N_CANDIDATES:N_CANDIDATES+1] * ((actions - previous).abs() / MAX_LAG) ** 2 * hist[:, -1, 1:2] - reward_vector[:, N_CANDIDATES+1:N_CANDIDATES+2] * ((actions - 2 * previous + previous_previous).abs() / (2*MAX_LAG)) ** 2 * hist[:, -2, 1:2]


class HistoryEncoder(nn.Module):
    """One short-sequence encoder; the current candidate features bypass it."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(TOKEN_DIM, 32)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True),
            num_layers=1, enable_nested_tensor=False)
        pos = torch.arange(HISTORY, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, 32, 2) * (-np.log(10000.) / 32))
        pe = torch.zeros(HISTORY, 32)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer('position', pe)

    def forward(self, context):
        tokens = context[:, 2:].reshape(-1, HISTORY, TOKEN_DIM)
        valid = tokens[:, :, 1] > 0
        pad = ~valid
        # Empty histories have an exactly zero readout; avoid all-masked attention.
        safe_pad = pad.clone()
        safe_pad[:, -1] &= valid.any(1)
        with sdpa_kernel(SDPBackend.MATH):
            encoded = self.encoder(self.project(tokens) + self.position,
                                   src_key_padding_mask=safe_pad)
        return (encoded * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def neural_context(context, encoder):
    # Preserve the decision network width and active feature positions.
    base = F.pad(context[:, :2], (1, 3))
    return F.pad(torch.cat((base, encoder(context)), 1), (0, CONTEXT_DIM - 38))


class CandidateNet(nn.Module):
    def __init__(self, context_dim, zero=False, feature_dim=46):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_dim, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32 + feature_dim, 48), nn.ReLU(), nn.Linear(48, 1))
        if zero:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, context, features):
        hidden = self.context(context)[:, None, :].expand(-1, N_CANDIDATES, -1)
        return self.head(torch.cat([hidden, features], -1)).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, context_dim, feature_dim):
        super().__init__()
        self.mass = CandidateNet(context_dim, True, feature_dim)
        self.shift = CandidateNet(context_dim, True, feature_dim)

    def params(self, context, features, temperature):
        context = neural_context(context, self.temporal)
        mass, shift = self.mass(context, features), self.shift(context, features)
        return features[:, :, 0] / temperature + mass / 0.05, 0.25 * shift.tanh()

    def logprob(self, context, features, temperature):
        logits, shift = self.params(context, features, temperature)
        conditional = -(N[None] - C[None, :, None] - shift[:, :, None]).square() / (2 * SIG**2) + W.log()[None]
        return logits.log_softmax(1)[:, :, None] + conditional.log_softmax(2)

    @torch.no_grad()
    def actions(self, context, features, temperature, rng=None, explore=None, return_dist=False):
        context = torch.as_tensor(context, device=next(self.parameters()).device)
        features = torch.as_tensor(features, device=next(self.parameters()).device)
        logits, shift = self.params(context, features, temperature)
        probability = logits.softmax(1).detach().cpu().numpy()
        shift = shift.detach().cpu().numpy()
        selected = probability.argmax(1)
        if rng is not None:
            for index in range(len(probability)):
                mixture = probability[index] if explore is None else (
                    (1 - explore[index][0]) * probability[index] + explore[index][0] * explore[index][1]
                )
                selected[index] = rng.choice(N_CANDIDATES, p=mixture / mixture.sum())
        mean = cent[selected] + shift[np.arange(len(probability)), selected]
        if rng is None:
            action = np.clip(mean, lo[selected], hi[selected])
            action = np.minimum(action, hi[selected] - 1e-6 * (selected < MAX_LAG))
        else:
            lower = ndtr((lo[selected] - mean) / SIG)
            upper = ndtr((hi[selected] - mean) / SIG)
            action = mean + SIG * ndtri(np.clip(lower + rng.random(len(mean)) * (upper - lower), 1e-10, 1 - 1e-10))
            action = np.clip(action, lo[selected], hi[selected])
        action = action.astype('f')
        return (action, probability, shift) if return_dist else action


class Critic(nn.Module):
    def __init__(self, context_dim, feature_dim):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_dim + N_CANDIDATES, 48), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(48 + feature_dim + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, context, features, actions):
        state_input = torch.cat([context, features[:, :, 0]], -1)
        hidden = self.context(state_input)[:, None, :].expand(-1, actions.shape[1], -1)
        return self.head(torch.cat([hidden, interp(features, actions), actions[..., None] / MAX_LAG], -1)).squeeze(-1)


class Value(nn.Module):
    def __init__(self, context_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(context_dim + N_CANDIDATES + 2, 64), nn.ReLU(), nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, features, reward_vector):
        return 0.05 * self.net(torch.cat((context, features[:, :, 0], reward_vector[:, -2:]), 1)).squeeze(-1)


class Weight(nn.Module):
    def __init__(self, context_dim, feature_dim):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_dim, 32), nn.ReLU())
        self.net = nn.Sequential(nn.Linear(32 + feature_dim + 2, 48), nn.ReLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, features, actions, advantage):
        hidden = self.context(context)[:, None].expand(-1, actions.shape[1], -1)
        value = self.net(torch.cat((hidden, interp(features, actions), actions[..., None] / MAX_LAG, (advantage[..., None] / ALPHA).clamp(-20, 20)), 2)).squeeze(-1)
        return (1 + value).clamp(0.05, 20)


def gradient_norm(parameters):
    squared = [parameter.grad.detach().square().sum()
               for parameter in parameters if parameter.grad is not None]
    if not squared:
        return torch.zeros((), device=DEVICE)
    return torch.stack(squared).sum().sqrt()


class UniAgent:
    def __init__(self, context_dim, feature_dim, temperature):
        context_dim = CONTEXT_DIM
        self.a = Actor(context_dim, feature_dim).to(DEVICE)
        self.ref = copy.deepcopy(self.a).to(DEVICE)
        self.q = nn.ModuleList([
            Critic(context_dim, feature_dim),
            Critic(context_dim, feature_dim),
        ]).to(DEVICE)
        for critic in self.q:
            nn.init.zeros_(critic.head[-1].weight)
            nn.init.zeros_(critic.head[-1].bias)
        self.qt = copy.deepcopy(self.q).to(DEVICE)
        self.v = Value(context_dim).to(DEVICE)
        self.w = Weight(context_dim, feature_dim).to(DEVICE)
        self.t, self.u = temperature, 0
        self.oq = torch.optim.Adam(self.q.parameters(), lr=0.001)
        self.ov = torch.optim.Adam(self.v.parameters(), lr=0.001)
        self.oa = torch.optim.Adam(self.a.parameters(), lr=0.0005)
        self.ow = torch.optim.Adam(self.w.parameters(), lr=0.003)
        # One online encoder is shared by actor and critics, with one optimizer.
        self.a.temporal = HistoryEncoder().to(DEVICE)
        self.ref.temporal = copy.deepcopy(self.a.temporal)
        self.q.append(self.a.temporal)
        self.qt.append(copy.deepcopy(self.a.temporal))
        self.ot = torch.optim.Adam(self.a.temporal.parameters(), lr=0.0005)
        self.diag = []

    def qval(self, critics, context, features, reward_vector, actions):
        encoded = neural_context(context, critics[2])
        continuation = torch.minimum(
            *(critic(encoded, features, actions) for critic in critics[:2])
        )
        return immediate(context, reward_vector, actions) + continuation

    def update(self, rows, replay_extra):
        context, features, action, next_context, next_features, next_reward, done, reward_vector = (
            torch.as_tensor(value, device=DEVICE) for value in batch(rows)
        )
        self.u += 1
        action_grid = N.flatten()
        all_actions = action_grid[None].expand(len(context), -1)
        with torch.no_grad():
            prior_log_prob = self.ref.logprob(context, features, self.t).flatten(1)
            prior = prior_log_prob.exp()
            target_q = self.qval(
                self.qt, context, features, reward_vector, all_actions
            )
            encoded = neural_context(context, self.a.temporal)
        value = self.v(encoded, features, reward_vector)
        advantage = (target_q - value[:, None]) / ALPHA
        value_loss = (
            value + ALPHA * (prior * (1 + advantage / 2).clamp_min(0).square()).sum(1)
        ).mean()
        self.ov.zero_grad()
        value_loss.backward()
        self.ov.step()

        # Both batches are sampled from the ordinary replay buffer.
        extra_context, extra_features, extra_action, extra_next_context, extra_next_features, extra_next_reward, extra_done, extra_reward_vector = (
            torch.as_tensor(value, device=DEVICE) for value in batch(replay_extra)
        )
        with torch.no_grad():
            next_encoded, extra_next_encoded = neural_context(
                torch.cat((next_context, extra_next_context)), self.a.temporal
            ).split((len(context), len(extra_context)))
            td = (1 - done) * GAMMA * self.v(next_encoded, next_features, next_reward)
            extra_td = (
                (1 - extra_done) * GAMMA
                * self.v(extra_next_encoded, extra_next_features, extra_next_reward)
            )
        encoded, extra_encoded = neural_context(
            torch.cat((context, extra_context)), self.a.temporal
        ).split((len(context), len(extra_context)))
        critic_loss = sum(
            F.mse_loss(critic(encoded, features, action[:, None]).squeeze(1), td)
            + 0.5 * F.mse_loss(
                critic(extra_encoded, extra_features, extra_action[:, None]).squeeze(1),
                extra_td,
            )
            for critic in self.q[:2]
        )
        self.oq.zero_grad()
        self.ot.zero_grad()
        critic_loss.backward()
        critic_temporal_grad = gradient_norm(self.a.temporal.parameters())
        self.oq.step()
        self.ot.step()

        if self.u % 2 == 0:
            with torch.no_grad():
                q_value = self.qval(self.q, context, features, reward_vector, all_actions)
                encoded = neural_context(context, self.a.temporal)
                adv = q_value - self.v(encoded, features, reward_vector)[:, None]
            log_prob = self.a.logprob(context, features, self.t).flatten(1)
            parameters = tuple(self.a.parameters())
            policy_grad = torch.autograd.grad(
                -(log_prob.exp() * q_value / ALPHA).sum(1).mean(),
                parameters, retain_graph=True,
            )
            policy_grad = [gradient.detach() for gradient in policy_grad]
            weight = self.w(encoded, features, all_actions, adv)
            bc = -(prior * weight * log_prob).sum(1).mean()
            behavior_grad = torch.autograd.grad(
                bc, parameters, create_graph=True, retain_graph=True
            )
            norm = sum(gradient.square().sum() for gradient in policy_grad).clamp_min(1e-8)
            projection = sum(
                (left - right).square().sum()
                for left, right in zip(policy_grad, behavior_grad)
            ) / norm
            self.ow.zero_grad()
            projection.backward()
            torch.nn.utils.clip_grad_norm_(
                self.w.parameters(), 10
            )
            self.ow.step()
            with torch.no_grad():
                weight = self.w(encoded, features, all_actions, adv)
                cosine = sum(
                    (left * right.detach()).sum()
                    for left, right in zip(policy_grad, behavior_grad)
                ) / (
                    norm.sqrt()
                    * sum(right.detach().square().sum() for right in behavior_grad)
                    .clamp_min(1e-12).sqrt()
                )
            self.diag.append(dict(
                u=self.u, projection=projection.detach(), cos=cosine.detach(),
                w_min=weight.min().detach(), w_max=weight.max().detach(),
            ))
            log_prob = self.a.logprob(context, features, self.t).flatten(1)
            old_log_prob = prior.clamp_min(1e-30).log()
            actor_loss = (
                -(prior * weight * log_prob).sum(1).mean()
                + 0.1 * (prior * (old_log_prob - log_prob)).sum(1).mean()
            )

            self.oa.zero_grad()
            self.ot.zero_grad()
            actor_loss.backward()
            actor_temporal_grad = gradient_norm(self.a.temporal.parameters())
            self.diag[-1].update(
                actor_temporal_grad=actor_temporal_grad,
                critic_temporal_grad=critic_temporal_grad,
            )
            self.oa.step()
            self.ot.step()
            with torch.no_grad():
                for parameter, target in zip(self.a.parameters(), self.ref.parameters()):
                    target.lerp_(parameter, 0.02)
        with torch.no_grad():
            for parameter, target in zip(self.q.parameters(), self.qt.parameters()):
                target.lerp_(parameter, 0.01)
        if not torch.isfinite(critic_loss) or not torch.isfinite(value_loss):
            raise FloatingPointError("Non-finite Uni-RL loss")
        return critic_loss.detach(), value_loss.detach()


def rollout(records, agent, rng=None):
    histories = [[] for _ in records]
    probabilities, shifts = [[] for _ in records], [[] for _ in records]
    counts = [len(r['sc']) for r in records]
    total_reward = 0.0
    for index in range(max(counts)):
        active = [i for i,n in enumerate(counts) if index<n]
        contexts, features_batch = batch([state(records[i], index, histories[i], rem=min(H-index%H,counts[i]-index)) for i in active])
        actions, probs, offsets = agent.a.actions(contexts, features_batch, agent.t, rng, [(EXPLORATION_RATE, records[i]['explore'][index]) for i in active] if rng is not None else None, True)
        for row,i in enumerate(active):
            action=float(actions[row]);total_reward+=reward(records[i],index,histories[i],action)
            histories[i].append(action);probabilities[i].append(probs[row]);shifts[i].append(offsets[row])
    return ([np.asarray(v,'f') for v in histories], [np.asarray(v,'f') for v in probabilities], [np.asarray(v,'f') for v in shifts], total_reward/sum(counts))


def collect(records, agent, rng, buffer):
    histories = [[] for _ in records]
    counts = [len(r['sc']) for r in records]
    for index in range(max(counts)):
        active=[i for i,n in enumerate(counts) if index<n]
        remaining=[min(H-index%H,counts[i]-index) for i in active]
        contexts, features_batch = batch([state(records[i], index, histories[i], rem=rem) for i,rem in zip(active,remaining)])
        actions=agent.a.actions(contexts,features_batch,agent.t,rng,[(EXPLORATION_RATE,records[i]['explore'][index]) for i in active])
        for row,i in enumerate(active):
            record=records[i];history=histories[i];action=actions[row];rem=remaining[row]
            history.append(float(action))
            next_context,next_features=state(record,index+1,history,rem=rem-1)
            next_index=min(index+1,counts[i]-1)
            buffer.append((contexts[row],features_batch[row],np.float32(action),next_context,next_features,base_rewards(record,next_index),np.float32(rem==1),base_rewards(record,index)))


def features(record):
    xy = np.stack([record.x[MAX_LAG:MAX_LAG + WINDOW * record.count], record.y[MAX_LAG:MAX_LAG + WINDOW * record.count]], -1).reshape(record.count, 10, WINDOW//10, 2)
    return np.concatenate([xy.mean(2).reshape(record.count, -1), xy.std(2).reshape(record.count, -1)], 1)


