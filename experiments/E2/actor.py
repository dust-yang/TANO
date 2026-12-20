import copy
import torch
import torch.nn as nn
import unirl as rl

class OrdinaryActor(rl.Actor):
    """MLP actor over the flattened candidate features, initialized to the prior."""
    def __init__(self, context_dim, feature_dim):
        nn.Module.__init__(self)
        self.n_candidates = len(rl.C)
        self.feature_dim = feature_dim
        in_dim = context_dim + self.n_candidates * feature_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 2 * self.n_candidates),
        )
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)

    def params(self, context, features, temperature):
        if features.shape[1] != self.n_candidates or features.shape[2] != self.feature_dim:
            raise ValueError(f'OrdinaryActor feature shape mismatch: {tuple(features.shape)}')
        context = rl.neural_context(context, self.temporal)
        flat = features.reshape(features.shape[0], -1)
        out = self.trunk(torch.cat([context, flat], dim=1))
        n = self.n_candidates
        mass, shift = out[:, :n], out[:, n:]
        return features[:, :, 0] / temperature + mass / 0.05, 0.25 * shift.tanh()


class OrdinaryUniAgent(rl.UniAgent):
    """Replace the actor while matching non-actor parameter initialization."""
    def __init__(self, context_dim, feature_dim, temperature, seed):
        context_dim = rl.CONTEXT_DIM
        torch.manual_seed(seed)
        _ = rl.Actor(context_dim, feature_dim)
        post_actor_state = torch.get_rng_state()
        torch.manual_seed(seed)
        self.a = OrdinaryActor(context_dim, feature_dim).to(rl.DEVICE)
        torch.set_rng_state(post_actor_state)
        self.ref = copy.deepcopy(self.a).to(rl.DEVICE)
        self.q = nn.ModuleList([
            rl.Critic(context_dim, feature_dim),
            rl.Critic(context_dim, feature_dim),
        ]).to(rl.DEVICE)
        for critic in self.q:
            nn.init.zeros_(critic.head[-1].weight)
            nn.init.zeros_(critic.head[-1].bias)
        self.qt = copy.deepcopy(self.q).to(rl.DEVICE)
        self.v = rl.Value(context_dim).to(rl.DEVICE)
        self.w = rl.Weight(context_dim, feature_dim).to(rl.DEVICE)
        self.t, self.u = temperature, 0
        self.oq = torch.optim.Adam(self.q.parameters(), lr=0.001)
        self.ov = torch.optim.Adam(self.v.parameters(), lr=0.001)
        self.oa = torch.optim.Adam(self.a.parameters(), lr=0.0005)
        self.ow = torch.optim.Adam(self.w.parameters(), lr=0.003)
        self.a.temporal = rl.HistoryEncoder().to(rl.DEVICE)
        self.ref.temporal = copy.deepcopy(self.a.temporal)
        self.q.append(self.a.temporal)
        self.qt.append(copy.deepcopy(self.a.temporal))
        self.ot = torch.optim.Adam(self.a.temporal.parameters(), lr=0.0005)
        self.diag = []

