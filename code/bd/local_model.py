"""Candidate-conditioned sLSTM encoder used by the dynamic branch."""
from __future__ import annotations
import torch
from torch import nn
R = 62

@torch.jit.script
def slstm_scan(gates: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    batch = gates.size(1)
    heads = gates.size(2)
    width = gates.size(4)
    h = gates.new_zeros((batch, heads, width))
    c = torch.zeros_like(h)
    n = torch.zeros_like(h)
    m = torch.zeros_like(h)
    outputs = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(gates.size(0)):
        recurrent = torch.bmm(h.transpose(0, 1), weight).transpose(0, 1)
        recurrent = recurrent.reshape(batch, heads, 4, width)
        values = gates[t] + recurrent + bias
        z = values[:, :, 0, :]
        input_gate = values[:, :, 1, :]
        forget_gate = torch.nn.functional.logsigmoid(values[:, :, 2, :])
        output_gate = values[:, :, 3, :]
        next_m = torch.maximum(forget_gate + m, input_gate)
        i = torch.exp(input_gate - next_m)
        f = torch.exp(forget_gate + m - next_m)
        c = f * c + i * torch.tanh(z)
        n = f * n + i
        h = torch.sigmoid(output_gate) * c / n.clamp_min(1e-6)
        m = next_m
        outputs.append(h.reshape(batch, heads * width))
    return torch.stack(outputs, dim=1)


class CandidateSLSTM(nn.Module):
    """Candidate-conditioned temporal encoder."""

    def __init__(
        self,
        hidden_dim: int = 20,
        heads: int = 4,
        with_prediction: bool = True,
        input_channels: int = 2,
        embedding_start: int = R,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.width = hidden_dim // heads
        self.with_prediction = with_prediction
        self.input_channels = input_channels
        self.embedding_start = embedding_start
        self.front = nn.Conv1d(input_channels, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gates = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.recurrent = nn.Parameter(torch.empty(heads, self.width, 4 * self.width))
        nn.init.orthogonal_(self.recurrent.view(heads * self.width, 4 * self.width))
        self.bias = nn.Parameter(torch.zeros(heads, 4, self.width))
        with torch.no_grad():
            self.bias[:, 2, :].fill_(1.0)
        self.outnorm = nn.GroupNorm(heads, hidden_dim)
        self.head = nn.Conv1d(hidden_dim, 1, 1) if with_prediction else None

    def forward(self, x: torch.Tensor, return_embedding: bool = False, return_sequence: bool = False):
        y = self.front(x).transpose(1, 2)
        batch, _, _ = y.shape
        gates = self.gates(self.norm(y)).reshape(
            batch, y.size(1), self.heads, 4, self.width
        ).transpose(0, 1).contiguous()
        hidden = slstm_scan(gates, self.recurrent, self.bias)
        hidden = self.outnorm(hidden.reshape(batch * y.size(1), self.hidden_dim, 1))
        hidden = hidden.reshape(batch, y.size(1), self.hidden_dim)
        hidden = (y + hidden).transpose(1, 2)
        if return_sequence:
            return hidden
        prediction = self.head(hidden).squeeze(1) if self.head is not None else None
        if self.embedding_start >= hidden.size(-1):
            raise ValueError("Embedding pooling starts beyond the encoded sequence")
        embedding = hidden[:, :, self.embedding_start:].mean(-1)
        return (prediction, embedding) if return_embedding else prediction
