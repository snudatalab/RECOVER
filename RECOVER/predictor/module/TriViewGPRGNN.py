import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TriViewGPRGNN(nn.Module):
    """Tri-view GPR-style backbone used by RECOVER.

    The model first produces base logits with an MLP, propagates them over
    multiple hops, and then mixes hop-wise logits using three views:
    optimization-based, feature-based, and confidence-based routing.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        n_layers,
        dropout,
        K=10,
        alpha=0.1,
        Init="PPR",
        dprate=0.5,
        act="relu",
    ):
        """Initialize the backbone and learnable routing parameters.

        Args:
            in_channels: Input feature dimension.
            hidden_channels: Hidden dimension of the MLP encoder.
            out_channels: Number of output classes.
            n_layers: Number of MLP layers before propagation.
            dropout: Dropout used inside the MLP encoder.
            K: Maximum propagation hop.
            alpha: PPR initialization coefficient for the global hop weights.
            Init: Initialization mode for the global hop weights.
            dprate: Dropout applied before each propagation step.
            act: Activation function name.
        """
        super().__init__()
        self.dropout = dropout
        self.dprate = dprate
        self.act = getattr(F, act) if hasattr(F, act) else F.relu
        self.K = K

        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lins = nn.ModuleList()
        for _ in range(n_layers - 2):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
        self.lin_out = nn.Linear(hidden_channels, out_channels)

        self.temp_global = nn.Parameter(torch.zeros(K + 1))
        self.view_weights = nn.Parameter(torch.zeros(K + 1, 3))
        self._init_gpr(alpha, Init)

    def _init_gpr(self, alpha, Init):
        """Initialize the optimization-based hop weights.

        Args:
            alpha: PPR decay coefficient.
            Init: Initialization mode string.
        """
        if Init == "PPR":
            temp = alpha * (1 - alpha) ** np.arange(self.K + 1)
            temp[-1] = (1 - alpha) ** self.K
            self.temp_global.data.fill_(0.0)
            self.temp_global.data += torch.tensor(temp).log()
        else:
            nn.init.uniform_(self.temp_global)

    def get_base_logits(self, x):
        """Encode node features into pre-propagation logits.

        Args:
            x: Node feature matrix of shape ``[N, F]``.

        Returns:
            Tuple ``(logits, hidden)`` where ``logits`` are the class scores
            before hop propagation and ``hidden`` is the last hidden feature.
        """
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.act(self.lin1(h))
        for lin in self.lins:
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = self.act(lin(h))
        return self.lin_out(h), h

    def get_hop_logits(self, x, adj):
        """Build hop-wise logits by propagating base logits over the graph.

        Args:
            x: Node feature matrix.
            adj: Sparse normalized adjacency matrix.

        Returns:
            Tuple ``(hops_tensor, hidden)`` where ``hops_tensor`` has shape
            ``[N, K+1, C]`` and stores 0-hop to K-hop logits.
        """
        logits_in, h = self.get_base_logits(x)
        hidden = logits_in
        hops = [hidden]
        for _ in range(1, self.K + 1):
            if self.dprate > 0:
                hidden = F.dropout(hidden, p=self.dprate, training=self.training)
            hidden = torch.spmm(adj, hidden)
            hops.append(hidden)
        return torch.stack(hops, dim=1), h

    def get_view_selector(self, local_available=True, device=None, dtype=None, stochastic=False):
        """Select which view contributes to each hop.

        Args:
            local_available: Whether confidence-based routing is available.
            device: Optional output device.
            dtype: Optional output dtype.
            stochastic: Unused placeholder kept for interface simplicity.

        Returns:
            A straight-through one-hot selector of shape ``[K+1, 3]``.
        """
        device = device if device is not None else self.view_weights.device
        dtype = dtype if dtype is not None else self.view_weights.dtype
        view_scores = self.view_weights.to(device=device, dtype=dtype)
        if not local_available:
            view_scores = view_scores.clone()
            view_scores[:, 2] = -1e9
        soft_selector = F.softmax(view_scores, dim=-1)
        hard_idx = soft_selector.argmax(dim=-1, keepdim=True)
        hard_selector = torch.zeros_like(soft_selector).scatter_(-1, hard_idx, 1.0)
        return hard_selector - soft_selector.detach() + soft_selector

    def _normalize_hop_gamma(self, gamma):
        """Normalize hop weights so each node receives a valid distribution.

        Args:
            gamma: Unnormalized hop weights of shape ``[N, K+1]``.

        Returns:
            Row-normalized hop weights with a uniform fallback for empty rows.
        """
        denom = gamma.sum(dim=1, keepdim=True)
        valid = denom.abs() > 1e-12
        safe_denom = torch.where(valid, denom, torch.ones_like(denom))
        normalized = gamma / safe_denom
        fallback = torch.full_like(gamma, 1.0 / gamma.size(1))
        return torch.where(valid, normalized, fallback)

    def forward(self, x, adj, gamma_feature, gamma_local=None):
        """Run hop propagation and fuse the three routing views.

        Args:
            x: Node feature matrix.
            adj: Sparse normalized adjacency matrix.
            gamma_feature: Static feature-view hop weights of shape ``[K+1]``.
            gamma_local: Optional confidence-view hop weights. It can be a
                global vector ``[K+1]`` or a node-wise tensor ``[N, K+1]``.

        Returns:
            Tuple ``(out, hidden)`` where ``out`` is the final class logits
            after hop fusion and ``hidden`` is the last hidden representation.
        """
        hops_tensor, h = self.get_hop_logits(x, adj)
        n_nodes = hops_tensor.size(0)

        g_global = F.softmax(self.temp_global, dim=0).to(
            device=hops_tensor.device,
            dtype=hops_tensor.dtype,
        ).unsqueeze(0)
        g_feature = gamma_feature.to(
            device=hops_tensor.device,
            dtype=hops_tensor.dtype,
        ).view(1, -1)

        if gamma_local is None:
            g_local = torch.zeros(n_nodes, self.K + 1, device=hops_tensor.device, dtype=hops_tensor.dtype)
        else:
            g_local = gamma_local.to(device=hops_tensor.device, dtype=hops_tensor.dtype)
            if g_local.dim() == 1:
                g_local = g_local.view(1, -1).expand(n_nodes, -1)

        selector = self.get_view_selector(
            local_available=gamma_local is not None,
            device=hops_tensor.device,
            dtype=hops_tensor.dtype,
        )
        gamma_views = torch.stack(
            (
                g_global.expand(n_nodes, -1),
                g_feature.expand(n_nodes, -1),
                g_local,
            ),
            dim=-1,
        )
        gamma_combined = (gamma_views * selector.unsqueeze(0)).sum(dim=-1)
        gamma_combined = self._normalize_hop_gamma(gamma_combined)
        out = (hops_tensor * gamma_combined.unsqueeze(-1)).sum(dim=1)
        return out, h
