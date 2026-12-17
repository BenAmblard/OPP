"""Open-set Push-Pull (OPP) loss.

Code for "The Open-set Push-Pull Loss: A Revisit of Contrastive Learning for
Open-set Supervised Anomaly Detection" (Amblard et al.).

For a normal anchor i, with s_ij = u_i . u_j on L2-normalized features,

    l_i = τ_n LSE({-s_iq/τ_n}_{q∈Q_i} ∪ {-δ_q/τ_n}) + τ_a LSE({s_ia/τ_a}_{a∈B_a} ∪ {δ_a/τ_a})

and the loss is the mean of l_i over the normal anchors. τ_a and τ_n are
computed for each batch from τ and λ = τ_n/τ_a. Labels: 0 = normal,
1 = anomaly.

    OPP:    OPPLoss(tau)
    τ-OPP:  OPPLoss(tau, lam)
    r-OPP:  OPPLoss(tau, lam, delta_a, delta_q)
"""

import torch
import torch.nn as nn


def balanced_temperatures(tau, lam, Nq_eff, Na_eff):
    """τ_a and τ_n such that τ (log Na + log Nq) = τ_a log Na + τ_n log Nq, with τ_n = λ τ_a."""
    tau = torch.as_tensor(tau)
    if Na_eff == 0:
        tau_a = tau
    else:
        log_na = torch.log(torch.tensor(float(Na_eff), device=tau.device, dtype=tau.dtype))
        log_nq = torch.log(torch.tensor(float(Nq_eff), device=tau.device, dtype=tau.dtype))
        tau_a = tau * (log_na + log_nq) / (log_na + lam * log_nq)

    tau_n = lam * tau_a
    return tau_a, tau_n


def opp_loss(features, labels, tau=0.1, lam=1., delta_a=-torch.inf, delta_q=torch.inf):
    """OPP loss of a batch. features: (N, d) L2-normalized. labels: (N,)."""
    device = features.device
    dtype = features.dtype

    tau, lam, delta_a, delta_q = (
        torch.as_tensor(x, device=device, dtype=dtype) for x in (tau, lam, delta_a, delta_q)
    )

    batch_size = features.shape[0]
    features = features.reshape(batch_size, -1)

    N_all = features.shape[0]

    is_normal = labels == 0
    idx_normal_views = torch.nonzero(is_normal).squeeze(1).to(device)

    if len(idx_normal_views) == 0:
        return features.sum() * 0.

    features_normals = features[idx_normal_views]
    N_normals = features_normals.shape[0]
    N_notnormals = N_all - N_normals

    if N_normals <= 2:
        return features.sum() * 0.

    use_delta_a = torch.isfinite(delta_a).item()
    use_delta_q = torch.isfinite(delta_q).item()

    Nq_eff = (N_normals - 1) + int(use_delta_q)
    Na_eff = N_notnormals + int(use_delta_a)

    tau_a, tau_n = balanced_temperatures(tau, lam, Nq_eff, Na_eff)

    s_ij = torch.matmul(features_normals, features.T)

    logits = -s_ij

    # -1/tau_a for anomalies, 1/tau_n for normals, 0 for the anchor itself
    mask_total = -(1 / tau_a) * torch.ones((N_normals, N_all), device=device, dtype=dtype)
    mask_total[:, idx_normal_views] = 1 / tau_n
    mask_total[torch.arange(N_normals, device=device), idx_normal_views] = 0

    logits = logits * mask_total

    coefq = -delta_q / tau_n
    coefa = delta_a / tau_a

    logits_pos = logits.where(mask_total >= 0, torch.tensor(-torch.inf, device=device, dtype=dtype))
    logits_neg = logits.where(mask_total <= 0, torch.tensor(-torch.inf, device=device, dtype=dtype))

    # the anchor's own slot holds the δ term, or is ignored when δ is not used
    if use_delta_q:
        logits_pos = logits_pos.where(mask_total != 0, coefq)
    else:
        logits_pos = logits_pos.where(mask_total != 0, torch.tensor(-torch.inf, device=device, dtype=dtype))

    if use_delta_a:
        logits_neg = logits_neg.where(mask_total != 0, coefa)
    else:
        logits_neg = logits_neg.where(mask_total != 0, torch.tensor(-torch.inf, device=device, dtype=dtype))

    loss_pos = logits_pos.logsumexp(dim=1, keepdim=True)
    loss_neg = logits_neg.logsumexp(dim=1, keepdim=True)

    if N_notnormals == 0 and not use_delta_a:
        loss = tau_n * loss_pos
    else:
        loss = tau_n * loss_pos + tau_a * loss_neg

    return loss.mean()


class OPPLoss(nn.Module):
    def __init__(self, tau=0.1, lam=1., delta_a=-torch.inf, delta_q=torch.inf):
        super(OPPLoss, self).__init__()
        self.register_buffer("tau", torch.tensor(float(tau)))
        self.register_buffer("lam", torch.tensor(float(lam)))
        self.register_buffer("delta_a", torch.tensor(float(delta_a)))
        self.register_buffer("delta_q", torch.tensor(float(delta_q)))

    def forward(self, features, labels):
        return opp_loss(features, labels, self.tau, self.lam, self.delta_a, self.delta_q)

    def extra_repr(self):
        return f"tau={self.tau.item():g}, lam={self.lam.item():g}, delta_a={self.delta_a.item():g}, delta_q={self.delta_q.item():g}"
