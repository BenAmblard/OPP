# OPP: Open-set Push-Pull loss

The official repository for the Open-set Push-Pull (OPP) loss, from the paper
*The Open-set Push-Pull Loss: A Revisit of Contrastive Learning for Open-set Supervised Anomaly Detection*
(Amblard et al. 2026).

OPP is a contrastive loss for open-set supervised anomaly detection: the training set has many normal samples and a few labeled anomalies, while test anomalies may come from classes never seen in training. It pulls normal samples together and pushes the known anomalies away from them, without forcing the anomalies into a cluster of their own.

## The loss

Let $u_i$ be the L2-normalized embedding of sample $i$ and $s_{ij} = u_i \cdot u_j$. In a batch, $\mathcal{B}_n$ holds the normal samples, $\mathcal{B}_a$ the anomalous samples, and $\mathcal{Q}_i = \mathcal{B}_n \setminus \{i\}$. Anchors are normal samples only. For an anchor $i$:

```math
l_i = \tau_n \,\mathrm{LSE}\Big(\{-s_{iq}/\tau_n\}_{q \in \mathcal{Q}_i} \cup \{-\delta_q/\tau_n\}\Big)
    + \tau_a \,\mathrm{LSE}\Big(\{s_{ia}/\tau_a\}_{a \in \mathcal{B}_a} \cup \{\delta_a/\tau_a\}\Big)
```

where $\mathrm{LSE}(x) = \log \sum_k e^{x_k}$. The loss is the mean of $l_i$ over the normal anchors, and $-l_i$ is a smooth lower bound on the margin $\min_q s_{iq} - \max_a s_{ia}$ between the least similar normal and the most similar anomaly.

**$\tau$-Balanced OPP.** $\tau_a$ and $\tau_n$ are recomputed for each batch from $\tau$ and $\lambda = \tau_n / \tau_a$:

```math
\tau_a = \tau \,\frac{\log N_a + \log N_q}{\log N_a + \lambda \log N_q}, \qquad \tau_n = \lambda \tau_a
```

with $N_q = |\mathcal{Q}_i|$ and $N_a = |\mathcal{B}_a|$, each plus one when the corresponding $\delta$ is used. This keeps the slack of the margin bound, $\tau_a \log N_a + \tau_n \log N_q$, equal to that of plain OPP at temperature $\tau$.

**Regularized OPP.** The fixed terms $\delta_q$ and $\delta_a$ saturate the pull on normals already more similar than $\delta_q$ and the push on anomalies already less similar than $\delta_a$, to limit overfitting to the training anomalies.

| Variant | Call | |
|---|---|---|
| OPP | `OPPLoss(tau)` | $\lambda = 1$, no $\delta$: $\tau_a = \tau_n = \tau$ |
| $\tau$-OPP | `OPPLoss(tau, lam)` | separate temperatures for normals and anomalies |
| r-OPP | `OPPLoss(tau, lam, delta_a, delta_q)` | with saturation |

## Installation

The loss is a single file, [`src/opp.py`](src/opp.py), that only needs PyTorch:

```bash
pip install -r requirements.txt
```

## Usage

```python
import torch.nn.functional as F
from opp import OPPLoss  # with src/ on the Python path

criterion = OPPLoss(tau=4.0, lam=1.0, delta_a=-0.8, delta_q=0.8)  # r-OPP

z = F.normalize(encoder(x), dim=1)   # (N, d): the loss expects unit-norm features
loss = criterion(z, y)               # y: (N,), 0 = normal, 1 = anomaly
loss.backward()
```

Notes:

- Each training batch should contain at least one anomaly; in the paper, a batch sampler adds one when a batch has none.
- Batches with fewer than three normal samples give a zero loss and zero gradients.
- After training, the anomaly score of a test sample is $1 - u_\text{test} \cdot \mu / \lVert \mu \rVert$, where $\mu$ is the mean embedding of reference normal training samples.

## Citation

```bibtex
@article{amblardtmlr,
  author  = {Amblard, Benjamin and El Bouch, Sara and Dalla Mura, Mauro and Ferrari, Andr{\'e} and Richard, C{\'e}dric},
  title   = {The Open-set Push-Pull Loss: A Revisit of Contrastive Learning for Open-set Supervised Anomaly Detection},
  journal = {Transactions on Machine Learning Research},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
