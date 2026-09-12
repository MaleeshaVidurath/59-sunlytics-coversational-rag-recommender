# m3_implementation/graph/gnn_model.py
#
# The graph model: a 2-layer GAT over the fashion knowledge graph.
#
# WHY ATTENTION AND NOT GraphSAGE
#   The point of this model is not only to score well — it is to say WHY. A GAT
#   weights each neighbour explicitly, so after a forward pass you can read off
#   which attribute node or which co-purchased item carried the signal into a
#   candidate. With mean aggregation that information never exists and has to be
#   reconstructed afterwards by a separate explainer, which is an approximation
#   of the model rather than a reading of it.
#
#   Attention is still only a HINT, not proof: high attention does not guarantee
#   the edge changed the score (see Jain & Wallace, 2019). That is exactly why
#   the pipeline masks a path and re-scores before showing it. Attention
#   proposes; the counterfactual disposes.
#
# WHY THERE IS NO USER EMBEDDING
#   A user is the set of items they bought, pooled by attention. Nothing about a
#   user is learned, so a person who has never been seen before gets a profile
#   from their first purchase, and every element of that profile is a real
#   article_id that can be verified against the database.
#
# WHAT THE POOLING WEIGHTS ARE FOR
#   `profile()` returns the per-purchase attention alongside the vector. Those
#   weights answer "which of your purchases drove this recommendation?", which
#   is the first hop of every explanation path.

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class FashionGAT(nn.Module):
    """
    Node encoder for the fashion graph.

    Items enter as their Qdrant text embedding projected to `dim`; attribute and
    age-bucket nodes have no text, so they carry a learned embedding each. Two
    rounds of attention then let an item see its attributes, the items bought
    alongside it, and — through the second hop — the neighbours of those.
    """

    def __init__(
        self,
        num_nodes:   int,
        n_items:     int,
        text_dim:    int   = 384,
        dim:         int   = 64,
        heads:       int   = 4,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.n_items   = n_items
        self.dim       = dim
        self.heads     = heads

        # Items: project the sentence embedding down to the graph's width.
        self.text_proj = nn.Linear(text_dim, dim)
        # Everything that is not an item: one learned vector per node.
        self.attr_emb  = nn.Embedding(num_nodes - n_items, dim)

        # concat=False averages the heads, so the layer width stays `dim` and
        # the attention tensor stays [E, heads] — small enough to keep.
        self.conv1 = GATConv(dim, dim, heads=heads, concat=False, dropout=dropout)
        self.conv2 = GATConv(dim, dim, heads=heads, concat=False, dropout=dropout)
        self.drop  = nn.Dropout(dropout)

        # MEASURED: THE POOLING ATTENTION HERE IS EFFECTIVELY UNIFORM
        #   GAT output embeddings have a mean norm of ~0.09, so raw dot products
        #   between them span only 0.0088 across a 545-item purchase set, and a
        #   softmax over that range is flat — measured max/uniform ratio 1.00.
        #
        #   Normalising the logits and adding a learned temperature does make
        #   the attention sharp, and it was tried: loss fell from 0.57 to 0.07
        #   while validation AUC dropped from 0.709 to 0.64, below the
        #   popularity baseline. With 250 users a sharp attention simply
        #   memorises. The flat version ranks better and is kept.
        #
        #   The consequence is deliberate and load-bearing downstream: this
        #   model cannot support the claim "we recommended this BECAUSE you
        #   bought X", because it does not weight one purchase above another.
        #   The explainer therefore selects paths on edge evidence rather than
        #   attention, and tests them by ablating the edge rather than the
        #   purchase. Recording the limitation is the point — a uniform
        #   attention presented as an explanation would be a fabrication.

        # Cosine similarity lives in [-1, 1], which is too flat for BPR to get a
        # useful gradient from. A learned temperature widens it, the same trick
        # CLIP uses. Stored as a log so it can never go negative.
        self.log_scale = nn.Parameter(torch.tensor(2.65))   # exp(2.65) ~= 14

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.text_proj.weight)
        nn.init.zeros_(self.text_proj.bias)
        nn.init.normal_(self.attr_emb.weight, std=0.1)
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    # ── Encoding ──────────────────────────────────────────────────────────────

    def input_features(self, text_feats: torch.Tensor) -> torch.Tensor:
        """Item text projections stacked on top of the learned attribute vectors."""
        items = F.relu(self.text_proj(text_feats))
        return torch.cat([items, self.attr_emb.weight], dim=0)

    def forward(
        self,
        text_feats:       torch.Tensor,
        edge_index:       torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Returns node embeddings for the whole graph.

        With return_attention=True it also returns each layer's
        (edge_index, alpha). Those edge_index tensors are NOT the input one:
        GATConv adds self-loops, so it reports the edges it actually attended
        over. The explainer must use the returned tensor, not the original.
        """
        x = self.input_features(text_feats)

        if return_attention:
            h, att1 = self.conv1(x, edge_index, return_attention_weights=True)
            h = self.drop(F.elu(h))
            h, att2 = self.conv2(h, edge_index, return_attention_weights=True)
            return h, (att1, att2)

        h = F.elu(self.conv1(x, edge_index))
        h = self.drop(h)
        return self.conv2(h, edge_index)

    # ── User side ─────────────────────────────────────────────────────────────

    def pool_logits(self, emb: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Attention logits for pooling: cosine similarity times a learned
        temperature. `emb` is [P, dim], `target` is [N, dim], result is [P, N].

        Training and inference both go through here on purpose — when the same
        formula lived in two places they drifted, and the drift was invisible
        because ranking still worked.
        """
        return (emb @ target.t()) / (self.dim ** 0.5)

    def profile(
        self,
        h:              torch.Tensor,
        item_rows:      torch.Tensor,
        target:         torch.Tensor = None,
        return_weights: bool = False,
    ):
        """
        Pools the items a user bought into one profile vector.

        TARGET-AWARE BY DESIGN
          `target` is the candidate being scored. Its embedding is the attention
          query, so the profile answers "which of your purchases is THIS
          candidate most like?" rather than producing one fixed summary.

          The first version used a single global query vector and it collapsed:
          measured on a 545-purchase user, attention ranged 0.001831 to 0.001844
          against a uniform 0.001835 — a max/uniform ratio of 1.0. Nothing was
          selected, so no purchase was ever load-bearing and the claim "because
          you bought X" had nothing behind it. A fixed query cannot discriminate
          because it has no idea what is being recommended.

          With the candidate as the query the weights are per-candidate, which
          is both the honest formulation and the one that makes the explanation
          testable by ablation.

        `target` may be [dim] for one candidate or [N, dim] for many; the result
        is [dim] or [N, dim] to match. Omitting it falls back to a plain mean,
        used only where no specific candidate is in play.
        """
        if item_rows.numel() == 0:
            zero = torch.zeros(self.dim, device=h.device)
            if target is not None and target.dim() == 2:
                zero = zero.expand(target.shape[0], self.dim)
            return (zero, torch.empty(0, device=h.device)) if return_weights else zero

        emb = h[item_rows]                                        # [P, dim]

        if target is None:
            alpha = torch.full((emb.shape[0],), 1.0 / emb.shape[0], device=h.device)
            vec   = F.normalize(emb.mean(dim=0), dim=-1, eps=1e-8)
            return (vec, alpha) if return_weights else vec

        single = target.dim() == 1
        t = target.unsqueeze(0) if single else target             # [N, dim]

        logits = self.pool_logits(emb, t)                         # [P, N]
        alpha  = torch.softmax(logits, dim=0)                     # over purchases
        vecs   = alpha.t() @ emb                                  # [N, dim]
        vecs   = F.normalize(vecs, dim=-1, eps=1e-8)

        out_v = vecs.squeeze(0) if single else vecs
        out_a = alpha.squeeze(1) if single else alpha
        return (out_v, out_a) if return_weights else out_v

    def score_all(self, h: torch.Tensor, item_rows: torch.Tensor,
                  n_items: int) -> torch.Tensor:
        """
        Scores every item in the catalogue for one user.

        Target-aware pooling means each candidate gets its own profile, so this
        is a [P, N] attention matrix rather than one vector. At 545 purchases
        and 41,794 items that is ~91 MB — large but a single matmul, and far
        cheaper than looping.
        """
        items = h[:n_items]
        if item_rows.numel() == 0:
            return torch.zeros(n_items, device=h.device)
        profs = self.profile(h, item_rows, target=items)          # [N, dim]
        scale = self.log_scale.exp().clamp(1.0, 100.0)
        return scale * (F.normalize(profs, dim=-1)
                        * F.normalize(items, dim=-1)).sum(dim=-1)

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score(self, profile_vec: torch.Tensor, item_emb: torch.Tensor) -> torch.Tensor:
        """
        Temperature-scaled cosine between a profile and one or many items.

        `profile_vec` is [dim] or [B, dim]; `item_emb` is [dim], [N, dim] or
        [B, N, dim]. Returns the matching shape.
        """
        p = F.normalize(profile_vec, dim=-1, eps=1e-8)
        i = F.normalize(item_emb,    dim=-1, eps=1e-8)
        scale = self.log_scale.exp().clamp(1.0, 100.0)
        if p.dim() == 1 and i.dim() == 1:
            return scale * (p * i).sum()
        if p.dim() == 1:
            return scale * (i @ p)
        if i.dim() == 2:
            return scale * (p @ i.t())
        return scale * torch.einsum("bd,bnd->bn", p, i)


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """
    Bayesian Personalised Ranking.

    The objective is not "predict the rating" but "rank what they bought above
    what they did not", which is the only thing implicit feedback can support:
    a purchase is evidence of preference, while a non-purchase is not evidence
    of dislike.
    """
    return -F.logsigmoid(pos_scores - neg_scores).mean()
