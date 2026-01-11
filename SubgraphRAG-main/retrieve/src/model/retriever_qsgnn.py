import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.utils import softmax

from typing import Optional

# NOTE: We reuse DDE from the baseline retriever so that both baseline and QSGNN
# share the same "topic positional encoding" features and the triple scorer
# input dimensionality stays comparable.
from .retriever import DDE


class IntraLevelMessagePassing(nn.Module):
    """Query-conditioned intra-entity message passing (a lightweight QSGNN core).

    For each directed edge (src -> tgt), we compute an attention weight that is
    (1) aligned with the query and (2) encourages semantic coherence between src/tgt.
    We then aggregate messages from neighbors into each target node.

    This is intentionally lightweight and *only* operates on the entity level,
    which fits SubgraphRAG's retriever stage (candidate triples form an entity graph).
    """

    def __init__(
        self,
        h_dim: int,
        use_relation: bool = True,
        dropout: float = 0.0,
        init_manner: str = "kaiming",
    ):
        super().__init__()
        self.h_dim = h_dim
        self.use_relation = use_relation
        self.dropout = dropout
        self.init_manner = init_manner

        self.beta_q = nn.Linear(h_dim, h_dim)
        # key takes [src, tgt] or [src, rel, tgt]
        key_in_dim = (3 * h_dim) if use_relation else (2 * h_dim)
        self.beta_k = nn.Linear(key_in_dim, h_dim)
        self.beta_v = nn.Linear(h_dim, h_dim)

        self.drop = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        linears = [self.beta_q, self.beta_k, self.beta_v]
        if self.init_manner == "xavier":
            for m in linears:
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        elif self.init_manner == "random":
            for m in linears:
                m.weight.data = torch.randn_like(m.weight)
                nn.init.constant_(m.bias, 0)
        else:  # default kaiming
            for m in linears:
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(
        self,
        entity_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        query_embeddings: torch.Tensor,
        relation_embs: Optional[torch.Tensor] = None,
        edge_r_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute updated entity embeddings (delta) via attention aggregation.

        Args:
            entity_embeddings: [num_entities, h_dim]
            edge_index: [2, num_edges] with src=edge_index[0], tgt=edge_index[1]
            query_embeddings: [1, h_dim]
            relation_embs: [num_relations, h_dim] (optional)
            edge_r_id: [num_edges] relation id for each edge (optional)

        Returns:
            delta: [num_entities, h_dim] (normalized)
        """
        src, tgt = edge_index

        src_h = entity_embeddings.index_select(0, src)
        tgt_h = entity_embeddings.index_select(0, tgt)

        # query channel
        q_ch = self.beta_q(query_embeddings)  # [1, h]
        q_ch = F.normalize(q_ch, dim=-1)

        # key channel (optionally relation-aware)
        if self.use_relation:
            if relation_embs is None or edge_r_id is None:
                raise ValueError("use_relation=True requires relation_embs and edge_r_id")
            r_h = relation_embs.index_select(0, edge_r_id)
            k_in = torch.cat([src_h, r_h, tgt_h], dim=-1)
        else:
            k_in = torch.cat([src_h, tgt_h], dim=-1)

        k_ch = self.beta_k(k_in)
        k_ch = F.normalize(k_ch, dim=-1)

        # (a) query alignment score
        score_q = (k_ch * q_ch).sum(dim=-1)  # [E]

        # (b) structural / semantic coherence score between src and tgt
        score_s = (F.normalize(src_h, dim=-1) * F.normalize(tgt_h, dim=-1)).sum(dim=-1)

        score = score_q + score_s

        # IMPORTANT: normalize over incoming edges of the same tgt (so each node
        # decides which neighbors to attend to).
        attn = softmax(score, tgt, num_nodes=entity_embeddings.size(0))

        msg = attn.unsqueeze(-1) * src_h  # [E, h]

        delta = torch.zeros_like(entity_embeddings)
        delta.scatter_add_(0, tgt.unsqueeze(-1).expand(-1, self.h_dim), msg)
        delta = self.beta_v(delta)
        delta = self.drop(delta)
        return F.normalize(delta, dim=-1)


class QSGNNRetriever(nn.Module):
    """Drop-in retriever replacement for SubgraphRAG.

    Interface matches src/model/retriever.py::Retriever exactly.

    Compared with the baseline Retriever:
      - baseline: uses only DDE-propagated topic PE + MLP scorer
      - QSGNNRetriever: first updates entity embeddings with query-conditioned
        intra-level message passing, then uses the same DDE features + same
        triple scoring head format.

    This keeps the comparison fair: candidate set is unchanged, scoring head input
    format is unchanged, only the entity representations become query-aware.
    """

    def __init__(
        self,
        emb_size: int,
        topic_pe: bool,
        DDE_kwargs: dict,
        # extra knobs (optional; safe defaults keep it lightweight)
        qsgnn_layers: Optional[int] = None,
        use_relation: bool = True,
        dropout: float = 0.0,
        init_manner: str = "kaiming",
    ):
        super().__init__()

        self.non_text_entity_emb = nn.Embedding(1, emb_size)
        self.topic_pe = topic_pe
        self.dde = DDE(**DDE_kwargs)

        # if not specified, tie the number of layers to topic-PE rounds (usually small)
        if qsgnn_layers is None:
            qsgnn_layers = max(1, int(DDE_kwargs.get("num_rounds", 1)))
        self.qsgnn_layers = int(qsgnn_layers)

        self.mp_layers = nn.ModuleList([
            IntraLevelMessagePassing(
                h_dim=emb_size,
                use_relation=use_relation,
                dropout=dropout,
                init_manner=init_manner,
            )
            for _ in range(self.qsgnn_layers)
        ])

        # keep pred input dim identical to baseline Retriever
        pred_in_size = 4 * emb_size
        if topic_pe:
            pred_in_size += 2 * 2
        pred_in_size += 2 * 2 * (DDE_kwargs["num_rounds"] + DDE_kwargs["num_reverse_rounds"])

        self.pred = nn.Sequential(
            nn.Linear(pred_in_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, 1),
        )

    def forward(
        self,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        entity_embs,
        num_non_text_entities,
        relation_embs,
        topic_entity_one_hot,
    ):
        device = entity_embs.device

        # concat non-text entities (same as baseline)
        non_text = self.non_text_entity_emb(torch.LongTensor([0]).to(device)).expand(
            num_non_text_entities, -1
        )
        h_e0 = torch.cat([entity_embs, non_text], dim=0)

        # build directed and reverse edges, then make it undirected for message passing
        edge_index = torch.stack([h_id_tensor, t_id_tensor], dim=0)
        rev_edge_index = torch.stack([t_id_tensor, h_id_tensor], dim=0)
        mp_edge_index = torch.cat([edge_index, rev_edge_index], dim=1)

        # relation ids for edges (for reverse edge we reuse the same relation embedding)
        mp_r_id = torch.cat([r_id_tensor, r_id_tensor], dim=0)

        # query-conditioned intra-level propagation
        h_e = h_e0
        for mp in self.mp_layers:
            delta = mp(
                entity_embeddings=h_e,
                edge_index=mp_edge_index,
                query_embeddings=q_emb,
                relation_embs=relation_embs,
                edge_r_id=mp_r_id,
            )
            h_e = F.normalize(h_e + delta, dim=-1)

        # append topic PE features (same as baseline)
        h_e_list = [h_e]
        if self.topic_pe:
            h_e_list.append(topic_entity_one_hot)

        # DDE topic PE propagation (same as baseline)
        dde_list = self.dde(topic_entity_one_hot, edge_index, rev_edge_index)
        h_e_list.extend(dde_list)

        h_e_feat = torch.cat(h_e_list, dim=1)

        # triple scorer (same as baseline)
        h_r = relation_embs[r_id_tensor]
        h_triple = torch.cat(
            [
                q_emb.expand(len(h_r), -1),
                h_e_feat[h_id_tensor],
                h_r,
                h_e_feat[t_id_tensor],
            ],
            dim=1,
        )
        return self.pred(h_triple)
