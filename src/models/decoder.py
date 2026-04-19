import torch
import torch.nn as nn


class DistMultDecoder(nn.Module):
    """
    DistMult Decoder
    Takes entity_embeddings, head_idx, rel_idx, tail_idx.
    """
    def __init__(self, num_relations: int, embedding_dim: int):
        super().__init__()
        # DistMult represents relations as diagonal matrices (vectors of embedding_dim)
        self.rel_embedding = nn.Embedding(num_relations, embedding_dim)
        
        # Initialize relation embeddings using Xavier uniform
        nn.init.xavier_uniform_(self.rel_embedding.weight)

    def forward(
        self,
        entity_embeddings: torch.Tensor,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            entity_embeddings: [num_entities, emb_dim]
            head_idx: [batch_size]
            rel_idx: [batch_size]
            tail_idx: [batch_size]
        Returns:
            scores: [batch_size]
        """
        # Lookup embeddings for the current batch
        h = entity_embeddings[head_idx]  # [batch_size, emb_dim]
        r = self.rel_embedding(rel_idx)  # [batch_size, emb_dim]
        t = entity_embeddings[tail_idx]  # [batch_size, emb_dim]

        # DistMult scoring function: h^T diag(r) t
        # Equivalent to element-wise multiplication followed by sum over the embedding dimension
        scores = torch.sum(h * r * t, dim=-1)
        
        return scores


class ComplExDecoder(nn.Module):
    def __init__(self, num_relations: int, embedding_dim: int):
        super().__init__()
        self.rel_emb = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, entity_embeddings, head_idx, rel_idx, tail_idx):
        h = entity_embeddings[head_idx]
        r = self.rel_emb(rel_idx)
        t = entity_embeddings[tail_idx]

        h_re, h_im = h.chunk(2, dim=-1)
        r_re, r_im = r.chunk(2, dim=-1)
        t_re, t_im = t.chunk(2, dim=-1)

        return (h_re * r_re * t_re +
                h_re * r_im * t_im +
                h_im * r_re * t_im -
                h_im * r_im * t_re).sum(dim=-1)