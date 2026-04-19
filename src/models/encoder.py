import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class RGCNEncoder(nn.Module):
    """
    Modular R-GCN encoder for multi-relational link prediction.

    This module only implements the encoder side of the architecture.
    The decoder should live in a separate Python file.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        hidden_channels: int = 200,
        out_channels: int | None = None,
        num_layers: int = 2,
        num_bases: int = 10,
        dropout: float = 0.2,
        use_bias: bool = True,
        use_batchnorm: bool = False,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if num_entities <= 0:
            raise ValueError("num_entities must be positive")
        if num_relations <= 0:
            raise ValueError("num_relations must be positive")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if out_channels is not None and out_channels <= 0:
            raise ValueError("out_channels must be positive when provided")
        if num_bases is not None and num_bases <= 0:
            raise ValueError("num_bases must be positive when provided")

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels or hidden_channels
        self.num_layers = num_layers
        self.num_bases = num_bases
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm

        self.entity_embedding = nn.Embedding(num_entities, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        input_dim = hidden_channels
        for layer_idx in range(num_layers):
            output_dim = self.out_channels
            self.convs.append(
                RGCNConv(
                    in_channels=input_dim,
                    out_channels=output_dim,
                    num_relations=num_relations,
                    num_bases=num_bases,
                    bias=use_bias,
                )
            )

            if use_batchnorm and layer_idx < num_layers - 1:
                self.norms.append(nn.BatchNorm1d(output_dim))

            input_dim = output_dim

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()

    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        """
        Compute contextualized entity representations for all entities.
        Returns:
            entity_embeddings: [num_entities, out_channels]
        """
        self._validate_graph_inputs(edge_index=edge_index, edge_type=edge_type)

        x = self.entity_embedding.weight

        for layer_idx, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)

            is_last_layer = layer_idx == len(self.convs) - 1
            if not is_last_layer:
                if self.use_batchnorm:
                    x = self.norms[layer_idx](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x

    def get_all_entity_embeddings(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(edge_index=edge_index, edge_type=edge_type)

    def get_entity_embeddings(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        entity_ids: torch.Tensor,
    ) -> torch.Tensor:
        all_embeddings = self.forward(edge_index=edge_index, edge_type=edge_type)
        return all_embeddings[entity_ids]

    def build_decoder_inputs(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Build the payload that should be passed into the external decoder.

        Returns a dictionary so training and evaluation code can do:
            decoder_inputs = encoder.build_decoder_inputs(...)
            scores = decoder(**decoder_inputs)

        Returned keys:
            entity_embeddings : [num_entities, emb_dim]
            head_idx          : [batch_size]
            rel_idx           : [batch_size]
            tail_idx          : [batch_size]
        """
        entity_embeddings = self.forward(edge_index=edge_index, edge_type=edge_type)

        return {
            "entity_embeddings": entity_embeddings,
            "head_idx": head_idx,
            "rel_idx": rel_idx,
            "tail_idx": tail_idx,
        }

    def score_with_decoder(
        self,
        decoder: nn.Module,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convenience wrapper for training / evaluation.

        This does not implement decoder logic.
        It simply calls the external decoder with encoder outputs.
        """
        decoder_inputs = self.build_decoder_inputs(
            edge_index=edge_index,
            edge_type=edge_type,
            head_idx=head_idx,
            rel_idx=rel_idx,
            tail_idx=tail_idx,
        )
        return decoder(**decoder_inputs)

    @staticmethod
    def decoder_signature() -> dict[str, str]:
        """
        Documentation-only helper for the expected decoder interface.
        """
        return {
            "entity_embeddings": "[num_entities, emb_dim]",
            "head_idx": "[batch_size]",
            "rel_idx": "[batch_size]",
            "tail_idx": "[batch_size]",
            "decoder_output": "[batch_size]",
        }

    def _validate_graph_inputs(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> None:
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, num_edges]")
        if edge_type.dim() != 1:
            raise ValueError("edge_type must have shape [num_edges]")
        if edge_index.size(1) != edge_type.size(0):
            raise ValueError("edge_index and edge_type must describe the same number of edges")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must have dtype torch.long")
        if edge_type.dtype != torch.long:
            raise TypeError("edge_type must have dtype torch.long")


def build_rgcn_encoder(
    num_entities: int,
    num_relations: int,
    hidden_channels: int = 200,
    out_channels: int | None = None,
    num_layers: int = 2,
    num_bases: int = 10,
    dropout: float = 0.2,
    use_bias: bool = True,
    use_batchnorm: bool = False,
) -> RGCNEncoder:
    return RGCNEncoder(
        num_entities=num_entities,
        num_relations=num_relations,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        num_bases=num_bases,
        dropout=dropout,
        use_bias=use_bias,
        use_batchnorm=use_batchnorm,
    )