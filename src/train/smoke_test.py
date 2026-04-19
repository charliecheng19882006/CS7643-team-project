import torch

from src.models.encoder import build_rgcn_encoder
from src.train.api_contract import describe_decoder_contract


def main() -> None:
    torch.manual_seed(42)

    num_entities = 100
    num_relations = 51
    num_edges = 300

    edge_index = torch.randint(0, num_entities, (2, num_edges), dtype=torch.long)
    edge_type = torch.randint(0, num_relations, (num_edges,), dtype=torch.long)

    encoder = build_rgcn_encoder(
        num_entities=num_entities,
        num_relations=num_relations,
        hidden_channels=128,
        num_layers=2,
        num_bases=10,
        dropout=0.2,
        use_batchnorm=False,
    )

    entity_embeddings = encoder(edge_index=edge_index, edge_type=edge_type)

    print("Encoder output shape:", tuple(entity_embeddings.shape))
    print(describe_decoder_contract())

    batch_size = 16
    head_idx = torch.randint(0, num_entities, (batch_size,), dtype=torch.long)
    rel_idx = torch.randint(0, num_relations, (batch_size,), dtype=torch.long)
    tail_idx = torch.randint(0, num_entities, (batch_size,), dtype=torch.long)

    print(
        encoder.decoder_api(
            entity_embeddings=entity_embeddings,
            head_idx=head_idx,
            rel_idx=rel_idx,
            tail_idx=tail_idx,
        )
    )


if __name__ == "__main__":
    main()
