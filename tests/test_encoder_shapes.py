import torch

from src.models.encoder import build_rgcn_encoder


def test_encoder_output_shape():
    num_entities = 50
    num_relations = 7
    num_edges = 120
    emb_dim = 32

    edge_index = torch.randint(0, num_entities, (2, num_edges), dtype=torch.long)
    edge_type = torch.randint(0, num_relations, (num_edges,), dtype=torch.long)

    encoder = build_rgcn_encoder(
        num_entities=num_entities,
        num_relations=num_relations,
        hidden_channels=emb_dim,
        out_channels=emb_dim,
        num_layers=2,
        num_bases=4,
    )

    out = encoder(edge_index, edge_type)
    assert out.shape == (num_entities, emb_dim)


def test_subset_entity_embeddings_shape():
    num_entities = 50
    num_relations = 7
    num_edges = 120
    emb_dim = 16

    edge_index = torch.randint(0, num_entities, (2, num_edges), dtype=torch.long)
    edge_type = torch.randint(0, num_relations, (num_edges,), dtype=torch.long)
    entity_ids = torch.tensor([1, 3, 5, 7], dtype=torch.long)

    encoder = build_rgcn_encoder(
        num_entities=num_entities,
        num_relations=num_relations,
        hidden_channels=emb_dim,
        out_channels=emb_dim,
        num_layers=2,
        num_bases=4,
    )

    out = encoder.get_entity_embeddings(edge_index, edge_type, entity_ids)
    assert out.shape == (4, emb_dim)
