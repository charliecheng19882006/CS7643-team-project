import torch

from src.models.decoder import DistMultDecoder


def test_decoder_output_shape():
    """
    Tests if the Decoder output shape strictly follows the api_contract.py requirements:
    Inputs: head_idx [batch_size], rel_idx [batch_size], tail_idx [batch_size]
    Output: scores [batch_size]
    """
    num_relations = 10
    emb_dim = 16
    num_entities = 50
    batch_size = 32

    # Mock entity feature matrix from the Encoder
    entity_embeddings = torch.randn(num_entities, emb_dim)

    # Mock a batch of (h, r, t) triplet indices from the dataloader
    head_idx = torch.randint(0, num_entities, (batch_size,), dtype=torch.long)
    rel_idx = torch.randint(0, num_relations, (batch_size,), dtype=torch.long)
    tail_idx = torch.randint(0, num_entities, (batch_size,), dtype=torch.long)

    # Initialize the Decoder
    decoder = DistMultDecoder(num_relations=num_relations, embedding_dim=emb_dim)

    # Forward pass
    scores = decoder(entity_embeddings, head_idx, rel_idx, tail_idx)

    # Assertions: Check if the shape is strictly (batch_size,) and is a 1D tensor
    assert scores.shape == (batch_size,)
    assert scores.dim() == 1


def test_decoder_distmult_logic():
    """
    Tests the mathematical logic of the DistMult scoring function.
    We use deterministic values to manually calculate the expected result and compare it with the model output.
    """
    num_relations = 2
    emb_dim = 3
    num_entities = 4

    # 1. Construct deterministic entity embeddings
    entity_embeddings = torch.tensor([
        [1.0, 1.0, 1.0],  # Entity 0
        [2.0, 2.0, 2.0],  # Entity 1
        [3.0, 3.0, 3.0],  # Entity 2
        [4.0, 4.0, 4.0]   # Entity 3
    ])

    decoder = DistMultDecoder(num_relations=num_relations, embedding_dim=emb_dim)

    # 2. Manually override the Relation Embedding weights with deterministic values
    decoder.rel_embedding.weight.data = torch.tensor([
        [1.0, 0.0, 1.0],  # Relation 0
        [0.5, 0.5, 0.5]   # Relation 1
    ])

    # 3. Construct a test sample: Head = 1, Rel = 0, Tail = 2
    # Corresponding vectors:
    # h = [2.0, 2.0, 2.0]
    # r = [1.0, 0.0, 1.0]
    # t = [3.0, 3.0, 3.0]
    # DistMult formula: sum(h * r * t)
    # Element-wise multiplication: [2*1*3, 2*0*3, 2*1*3] = [6.0, 0.0, 6.0]
    # Sum: 6.0 + 0.0 + 6.0 = 12.0
    
    head_idx = torch.tensor([1], dtype=torch.long)
    rel_idx = torch.tensor([0], dtype=torch.long)
    tail_idx = torch.tensor([2], dtype=torch.long)

    # 4. Get model predictions
    scores = decoder(entity_embeddings, head_idx, rel_idx, tail_idx)

    # 5. Assert the calculation is correct
    assert scores.shape == (1,)
    assert torch.allclose(scores, torch.tensor([12.0]))
