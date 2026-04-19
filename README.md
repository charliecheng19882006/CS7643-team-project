# R-GCN Knowledge Graph Project

A modular PyTorch project for CS7643 Triple Scouts team project. It integrates the Data Pipeline, R-GCN Encoder, and DistMult Decoder for link prediction on the CoDEx dataset.

This project contains:
- A robust data pipeline and negative sampling strategy for CoDEx (`CodexData`).
- A clean `RGCNEncoder` implementation using `torch_geometric.nn.RGCNConv`with basis decomposition support.
- A functional `DistMultDecoder` implementation for scoring and margin ranking loss.
- A minimal smoke test to verify model connectivity and tensor shapes.
- An integrated training endpoint (`src/endpoints/train.py`) serving as a simple training-step example for MVP testing.
- Unit tests for both encoder and decoder modules.

## Project structure

```text
CS7643-team-project/
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── evaluation.py
|   ├── data/
|   ├── ├── __init__.py
│   │   └── data_loader.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py
│   │   └── decoder.py
│   └── train/
│       ├── __init__.py
│       ├── api_contract.py
│       └── smoke_test.py
└── tests/
    ├── test_encoder_shapes.py
    └── test_decoder.py
```

## Install

```bash
pip install -r requirements.txt
```

## Run smoke test

```bash
python -m src.train.smoke_test
```

## Integration example

```python
from src.models.encoder import build_rgcn_encoder

encoder = build_rgcn_encoder(
    num_entities=17050,
    num_relations=51,
    hidden_channels=200,
    num_layers=2,
    num_bases=10,
    dropout=0.2,
)

entity_embeddings = encoder(edge_index, edge_type)
```

## Decoder contract

Module C should accept:
- `entity_embeddings`: `[num_entities, emb_dim]`
- `head_idx`: `[batch_size]`
- `rel_idx`: `[batch_size]`
- `tail_idx`: `[batch_size]`

and return:
- `triple_scores`: `[batch_size]`
