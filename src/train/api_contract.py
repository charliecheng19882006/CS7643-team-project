from dataclasses import dataclass
import torch


@dataclass
class DecoderInput:
    entity_embeddings: torch.Tensor
    head_idx: torch.Tensor
    rel_idx: torch.Tensor
    tail_idx: torch.Tensor


@dataclass
class DecoderOutput:
    triple_scores: torch.Tensor


def describe_decoder_contract() -> str:
    return (
        "Module C decoder contract:\n"
        "- entity_embeddings: [num_entities, emb_dim]\n"
        "- head_idx: [batch_size]\n"
        "- rel_idx: [batch_size]\n"
        "- tail_idx: [batch_size]\n"
        "- returns triple_scores: [batch_size]"
    )
