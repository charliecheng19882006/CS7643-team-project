import torch


def evaluate_link_prediction(decoder, node_embeddings, eval_triplets, num_entities, device):
    """
    Evaluates the model on MRR and Hits@K metrics.
    eval_triplets: Tensor of shape [num_triplets, 3] representing (h, r, t).
    """
    decoder.eval()
    ranks = []
    
    with torch.no_grad():
        for i in range(eval_triplets.size(0)):
            head_idx = eval_triplets[i, 0]
            rel_idx = eval_triplets[i, 1]
            true_tail_idx = eval_triplets[i, 2]
            
            # Expand the head and relation indices to match the number of total entities.
            # We are scoring the true (h, r) pair against ALL possible tail entities.
            h_emb_expanded = node_embeddings[head_idx].repeat(num_entities, 1)
            r_idx_expanded = rel_idx.repeat(num_entities)
            all_entities_idx = torch.arange(num_entities, device=device)
            
            # Calculate scores for all candidate tails using the Decoder
            scores = decoder(
                entity_embeddings=node_embeddings, 
                head_idx=head_idx.repeat(num_entities), 
                rel_idx=r_idx_expanded, 
                tail_idx=all_entities_idx
            )
            
            # Sort the scores in descending order
            _, indices = torch.sort(scores, descending=True)
            
            # Find the rank of the true tail entity (1-based indexing)
            rank = (indices == true_tail_idx).nonzero(as_tuple=True)[0].item() + 1
            ranks.append(rank)
            
    ranks = torch.tensor(ranks, dtype=torch.float, device=device)
    
    # Calculate ranking metrics
    mrr = (1.0 / ranks).mean().item()
    hits_10 = (ranks <= 10.0).float().mean().item()
    hits_3 = (ranks <= 3.0).float().mean().item()
    hits_1 = (ranks <= 1.0).float().mean().item()
    
    return {
        "MRR": mrr,
        "Hits@10": hits_10,
        "Hits@3": hits_3,
        "Hits@1": hits_1
    }