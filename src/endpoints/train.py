import torch
import optuna
import torch.nn as nn

from src.config import EncoderConfig
from src.data.data_loader import CodexData
from src.models.encoder import build_rgcn_encoder
from src.models.decoder import DistMultDecoder, ComplExDecoder
from src.evaluation import evaluate_link_prediction


def run_train(config: EncoderConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    codex_data = CodexData(config.dataset, device)

    # === Encoder ===
    encoder = build_rgcn_encoder(
        num_entities=codex_data.num_entities,
        num_relations=codex_data.num_relations,
        hidden_channels=config.hidden_channels,
        out_channels=config.out_channels,
        num_layers=config.num_layers,
        num_bases=config.num_bases,
        dropout=config.dropout,
        use_bias=config.use_bias,
        use_batchnorm=config.use_batchnorm,
    ).to(device)

    # === Decoder ===
    emb_dim = config.out_channels if config.out_channels else config.hidden_channels
    decoder = DistMultDecoder(
        num_relations=codex_data.num_relations,
        embedding_dim=emb_dim
    ).to(device)

    # === Optimizer ===
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), 
        lr=config.lr
    )

    # Training Hyperparameters from Config
    batch_size = config.batch_size
    num_epochs = config.num_epochs
    num_train_triples = codex_data.train_data.size(0)

    print(f"Starting training on {device} for {num_epochs} epochs...\n")

    # ==========================================
    # OUTER LOOP: Epochs
    # ==========================================
    for epoch in range(1, num_epochs + 1):
        encoder.train()
        decoder.train()

        # Shuffle training data at the start of each epoch
        indices = torch.randperm(num_train_triples, device=device)
        shuffled_train_data = codex_data.train_data[indices]

        optimizer.zero_grad()

        # ===== FORWARD: Encoder (needs the whole graph structure) =====
        entity_embeddings = encoder(
            edge_index=codex_data.pyg_graph.edge_index,
            edge_type=codex_data.pyg_graph.edge_type
        )

        total_loss = 0.0
        num_batches = (num_train_triples + batch_size - 1) // batch_size

        # ==========================================
        # INNER LOOP: Batches
        # ==========================================
        for i in range(0, num_train_triples, batch_size):
            pos_triples = shuffled_train_data[i : i + batch_size]
            neg_triples = codex_data.generate_random_negatives(pos_triples)

            head_idx = pos_triples[:, 0]
            rel_idx = pos_triples[:, 1]
            pos_tail_idx = pos_triples[:, 2]
            neg_tail_idx = neg_triples[:, 2]

            # ===== FORWARD: Decoder =====
            pos_scores = decoder(
                entity_embeddings=entity_embeddings,
                head_idx=head_idx,
                rel_idx=rel_idx,
                tail_idx=pos_tail_idx
            )

            neg_scores = decoder(
                entity_embeddings=entity_embeddings,
                head_idx=head_idx,
                rel_idx=rel_idx,
                tail_idx=neg_tail_idx
            )

            # ===== Margin Ranking Loss =====
            loss_fn = nn.MarginRankingLoss(margin=config.margin)
            target = torch.ones_like(pos_scores)
            loss = loss_fn(pos_scores, neg_scores, target)
            total_loss += (loss / num_batches)

        # ===== Backward pass & weight update =====
        total_loss.backward()
        optimizer.step()

    
        # Print average loss for the epoch
        print(f"[Epoch {epoch:02d}/{num_epochs}] Average Train Loss: {total_loss.item():.4f}")

    # ==========================================
    # EVALUATION PHASE
    # ==========================================
    if epoch % config.eval_every == 0 or epoch == num_epochs:
        print(f"\n--- Running Evaluation at Epoch {epoch} ---")
        encoder.eval()
        decoder.eval()
    
        with torch.no_grad():
            eval_embeddings = encoder(edge_index=codex_data.pyg_graph.edge_index, edge_type=codex_data.pyg_graph.edge_type)
            eval_triplets = codex_data.validation_data
        
            # OPTIONAL: Calculate Validation Loss
            val_neg_triplets = codex_data.generate_random_negatives(eval_triplets)
            val_head_idx = eval_triplets[:, 0]
            val_rel_idx = eval_triplets[:, 1]
            val_pos_tail_idx = eval_triplets[:, 2]
            val_neg_tail_idx = val_neg_triplets[:, 2]

            val_pos_scores = decoder(eval_embeddings, val_head_idx, val_rel_idx, val_pos_tail_idx)
            val_neg_scores = decoder(eval_embeddings, val_head_idx, val_rel_idx, val_neg_tail_idx)
            
            val_loss_fn = nn.MarginRankingLoss(margin=1.0)
            val_target = torch.ones_like(val_pos_scores)
            val_loss = val_loss_fn(val_pos_scores, val_neg_scores, val_target)
            
            print(f"[eval] Loss:    {val_loss.item():.4f}")

            # Calculate Ranking Metrics (The real benchmark)
            metrics = evaluate_link_prediction(
                decoder=decoder,
                node_embeddings=eval_embeddings,
                eval_triplets=eval_triplets,
                num_entities=codex_data.num_entities,
                device=device
            )
        
            print(f"[eval] MRR:     {metrics['MRR']:.4f}")
            print(f"[eval] Hits@10: {metrics['Hits@10']:.4f}")
            print(f"[eval] Hits@3:  {metrics['Hits@3']:.4f}")
            print(f"[eval] Hits@1:  {metrics['Hits@1']:.4f}")

            return metrics['MRR']


import gc

def objective(trial):
    config = EncoderConfig()

    config.lr = trial.suggest_float("lr", 1e-5, 5e-2, log=True)
    config.margin = trial.suggest_float("margin", 1.0, 6.0)
    config.dropout = trial.suggest_float("dropout", 0.0, 0.4)

    config.hidden_channels = trial.suggest_categorical("hidden_channels", [256, 512])
    config.out_channels = config.hidden_channels

    config.num_bases = trial.suggest_int("num_bases", 10, 40)
    config.batch_size = trial.suggest_categorical("batch_size", [512, 1024])

    try:
        mrr = run_train(config)
    except RuntimeError as e:
        if "out of memory" in str(e):
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()
        raise e
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    return mrr


if __name__ == "__main__":

    # Using Study
    # study = optuna.create_study(study_name="codex-m-sweep", direction="maximize")
    # study.optimize(objective, n_trials=50)
    #
    # print("Best MRR Achieved:", study.best_value)
    # print("Best Hyperparameters:", study.best_params)

    # Just train off config
    config = EncoderConfig()
    final_mrr = run_train(config)

    print(f"Final Model MRR: {final_mrr}")