import os
import pandas as pd
import torch
from torch_geometric.data import Data

class CodexData:

    def __init__(self, size, device):
        self.device = device

        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_file_dir, "..", ".."))
        if size.lower() == "s":
            self.data_path = os.path.join(project_root, 'data', 'codex-s')
        elif size.lower() == "m":
            self.data_path = os.path.join(project_root, 'data', 'codex-m')
        else:
            raise ValueError(f"Invalid size given in CodexData: {size}")

        train_df = pd.read_csv(self.data_path + '/train.txt', sep='\t', names=['h', 'r', 't'])
        validation_df = pd.read_csv(self.data_path + '/valid.txt', sep='\t', names=['h', 'r', 't'])
        test_df = pd.read_csv(self.data_path + '/test.txt', sep='\t', names=['h', 'r', 't'])

        all_ents = pd.unique(pd.concat([train_df['h'], train_df['t'], validation_df['h'], validation_df['t'], test_df['h'], test_df['t']]))
        all_rels = pd.unique(pd.concat([train_df['r'], validation_df['r'], test_df['r']]))

        self.ent_to_id = {ent: i for i, ent in enumerate(all_ents)}
        self.rel_to_id = {rel: i for i, rel in enumerate(all_rels)}
        self.num_entities = len(self.ent_to_id)
        self.num_relations = len(self.rel_to_id)

        self.train_data = self._create_tensor(train_df)
        self.validation_data = self._create_tensor(validation_df)
        self.test_data = self._create_tensor(test_df)

        self.pyg_graph = Data(
            edge_index=self.train_data[:, [0, 2]].t().contiguous(),
            edge_type=self.train_data[:, 1],
            num_nodes=self.num_entities
        )
        self.pyg_graph = self.pyg_graph.to(self.device)

    def _create_tensor(self, df):
        return torch.stack([
            torch.tensor([self.ent_to_id[x] for x in df['h']], device=self.device),
            torch.tensor([self.rel_to_id[x] for x in df['r']], device=self.device),
            torch.tensor([self.ent_to_id[x] for x in df['t']], device=self.device)
        ],
        dim=1)

    def generate_random_negatives(self, positive_triples):
        negative_triples = positive_triples.clone()
        negative_triples[:, 2] = torch.randint(0, self.num_entities, (positive_triples.size(0),), device=self.device)
        return negative_triples