from dataclasses import dataclass


@dataclass
class EncoderConfig:
    # --- R-GCN Architecture ---
    hidden_channels: int = 512
    out_channels: int | None = None
    num_layers: int = 2
    num_bases: int = 30
    dropout: float = 0.249167638186326
    use_bias: bool = True
    use_batchnorm: bool = False

    # --- Dataset ---
    dataset: str = "m"

    # --- Training Hyperparameters ---
    batch_size: int = 512
    lr: float = 0.011546937764646638
    num_epochs: int = 100
    eval_every: int = 10
    margin: float = 2.6904843701146985
    