"""
config.py -- the single source of truth for every model dimension.
"""

from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 32_000
    d_model: int = 768       # Embedding dimension width
    max_seq_len: int = 1024  # Maximum sequence length
    dropout: float = 0.1     # Dropout rate
    
    n_heads: int = 12        # Number of attention heads
    qkq_bias: bool = False   # Whether to use bias in Q, K, V projections
    
    @property
    def d_k(self):           # Dimension of each attention head
        """The width of one head's query, key, and value vectors."""
        return self.d_model // self.n_heads