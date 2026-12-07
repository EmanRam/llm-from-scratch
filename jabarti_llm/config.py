"""
config.py -- the single source of truth for every model dimension.
"""

from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 32_000
    d_model: int = 768       # Embedding dimension width
    d_ff: int = 3072         # defaults to 4 * d_model, GPT-2's ratio
    max_seq_len: int = 1024  
    dropout: float = 0.1
    n_layers: int = 12        # how many Transformer blocks to stack     
    
    n_heads: int = 12        
    qkq_bias: bool = False   # Whether to use bias in Q, K, V projections
    pad_id: int = 0
    
    tie_weights: bool = True
    
    @property
    def d_k(self):           # Dimension of each attention head
        """The width of one head's query, key, and value vectors."""
        return self.d_model // self.n_heads
    
    @classmethod
    def jabarti(cls):
        """Returns the default configuration for the Jabarti language model 
        and you can override the configurations."""
        return cls(
            d_model=512, n_heads=8, n_layers=8
        )
        
    @classmethod
    def tiny(cls):
        return cls(
            d_model=128, n_heads=4, n_layers=2, max_seq_len=256
        )
    