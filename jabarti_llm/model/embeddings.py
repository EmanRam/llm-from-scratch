"""
embeddings.py -- token IDs to the vectors the model actually needs
"""

import torch
import torch.nn as nn

class InputEmbedding(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        
        self.max_seq_len = config.max_seq_len
        self.dropout = nn.Dropout(config.dropout)
        
        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model
        )
        
        self.position_embedding = nn.Embedding(
            num_embeddings=config.max_seq_len,
            embedding_dim=config.d_model
        )
    
    def forward(self, input_ids, position_offset: int=0):
        
        _, seq_len = input_ids.shape
        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {position_offset + seq_len} exceeds maximum {self.max_seq_len}")
        
        positions = torch.arange(   # positional embeddings indices
            position_offset, position_offset + seq_len, device=input_ids.device
        )
        
        tokens = self.token_embedding(input_ids)
        positions = self.position_embedding(positions)
        
        return self.dropout(tokens + positions) # (B, seq_len, d_model)
        
        
        
        