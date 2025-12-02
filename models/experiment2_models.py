#!/usr/bin/env python3
"""
Experiment 2: Permutation-Invariant Network Designs
====================================================

This module implements three different permutation-invariant architectures for 
device parameter modeling, addressing the insight that input features 
[tox, Lg, epsr, Vg, Vd] should not be order-dependent.

Based on findings that SequentialGated_SwiGLU performs similar to BiGRU and way 
better than GatedMLP_SwiGLU, these models explore permutation-invariant designs 
that preserve gating mechanisms while eliminating artificial ordering constraints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

# Import SwiGLU components from existing ablation models
from models.ablation_models import SwiGLULayer


class BaseExp2Model(nn.Module):
    """Base class for Experiment 2 models with common functionality"""
    def __init__(self, embed_size: int = 32):
        super(BaseExp2Model, self).__init__()
        self.embed_size = embed_size
        
    def _create_type_embeddings(self, num_features: int) -> nn.Embedding:
        """Create learnable type embeddings for different input features"""
        return nn.Embedding(num_features, self.embed_size)
    
    def _create_mlp(self, input_dim: int, output_dim: int, hidden_dim: Optional[int] = None, 
                   num_layers: int = 2, use_swiglu: bool = True, use_residual: bool = True) -> nn.Module:
        """Create a standard MLP with optional SwiGLU and residual connections"""
        if hidden_dim is None:
            hidden_dim = 4 * input_dim
            
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers):
            if i == num_layers - 1:  # Last layer
                layers.append(nn.Linear(current_dim, output_dim))
            else:
                layers.append(nn.Linear(current_dim, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
                if use_swiglu:
                    layers.append(nn.GELU())  # Use GELU for simplicity, can be replaced with SwiGLU
                else:
                    layers.append(nn.ReLU())
                current_dim = hidden_dim
                
        return nn.Sequential(*layers)


class TwoTowerModel(BaseExp2Model):
    """
    A) Two-Tower with FiLM / Bilinear Fusion (order-free)
    
    Architecture:
    - Device Tower: Tokenizes each device parameter with type embeddings, 
      processes through shared MLP, then aggregates via mean pooling
    - Bias Tower: Processes bias parameters [Vg, Vd] through dedicated MLP
    - Fusion: Either FiLM or low-rank bilinear fusion
    - Head: Final MLP to scalar output
    """
    
    def __init__(self, embed_size: int = 32, output_size: int = 1, fusion_type: str = 'film', rank: int = 8):
        super(TwoTowerModel, self).__init__(embed_size)
        
        # Device parameters: [tox, Lg, epsr] = 3 features  
        # Bias parameters: [Vg, Vd] = 2 features
        self.num_device_features = 3
        self.num_bias_features = 2
        self.fusion_type = fusion_type
        self.rank = rank
        
        # Device tower components
        self.device_type_embeddings = self._create_type_embeddings(self.num_device_features)
        # Shared MLP phi: processes [scalar_value, type_embedding] -> embed_size
        self.device_shared_mlp = self._create_mlp(1 + embed_size, embed_size, hidden_dim=2 * embed_size)
        
        # Bias tower
        self.bias_mlp = self._create_mlp(self.num_bias_features, embed_size, 
                                        hidden_dim=4 * embed_size, num_layers=3)
        
        # Fusion layers
        if fusion_type == 'film':
            # FiLM: gamma and beta parameters
            self.film_projection = nn.Linear(embed_size, 2 * embed_size)
        elif fusion_type == 'bilinear':
            # Low-rank bilinear fusion
            self.bilinear_a = self._create_mlp(embed_size, rank, num_layers=1, use_residual=False)
            self.bilinear_b = self._create_mlp(embed_size, rank, num_layers=1, use_residual=False)
            self.fusion_norm = nn.LayerNorm(2 * embed_size + 1)  # [h_p; h_v; a^T b]
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
            
        # Output head
        head_input_dim = embed_size if fusion_type == 'film' else (2 * embed_size + 1)
        self.output_head = self._create_mlp(head_input_dim, output_size, num_layers=2)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, 5] where features are [tox, Lg, epsr, Vg, Vd]
        """
        batch_size = x.shape[0]
        
        # Split input into device and bias parameters
        device_params = x[:, :self.num_device_features]  # [tox, Lg, epsr]
        bias_params = x[:, self.num_device_features:]     # [Vg, Vd]
        
        # === Device Tower ===
        # Tokenize each device parameter with type embeddings
        device_tokens = []
        for i in range(self.num_device_features):
            scalar_val = device_params[:, i:i+1]  # [batch_size, 1]
            type_emb = self.device_type_embeddings(torch.tensor(i, device=x.device)).unsqueeze(0).expand(batch_size, -1)
            
            # Concatenate scalar value with type embedding
            token_input = torch.cat([scalar_val, type_emb], dim=1)  # [batch_size, 1 + embed_size]
            token = self.device_shared_mlp(token_input)  # [batch_size, embed_size]
            device_tokens.append(token)
        
        # Aggregate device tokens via mean pooling
        device_tokens = torch.stack(device_tokens, dim=1)  # [batch_size, num_device_features, embed_size]
        h_p = torch.mean(device_tokens, dim=1)  # [batch_size, embed_size]
        h_p = F.layer_norm(h_p, (h_p.shape[-1],))  # Layer normalization
        
        # === Bias Tower ===
        h_v = self.bias_mlp(bias_params)  # [batch_size, embed_size]
        
        # === Fusion ===
        if self.fusion_type == 'film':
            # FiLM fusion: h_v * gamma + beta
            film_params = self.film_projection(h_p)  # [batch_size, 2 * embed_size]
            gamma, beta = torch.chunk(film_params, 2, dim=1)  # Each [batch_size, embed_size]
            h = F.layer_norm(h_v * gamma + beta, (gamma.shape[-1],))
        else:  # bilinear
            # Low-rank bilinear fusion
            a = self.bilinear_a(h_p)  # [batch_size, rank]
            b = self.bilinear_b(h_v)  # [batch_size, rank]
            interaction = torch.sum(a * b, dim=1, keepdim=True)  # [batch_size, 1]
            h = torch.cat([h_p, h_v, interaction], dim=1)  # [batch_size, 2*embed_size + 1]
            h = self.fusion_norm(h)
        
        # === Output Head ===
        output = self.output_head(h)
        return output


class TwoTowerModelSimple(BaseExp2Model):
    """
    A) Two-Tower with FiLM / Bilinear Fusion (order-free) - WITHOUT Type Embeddings
    
    Architecture:
    - Device Tower: Processes each device parameter through individual MLPs,
      then aggregates via mean pooling (no type embeddings)
    - Bias Tower: Processes bias parameters [Vg, Vd] through dedicated MLP
    - Fusion: Either FiLM or low-rank bilinear fusion
    - Head: Final MLP to scalar output
    
    This version tests if type embeddings are actually necessary for good performance.
    """
    
    def __init__(self, embed_size: int = 32, output_size: int = 1, fusion_type: str = 'film', rank: int = 8):
        super(TwoTowerModelSimple, self).__init__(embed_size)
        
        # Device parameters: [tox, Lg, epsr] = 3 features  
        # Bias parameters: [Vg, Vd] = 2 features
        self.num_device_features = 3
        self.num_bias_features = 2
        self.fusion_type = fusion_type
        self.rank = rank
        
        # Device tower - direct MLP processing like bias_params
        self.device_mlp = self._create_mlp(self.num_device_features, embed_size, 
                                          hidden_dim=4 * embed_size, num_layers=3)
        
        # Bias tower
        self.bias_mlp = self._create_mlp(self.num_bias_features, embed_size, 
                                        hidden_dim=4 * embed_size, num_layers=3)
        
        # Fusion layers
        if fusion_type == 'film':
            # FiLM: gamma and beta parameters
            self.film_projection = nn.Linear(embed_size, 2 * embed_size)
        elif fusion_type == 'bilinear':
            # Low-rank bilinear fusion
            self.bilinear_a = self._create_mlp(embed_size, rank, num_layers=1, use_residual=False)
            self.bilinear_b = self._create_mlp(embed_size, rank, num_layers=1, use_residual=False)
            self.fusion_norm = nn.LayerNorm(2 * embed_size + 1)  # [h_p; h_v; a^T b]
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
            
        # Output head
        head_input_dim = embed_size if fusion_type == 'film' else (2 * embed_size + 1)
        self.output_head = self._create_mlp(head_input_dim, output_size, num_layers=2)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, 5] where features are [tox, Lg, epsr, Vg, Vd]
        """
        # Split input into device and bias parameters
        device_params = x[:, :self.num_device_features]  # [tox, Lg, epsr]
        bias_params = x[:, self.num_device_features:]     # [Vg, Vd]
        
        # === Device Tower ===
        # Process device features directly through MLP like bias_params
        h_p = self.device_mlp(device_params)  # [batch_size, embed_size]
        
        # === Bias Tower ===
        h_v = self.bias_mlp(bias_params)  # [batch_size, embed_size]
        
        # === Fusion ===
        if self.fusion_type == 'film':
            # FiLM fusion: h_v * gamma + beta
            film_params = self.film_projection(h_p)  # [batch_size, 2 * embed_size]
            gamma, beta = torch.chunk(film_params, 2, dim=1)  # Each [batch_size, embed_size]
            h = F.layer_norm(h_v * gamma + beta, (gamma.shape[-1],))
        else:  # bilinear
            # Low-rank bilinear fusion
            a = self.bilinear_a(h_p)  # [batch_size, rank]
            b = self.bilinear_b(h_v)  # [batch_size, rank]
            interaction = torch.sum(a * b, dim=1, keepdim=True)  # [batch_size, 1]
            h = torch.cat([h_p, h_v, interaction], dim=1)  # [batch_size, 2*embed_size + 1]
            h = self.fusion_norm(h)
        
        # === Output Head ===
        output = self.output_head(h)
        return output


class SetGatedAggregator(BaseExp2Model):
    """
    B) Set-Gated Aggregator (permutation-invariant "RNN-without-order")
    
    Architecture:
    - Tokenizes device features with type embeddings
    - Iteratively aggregates via attention and gated updates
    - Uses SwiGLU-based gating similar to SequentialGated_SwiGLU
    - Completely order-invariant due to attention-based pooling
    """
    
    def __init__(self, embed_size: int = 32, output_size: int = 1, num_rounds: int = 3):
        super(SetGatedAggregator, self).__init__(embed_size)
        
        self.num_device_features = 3
        self.num_bias_features = 2
        self.num_rounds = num_rounds
        
        # Tokenization
        self.device_type_embeddings = self._create_type_embeddings(self.num_device_features)
        self.device_shared_mlp = self._create_mlp(1 + embed_size, embed_size, hidden_dim=2 * embed_size)
        self.bias_mlp = self._create_mlp(self.num_bias_features, embed_size, num_layers=2)
        
        # Attention scoring network (shared across rounds)
        self.attention_mlp = self._create_mlp(3 * embed_size, 1, hidden_dim=embed_size, num_layers=2, use_residual=False)
        
        # Gated update mechanism using SwiGLU - project to embed_size first, then apply SwiGLU
        self.update_proj = nn.Linear(3 * embed_size, embed_size)  # Project [h_prev, pooled_msg, query] to embed_size
        self.update_swiglu = SwiGLULayer(embed_size, 4 * embed_size)  # Apply SwiGLU on embed_size
        self.update_norm = nn.LayerNorm(embed_size)
        
        # Output head
        self.output_head = self._create_mlp(2 * embed_size, output_size, num_layers=2)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, 5] where features are [tox, Lg, epsr, Vg, Vd]
        """
        batch_size = x.shape[0]
        
        # Split input
        device_params = x[:, :self.num_device_features]  # [tox, Lg, epsr]
        bias_params = x[:, self.num_device_features:]     # [Vg, Vd]
        
        # === Tokenization ===
        # Device tokens
        device_tokens = []
        for i in range(self.num_device_features):
            scalar_val = device_params[:, i:i+1]  # [batch_size, 1]
            type_emb = self.device_type_embeddings(torch.tensor(i, device=x.device)).unsqueeze(0).expand(batch_size, -1)
            token_input = torch.cat([scalar_val, type_emb], dim=1)
            token = self.device_shared_mlp(token_input)
            device_tokens.append(token)
        
        z_tokens = torch.stack(device_tokens, dim=1)  # [batch_size, num_device_features, embed_size]
        
        # Query from bias parameters
        q = self.bias_mlp(bias_params)  # [batch_size, embed_size]
        
        # === Iterative Aggregation ===
        h = torch.zeros(batch_size, self.embed_size, device=x.device)  # Initialize h_0 = 0
        
        for round_idx in range(self.num_rounds):
            # 1. Compute attention scores for each device token
            scores = []
            for i in range(self.num_device_features):
                z_i = z_tokens[:, i, :]  # [batch_size, embed_size]
                score_input = torch.cat([z_i, q, h], dim=1)  # [batch_size, 3 * embed_size]
                score = self.attention_mlp(score_input)  # [batch_size, 1]
                scores.append(score)
            
            scores = torch.cat(scores, dim=1)  # [batch_size, num_device_features]
            
            # 2. Attention weights (softmax over device features)
            alpha = F.softmax(scores, dim=1)  # [batch_size, num_device_features]
            
            # 3. Pooled message via weighted sum
            pooled_msg = torch.sum(alpha.unsqueeze(-1) * z_tokens, dim=1)  # [batch_size, embed_size]
            
            # 4. Gated update using SwiGLU (similar to SequentialGated_SwiGLU)
            update_input = torch.cat([h, pooled_msg, q], dim=1)  # [batch_size, 3 * embed_size]
            projected_input = self.update_proj(update_input)  # [batch_size, embed_size]
            update = self.update_swiglu(projected_input)  # [batch_size, embed_size] after SwiGLU
            h = self.update_norm(h + update)  # Residual connection + LayerNorm
        
        # === Output ===
        output_input = torch.cat([h, q], dim=1)  # [batch_size, 2 * embed_size]
        output = self.output_head(output_input)
        return output


class SetTransformer(BaseExp2Model):
    """
    C) Set Transformer / Attention Pooling (tiny attention over 5 tokens)
    
    Two variants:
    - C1: SAB + PMA (Self-Attention Blocks + Pooling by Multihead Attention)
    - C2: Cross-Attention (bias as query)
    """
    
    def __init__(self, embed_size: int = 32, output_size: int = 1, variant: str = 'sab_pma', 
                 num_heads: int = 4, num_sab_layers: int = 2):
        super(SetTransformer, self).__init__(embed_size)
        
        self.num_device_features = 3
        self.num_bias_features = 2
        self.variant = variant
        self.num_heads = num_heads
        
        # Tokenization (same for both variants)
        self.device_type_embeddings = self._create_type_embeddings(self.num_device_features)
        self.device_shared_mlp = self._create_mlp(1 + embed_size, embed_size, hidden_dim=2 * embed_size)
        self.bias_mlp = self._create_mlp(self.num_bias_features, embed_size, num_layers=2)
        
        if variant == 'sab_pma':
            # C1: SAB + PMA variant
            # Self-Attention Blocks on device tokens
            self.sab_layers = nn.ModuleList([
                SABLayer(embed_size, num_heads) for _ in range(num_sab_layers)
            ])
            
            # Pooling by Multihead Attention (PMA)
            self.pma_seed = nn.Parameter(torch.randn(1, embed_size))  # Learnable seed
            self.pma_attention = nn.MultiheadAttention(embed_size, num_heads, batch_first=True)
            self.pma_norm = nn.LayerNorm(embed_size)
            
            # Fusion
            self.fusion_norm = nn.LayerNorm(2 * embed_size)
            
        elif variant == 'cross_attention':
            # C2: Cross-attention variant
            # Optional SAB on device tokens
            self.sab_layer = SABLayer(embed_size, num_heads)
            
            # Cross-attention: bias token queries device tokens
            q_expanded = q.unsqueeze(1)  # [batch_size, 1, embed_size]
            q_prime, _ = self.cross_attention(q_expanded, z, z)  # Query=bias, Key=Value=device_tokens
            h_p = self.cross_norm(q_prime.squeeze(1))  # [batch_size, embed_size]
            
            # Fusion
            self.fusion_norm = nn.LayerNorm(2 * embed_size)
        else:
            raise ValueError(f"Unknown variant: {variant}")
        
        # Output head
        self.output_head = self._create_mlp(2 * embed_size, output_size, num_layers=2)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, 5] where features are [tox, Lg, epsr, Vg, Vd]
        """
        batch_size = x.shape[0]
        
        # Split input
        device_params = x[:, :self.num_device_features]
        bias_params = x[:, self.num_device_features:]
        
        # === Tokenization ===
        device_tokens = []
        for i in range(self.num_device_features):
            scalar_val = device_params[:, i:i+1]
            type_emb = self.device_type_embeddings(torch.tensor(i, device=x.device)).unsqueeze(0).expand(batch_size, -1)
            token_input = torch.cat([scalar_val, type_emb], dim=1)
            token = self.device_shared_mlp(token_input)
            device_tokens.append(token)
        
        device_tokens = torch.stack(device_tokens, dim=1)  # [batch_size, num_device_features, embed_size]
        q = self.bias_mlp(bias_params)  # [batch_size, embed_size]
        
        # === Architecture-specific processing ===
        if self.variant == 'sab_pma':
            # C1: SAB + PMA
            # Apply Self-Attention Blocks to device tokens
            z = device_tokens
            for sab in self.sab_layers:
                z = sab(z)  # [batch_size, num_device_features, embed_size]
            
            # PMA: Learned seed attends to processed device tokens
            seed = self.pma_seed.unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, 1, embed_size]
            h_p, _ = self.pma_attention(seed, z, z)  # Query=seed, Key=Value=device_tokens
            h_p = self.pma_norm(h_p.squeeze(1))  # [batch_size, embed_size]
            
        else:  # cross_attention
            # C2: Cross-attention
            # Optional SAB on device tokens
            z = self.sab_layer(device_tokens)
            
            # Cross-attention: bias token queries device tokens
            q_expanded = q.unsqueeze(1)  # [batch_size, 1, embed_size]
            q_prime, _ = self.cross_attention(q_expanded, z, z)  # Query=bias, Key=Value=device_tokens
            h_p = self.cross_norm(q_prime.squeeze(1))  # [batch_size, embed_size]
        
        # === Fusion and Output ===
        h = torch.cat([h_p, q], dim=1)  # [batch_size, 2 * embed_size]
        h = self.fusion_norm(h)
        output = self.output_head(h)
        return output


class SABLayer(nn.Module):
    """Self-Attention Block (SAB) with pre-LayerNorm and residual connection"""
    
    def __init__(self, embed_size: int, num_heads: int, dropout: float = 0.1):
        super(SABLayer, self).__init__()
        
        self.norm1 = nn.LayerNorm(embed_size)
        self.attention = nn.MultiheadAttention(embed_size, num_heads, batch_first=True, dropout=dropout)
        
        self.norm2 = nn.LayerNorm(embed_size)
        self.ffn = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.GELU(),  # Can be replaced with SwiGLU if needed
            nn.Linear(4 * embed_size, embed_size),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, embed_size]
        """
        # Self-attention with pre-LayerNorm
        normed_x = self.norm1(x)
        attn_out, _ = self.attention(normed_x, normed_x, normed_x)
        x = x + attn_out
        
        # FFN with pre-LayerNorm
        normed_x = self.norm2(x)
        ffn_out = self.ffn(normed_x)
        x = x + ffn_out
        
        return x


# Factory function for easy model creation
def create_exp2_model(model_type: str, **kwargs):
    """Factory function to create Experiment 2 models"""
    if model_type == 'two_tower_film':
        return TwoTowerModel(fusion_type='film', **kwargs)
    elif model_type == 'two_tower_bilinear':
        return TwoTowerModel(fusion_type='bilinear', **kwargs)
    elif model_type == 'two_tower_film_simple':
        return TwoTowerModelSimple(fusion_type='film', **kwargs)
    elif model_type == 'two_tower_bilinear_simple':
        return TwoTowerModelSimple(fusion_type='bilinear', **kwargs)
    elif model_type == 'set_gated_aggregator':
        return SetGatedAggregator(**kwargs)
    elif model_type == 'set_transformer_sab_pma':
        return SetTransformer(variant='sab_pma', **kwargs)
    elif model_type == 'set_transformer_cross':
        return SetTransformer(variant='cross_attention', **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
