
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class ModelConfig:
    core_size: int = 3
    min_iters: int = 3
    max_iters: int = 5
    embed_dim: int = 128

class FiLMLayer(nn.Module):
    def __init__(self, channels, cond_dim, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.film_gen = nn.Linear(cond_dim, 2 * channels)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward(self, x, context):
        residual = x
        out = self.norm(self.fc(x))
        params = self.film_gen(context)
        while params.dim() < x.dim():
            params = params.unsqueeze(1)
        gamma, beta = params.chunk(2, dim=-1)
        out = F.gelu(out * (1.0 + gamma) + beta)

        return residual + self.dropout(out)

class FiLM_MLP(nn.Module):
    def __init__(self, embed_dim, cond_dim):
        super().__init__()
        self.layer1 = FiLMLayer(embed_dim, cond_dim)
        self.layer2 = FiLMLayer(embed_dim, cond_dim)
        self.layer3 = FiLMLayer(embed_dim, cond_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, context):
        x = self.layer1(x, context)
        x = self.layer2(x, context)
        x = self.layer3(x, context)
        return self.out_proj(x)

class KroneckerNodeMLP(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        embed_dim = model_config.embed_dim
        core_size = model_config.core_size
        hidden_dim = embed_dim // 2
        
        self.iter_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.core_proj = nn.Sequential(
            nn.Linear(core_size * core_size, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.prompt_fuse = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.src_digit_emb = nn.Embedding(core_size, hidden_dim)
        self.tgt_digit_emb = nn.Embedding(core_size, hidden_dim)

        self.src_core_inject = nn.Linear(core_size, hidden_dim)
        self.tgt_core_inject = nn.Linear(core_size, hidden_dim)

        self.src_digit_mix = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.tgt_digit_mix = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.src_gru = nn.GRU(
            input_size = hidden_dim,
            hidden_size = hidden_dim // 2,
            num_layers = 2,
            batch_first = True,
            bidirectional = True
        )

        self.tgt_gru = nn.GRU(
            input_size = hidden_dim,
            hidden_size = hidden_dim // 2,
            num_layers = 2,
            batch_first = True,
            bidirectional = True
        )

        self.node_mlp = FiLM_MLP(embed_dim=embed_dim, cond_dim=embed_dim)

        self.src_proj = nn.Linear(hidden_dim, hidden_dim)
        self.tgt_proj = nn.Linear(hidden_dim, hidden_dim)

        self.src_stoch_proj = FiLM_MLP(embed_dim=hidden_dim, cond_dim=embed_dim)
        self.tgt_stoch_proj = FiLM_MLP(embed_dim=hidden_dim, cond_dim=embed_dim)

        self.stoch_bias = nn.Parameter(torch.zeros([]))
        self.stoch_temp = nn.Parameter(torch.ones([]))

        self.bilinear_W = nn.Parameter(torch.eye(hidden_dim))

        self.src_digit_proj = nn.Linear(hidden_dim, hidden_dim)
        self.tgt_digit_proj = nn.Linear(hidden_dim, hidden_dim)

    def _encode_k(self, k_tensor):
        embed_dim = self.model_config.embed_dim
        freqs = torch.exp(torch.arange(0, embed_dim, 2, device=k_tensor.device).float() * (-math.log(10000.0) / embed_dim))
        angles = k_tensor.float().unsqueeze(-1) * freqs
        raw = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.iter_proj(raw)
    
    def get_ctx(self, core_matrices, k_tensor):
        batch_size = core_matrices.size(0)
        iter_tok = self._encode_k(k_tensor)
        core_tok = self.core_proj(core_matrices.view(batch_size, -1))
        return self.prompt_fuse(torch.cat([core_tok, iter_tok], dim=-1))

    def _encode_digits(self, digit_stack, k, core_matrices):
        batch_size = digit_stack.size(0)
        num_nodes = digit_stack.size(1)
        device = digit_stack.device
        hidden_dim = self.model_config.embed_dim // 2

        batch_idx = torch.arange(batch_size, device=device).view(batch_size, 1, 1)
        src_core_feats = core_matrices[batch_idx, digit_stack, :]
        tgt_core_feats = core_matrices.transpose(1,2)[batch_idx, digit_stack, :]

        src_embs = self.src_digit_emb(digit_stack) + self.src_core_inject(src_core_feats)
        tgt_embs = self.tgt_digit_emb(digit_stack) + self.tgt_core_inject(tgt_core_feats)

        src_embs = src_embs + self.src_digit_mix(src_embs)
        tgt_embs = tgt_embs + self.tgt_digit_mix(tgt_embs)

        flat_src_seq = src_embs.view(-1, k, hidden_dim)
        flat_tgt_seq = tgt_embs.view(-1, k, hidden_dim)

        out_src, hidden_src = self.src_gru(flat_src_seq)
        out_tgt, hidden_tgt = self.tgt_gru(flat_tgt_seq)

        src_h = torch.cat([hidden_src[-2], hidden_src[-1]], dim=-1)
        tgt_h = torch.cat([hidden_tgt[-2], hidden_tgt[-1]], dim=-1)

        node_hidden = torch.cat([src_h, tgt_h], dim=-1)
        node_embs = node_hidden.view(batch_size, num_nodes, self.model_config.embed_dim)

        src_digits = out_src.view(batch_size, num_nodes, k, hidden_dim)
        tgt_digits = out_tgt.view(batch_size, num_nodes, k, hidden_dim)

        return node_embs, src_digits, tgt_digits

    def forward_indexed(self, core_matrices, k_tensor, node_indices):
        k = int(k_tensor.max().item())
        core_size = self.model_config.core_size
        powers = core_size ** torch.arange(k, device=node_indices.device)
        digits = (node_indices.unsqueeze(-1) // powers) % core_size
        return self.forward_from_digits(core_matrices, k_tensor, digits)

    def forward_from_digits(self, core_matrices, k_tensor, digit_sequences):
        k = int(k_tensor.max().item())
        context = self.get_ctx(core_matrices, k_tensor)
        node_embs, src_digits, tgt_digits = self._encode_digits(digit_sequences, k, core_matrices)

        return self.node_mlp(node_embs, context), src_digits, tgt_digits
