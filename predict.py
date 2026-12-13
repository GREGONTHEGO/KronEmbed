import math
import torch
import torch.nn.functional as F


def stochastic_log_probs(model, src, tgt, k):
    interaction = ((src @ model.bilinear_W) * tgt).sum(-1)
    interaction = interaction / math.sqrt(src.size(-1))
    temperature = F.softplus(model.stoch_temp) + 0.1
    return -F.softplus(interaction * temperature + model.stoch_bias) / temperature * k


def deterministic_probs(src, tgt, logit_scale):
    scale = torch.clamp(torch.exp(logit_scale), max=100.0)
    return torch.sigmoid(F.cosine_similarity(src, tgt, dim=-1) * scale)
