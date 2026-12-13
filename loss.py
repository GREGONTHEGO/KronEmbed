import torch
import torch.nn.functional as F
import math
from sample import sample_digit_pairs, forward_and_split, log_targets_from_digits
from predict import deterministic_probs, stochastic_log_probs

def _digit_loss_stoch(model, src_digits, tgt_digits, log_targets, loss_settings):
    digit_src = model.src_digit_proj(src_digits)
    digit_tgt = model.tgt_digit_proj(tgt_digits)
    per_digit_dot = (digit_src * digit_tgt).sum(-1) / math.sqrt(digit_src.size(-1))
    pred_log_probs = -F.softplus(per_digit_dot).sum(-1)

    denom = torch.sqrt(log_targets ** 2 + loss_settings['digit_tau'] ** 2)
    raw_err = (pred_log_probs - log_targets) / denom
    return F.smooth_l1_loss(raw_err, torch.zeros_like(raw_err),
                            beta=loss_settings['smooth_l1_beta'], reduction='none')

def _digit_loss_det(model, src_digits, tgt_digits, core_matrices, u_digits, v_digits):
    batch_size = core_matrices.size(0)
    batch_idx = torch.arange(batch_size, device=core_matrices.device).view(batch_size, 1, 1)
    per_digit_targets = core_matrices[batch_idx, u_digits, v_digits]

    digit_src = model.src_digit_proj(src_digits)
    digit_tgt = model.tgt_digit_proj(tgt_digits)
    per_digit_logits = (digit_src * digit_tgt).sum(-1) / math.sqrt(digit_src.size(-1))

    return F.binary_cross_entropy_with_logits(per_digit_logits, per_digit_targets, reduction='mean')

def _stoch_loss(model, emb_u, emb_v, log_targets, k, loss_settings):
    target_unit = log_targets / k
    pred_unit = stochastic_log_probs(model, emb_u, emb_v, k=1)

    denom = torch.sqrt(target_unit ** 2 + loss_settings['unit_tau'] ** 2)
    raw_err = (pred_unit - target_unit) / denom
    per_sample = F.smooth_l1_loss(raw_err, torch.zeros_like(raw_err),
                                  beta=loss_settings['smooth_l1_beta'], reduction='none')

    weighted = per_sample * _bucket_weights(log_targets, loss_settings['bucket_bounds']) * loss_settings['global_loss_scale']
    return weighted.mean()

def _det_loss(emb_u, emb_v, log_targets, alpha, beta, logit_scale, loss_settings):
    probs = deterministic_probs(emb_u, emb_v, logit_scale)
    safe = torch.clamp(probs, 1e-7, 1 - 1e-7)
    targets = torch.clamp(torch.exp(log_targets), 0.0, 1.0)

    bce_loss = F.binary_cross_entropy(safe, targets, reduction='mean')

    tp = (probs * targets).sum()
    fp = (probs * (1 - targets)).sum()
    fn = ((1 - probs) * targets).sum()
    tversky = 1.0 - (tp + 1e-6) / (tp + alpha * fp + beta * fn + 1e-6)

    return (bce_loss + tversky) * loss_settings['global_loss_scale']

def calc_universal_loss(model, core_matrices, k_tensor, k, is_stochastic, settings, alpha=0.5, beta=0.5):
    loss_settings = settings['loss']
    sampling_settings = settings['sampling']
    core_size = core_matrices.size(1)
    device = core_matrices.device
    max_pairs = sampling_settings['max_pairs_stoch'] if is_stochastic else sampling_settings['max_pairs_det']
    num_per_group = min(max_pairs, core_size ** k)

    u_all_digits, v_all_digits = sample_digit_pairs(core_matrices, k, num_per_group, device)

    emb_u, emb_v, src_d_u, tgt_d_u, src_d_v, tgt_d_v = forward_and_split(
        model, core_matrices, k_tensor, u_all_digits, v_all_digits)

    log_fwd = log_targets_from_digits(core_matrices, u_all_digits, v_all_digits)
    log_rev = log_targets_from_digits(core_matrices, v_all_digits, u_all_digits)
    log_uu = log_targets_from_digits(core_matrices, u_all_digits, u_all_digits)
    log_vv = log_targets_from_digits(core_matrices, v_all_digits, v_all_digits)

    half_dim = emb_u.size(-1) // 2
    emb_u_src, emb_u_tgt = emb_u[:, :, :half_dim], emb_u[:, :, half_dim:]
    emb_v_src, emb_v_tgt = emb_v[:, :, :half_dim], emb_v[:, :, half_dim:]

    if is_stochastic:
        context = model.get_ctx(core_matrices, k_tensor)
        u_src = model.src_stoch_proj(emb_u_src, context)
        u_tgt = model.tgt_stoch_proj(emb_u_tgt, context)
        v_src = model.src_stoch_proj(emb_v_src, context)
        v_tgt = model.tgt_stoch_proj(emb_v_tgt, context)

        loss_fwd = _stoch_loss(model, u_src, v_tgt, log_fwd, k, loss_settings)
        loss_rev = _stoch_loss(model, v_src, u_tgt, log_rev, k, loss_settings)
        loss_uu  = _stoch_loss(model, u_src, u_tgt, log_uu, k, loss_settings)
        loss_vv  = _stoch_loss(model, v_src, v_tgt, log_vv, k, loss_settings)

        digit_fwd = _digit_loss_stoch(model, src_d_u, tgt_d_v, log_fwd, loss_settings).mean()
        digit_rev = _digit_loss_stoch(model, src_d_v, tgt_d_u, log_rev, loss_settings).mean()

    else:
        u_src = model.src_proj(emb_u_src)
        u_tgt = model.tgt_proj(emb_u_tgt)
        v_src = model.src_proj(emb_v_src)
        v_tgt = model.tgt_proj(emb_v_tgt)

        loss_fwd = _det_loss(u_src, v_tgt, log_fwd, alpha, beta, model.logit_scale, loss_settings)
        loss_rev = _det_loss(v_src, u_tgt, log_rev, alpha, beta, model.logit_scale, loss_settings)
        loss_uu  = _det_loss(u_src, u_tgt, log_uu, alpha, beta, model.logit_scale, loss_settings)
        loss_vv  = _det_loss(v_src, v_tgt, log_vv, alpha, beta, model.logit_scale, loss_settings)

        digit_fwd = _digit_loss_det(model, src_d_u, tgt_d_v, core_matrices, u_all_digits, v_all_digits)
        digit_rev = _digit_loss_det(model, src_d_v, tgt_d_u, core_matrices, v_all_digits, u_all_digits)

    pair_loss  = (loss_fwd + loss_rev) / 2.0
    loss_diag = (loss_uu + loss_vv) / 2.0

    return pair_loss + 0.1 * loss_diag + digit_fwd + digit_rev

def _bucket_weights(log_targets, bucket_bounds):
    total = log_targets.numel()
    bound_dense, bound_sparse = bucket_bounds

    dense   = log_targets > bound_dense
    sparse  = (log_targets <= bound_dense) & (log_targets > bound_sparse)
    extreme = log_targets <= bound_sparse

    active = (dense.any().float() + sparse.any().float() + extreme.any().float()).clamp(min=1.0)

    w_dense   = total / (active * (dense.sum().float() + 1.0))
    w_sparse  = total / (active * (sparse.sum().float() + 1.0))
    w_extreme = total / (active * (extreme.sum().float() + 1.0))

    return dense * w_dense + sparse * w_sparse + extreme * w_extreme
