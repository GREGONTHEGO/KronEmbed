import torch


def sample_unique_group(weights, count, k, core_size, batch_size, device):
    num_candidates = count * 3
    idx = torch.multinomial(weights, num_candidates * k, replacement=True).view(batch_size, k, num_candidates)
    u_digits = (idx // core_size).permute(0, 2, 1)
    v_digits = (idx % core_size).permute(0, 2, 1)

    combined = torch.cat([u_digits, v_digits], dim=-1)
    unique_list = []
    for batch_idx in range(batch_size):
        uniq = torch.unique(combined[batch_idx], dim=0)
        u_part = uniq[:, :k]
        v_part = uniq[:, k:]
        not_self = (u_part != v_part).any(dim=1)
        uniq = uniq[not_self]
        perm = torch.randperm(uniq.size(0), device=device)
        unique_list.append(uniq[perm])

    num_pairs = min(count, *(pairs.size(0) for pairs in unique_list))
    result = torch.stack([pairs[:num_pairs] for pairs in unique_list])
    return result[:, :, :k], result[:, :, k:]


def sample_digit_pairs(core_matrices, k, num_per_group, device):
    batch_size = core_matrices.size(0)
    core_size = core_matrices.size(1)
    flat = core_matrices.view(batch_size, -1)
    u_pos, v_pos = sample_unique_group(flat + 1e-9, num_per_group, k, core_size, batch_size, device)
    u_hard, v_hard = sample_unique_group((1.0 - flat) + 1e-9, num_per_group, k, core_size, batch_size, device)
    u_mid, v_mid = sample_unique_group((1.0 - (2.0 * flat - 1.0).abs()) + 1e-9, num_per_group, k, core_size, batch_size, device)
    u_all_digits = torch.cat([u_pos, u_hard, u_mid], dim=1)
    v_all_digits = torch.cat([v_pos, v_hard, v_mid], dim=1)
    return u_all_digits, v_all_digits


def log_targets_from_digits(core_matrices, u_digits, v_digits):
    log_core = torch.log(core_matrices + 1e-9)
    batch_size = core_matrices.size(0)
    batch_idx = torch.arange(batch_size, device=core_matrices.device).view(batch_size, 1, 1)
    return log_core[batch_idx, u_digits, v_digits].sum(dim=2)

def forward_and_split(model, core_matrices, k_tensor, u_digits, v_digits):
    all_digits = torch.cat([u_digits, v_digits], dim=1)
    half = all_digits.size(1) // 2

    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=core_matrices.is_cuda):
        all_embs, src_digits, tgt_digits = model.forward_from_digits(
            core_matrices, k_tensor, all_digits)

    all_embs = all_embs.float()
    src_digits = src_digits.float()
    tgt_digits = tgt_digits.float()

    emb_u = all_embs[:, :half, :]
    emb_v = all_embs[:, half:, :]

    return (emb_u, emb_v, src_digits[:, :half], tgt_digits[:, :half], 
            src_digits[:, half:], tgt_digits[:, half:])
