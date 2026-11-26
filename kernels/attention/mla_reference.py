"""Independent Torch oracle for group-scaled FP8 probability rounding."""

def quantized_decode(inputs, *, tokens, splits, shift=7):
    import torch

    q = inputs.q_native[:, :, 0].float()
    raw, scales = inputs.k_native[:, 0], inputs.k_scales[:, 0]
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    nibbles = levels[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
    scale = torch.exp2(scales.float() - 127)
    latent = nibbles * scale.repeat_interleave(32, dim=-1)
    logits = (q @ latent.transpose(-1, -2)) * q.shape[-1] ** -0.5
    group_values = nibbles.unflatten(-1, (-1, 32))
    partial, logsum = [], []
    length = logits.shape[-1] // splits

    for begin in range(0, logits.shape[-1], length):
        numerator = torch.zeros_like(q)
        maximum = torch.full_like(q[..., :1], -torch.inf)
        denominator = torch.zeros_like(maximum)
        for lo in range(begin, begin + length, tokens):
            hi = lo + tokens
            scores = logits[..., lo:hi]
            next_max = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            factor = torch.exp(maximum - next_max)
            p = torch.exp(scores - next_max)
            scaled = p.unsqueeze(-1) * scale[:, None, lo:hi, :] * (2 ** shift)
            rounded = scaled.clamp_max(448).to(torch.float8_e4m3fn).float() / (2 ** shift)
            chunk = torch.einsum("bhtg,btgc->bhgc", rounded, group_values[:, lo:hi]).flatten(-2)
            numerator = numerator * factor + chunk
            denominator = denominator * factor + p.sum(dim=-1, keepdim=True)
            maximum = next_max
        partial.append(numerator / denominator)
        logsum.append(maximum + denominator.log())

    weights = torch.stack(logsum).softmax(dim=0)
    return (torch.stack(partial) * weights).sum(dim=0).unsqueeze(2).bfloat16()
