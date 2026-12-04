"""Independent Torch oracle for FP8 latent attention."""

def quantized_fp8_latent(inputs, *, tokens, splits, gain):
    """FP32 oracle with one explicit E4M3 rounding at each online probability tile."""
    import torch

    query = inputs.q_native[:, :, 0].float()
    latent = inputs.k_native[:, 0].float()
    logits = (query @ latent.transpose(-1, -2)) * query.shape[-1] ** -0.5
    partial, logsum = [], []
    length = latent.shape[1] // splits
    for begin in range(0, latent.shape[1], length):
        numerator = torch.zeros_like(query)
        maximum = torch.full_like(query[..., :1], -torch.inf)
        denominator = torch.zeros_like(maximum)
        for lo in range(begin, begin + length, tokens):
            scores = logits[..., lo:lo + tokens]
            new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            factor = (maximum - new_max).exp()
            p = (scores - new_max).exp()
            rounded = (p * gain).to(torch.float8_e4m3fn).float() / gain
            numerator = numerator * factor + rounded @ latent[:, lo:lo + tokens]
            denominator = denominator * factor + p.sum(-1, keepdim=True)
            maximum = new_max
        partial.append(numerator / denominator)
        logsum.append(maximum + denominator.log())
    return (torch.stack(partial) * torch.stack(logsum).softmax(dim=0)).sum(0).unsqueeze(2).bfloat16()
