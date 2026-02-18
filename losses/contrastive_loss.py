import torch
import torch.nn.functional as F

def nt_xent_loss(z1, z2, temperature=0.5):
    """
    Cross-view contrastive loss.
    z1, z2: [B, D] normalized embeddings
    """

    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # [2B, D]

    sim = F.cosine_similarity(
        z.unsqueeze(1), z.unsqueeze(0), dim=2
    ) / temperature

    labels = torch.arange(B, device=z.device)
    labels = torch.cat([labels + B, labels])

    loss = F.cross_entropy(sim, labels)
    return loss
