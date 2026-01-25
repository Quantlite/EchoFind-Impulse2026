import torch
import torch.nn.functional as F

def nt_xent_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  

    sim = torch.matmul(z, z.T) / temperature

    mask = torch.eye(2 * batch_size, device=z.device).bool()
    sim = sim.masked_fill(mask, -1e4)  

    positives = torch.cat([
        torch.diag(sim, batch_size),
        torch.diag(sim, -batch_size)
    ])

    negatives = sim
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z.device)

    logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
    loss = F.cross_entropy(logits, labels)

    return loss
