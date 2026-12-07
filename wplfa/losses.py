"""Training loss (Eq. hybrid-loss) and attack objective (Eq. soft-dice)."""
import torch
import torch.nn.functional as F


def soft_dice_loss_per_sample(logits, target, smooth):
    """1 - (2*sum(y*p) + eps) / (sum(y) + sum(p) + eps), one value per sample."""
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    return 1.0 - (2.0 * inter + smooth) / (p.sum(1) + t.sum(1) + smooth)


class BCEDiceLoss(torch.nn.Module):
    def __init__(self, bce_weight, dice_weight, smooth):
        super().__init__()
        self.bw, self.dw, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dice = soft_dice_loss_per_sample(logits, target, self.smooth).mean()
        return self.bw * bce + self.dw * dice
