"""Loss functions used in training."""
import torch
import torch.nn as nn

# for each loss: (Dice weight, BCE weight, description). BCE always uses pos_weight.
LOSSES = {
    "dice_bce": (1.0, 0.001, "1*Dice + 0.001*BCE"),
    "bce": (0.0, 1.0, "weighted BCE"),
    "dice_bce_equal": (0.5, 0.5, "0.5*Dice + 0.5*BCE"),
}


class DiceLoss(nn.Module):
    """Soft Dice loss, computed per image and averaged over the batch."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        # flatten each image to one row
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2 * intersection + self.smooth) / (probs.sum(dim=1) + targets.sum(dim=1) + self.smooth)
        return 1 - dice.mean()
