"""The network and the device to run it on. Change the architecture here only."""
import segmentation_models_pytorch as smp
import torch


def build_model(in_channels, encoder_weights="imagenet"):
    """UNet++ with a ResNet18 encoder and one output channel (boundary / not boundary).
    Use encoder_weights=None when loading a trained model."""
    return smp.UnetPlusPlus(
        encoder_name="resnet18",
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,
    )


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
