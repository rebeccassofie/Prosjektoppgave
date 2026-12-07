"""The network used everywhere, and the device to run it on.
Change the architecture HERE only: training (src/train.py) and prediction
(src/predict.py) both build it with build_model."""
import segmentation_models_pytorch as smp
import torch


def build_model(in_channels, encoder_weights="imagenet"):
    """Code that loads a trained model (src/predict.py) calls this with encoder_weights=None."""
    return smp.UnetPlusPlus(
        encoder_name="resnet18",      # the pretrained backbone
        encoder_weights=encoder_weights,   # use None to start from random weights
        in_channels=in_channels,      # 1-4 depending on modality
        classes=1,                    # one output: boundary / not boundary
    )


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
