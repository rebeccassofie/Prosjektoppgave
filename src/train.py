import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from PIL import Image
import segmentation_models_pytorch as smp

from src.experiment_utils import create_run_dir
from src.model import UNet
from src.dataset import (SegmentationDataset, build_train_transform,
                         MODALITY_CHANNELS, ORIENTATION_MODALITIES, location_key)
from src.losses import DiceLoss
from src.evaluate import evaluate_model


# loss name -> (Dice weight, BCE weight, description); BCE always uses pos_weight
LOSSES = {
    "dice_bce": (1.0, 0.001, "1*Dice + 0.001*BCE"),
    "bce": (0.0, 1.0, "weighted BCE"),
    "dice_bce_equal": (0.5, 0.5, "0.5*Dice + 0.5*BCE"),
}


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    with torch.set_grad_enabled(is_training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def group_of(map_key, group_by="location"):
    """The cross-validation group a crop belongs to: its scan ("map") or its
    <sample>_<location> ("location", so magnifications of one place stay together)."""
    if group_by == "map":
        return map_key
    if group_by == "location":
        return location_key(map_key)
    raise ValueError(f"group_by must be 'map' or 'location', got {group_by!r}")


def build_model(in_channels, encoder_weights="imagenet"):
    """The network used everywhere. Change the architecture HERE only; scripts that load a
    trained model (scripts/holdout_cv.py) call this with encoder_weights=None."""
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


def build_optimizer(name, params, learning_rate, momentum=0.9, beta2=0.999):
    """
    momentum: beta1 for Adam/AdamW, `momentum` for SGD and RMSprop.
    beta2:    beta2 for Adam/AdamW, `alpha` for RMSprop (not used by SGD).
    """
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=learning_rate, betas=(momentum, beta2))
    elif name == "adamw":
        return torch.optim.AdamW(params, lr=learning_rate, betas=(momentum, beta2))
    elif name == "sgd":
        return torch.optim.SGD(params, lr=learning_rate, momentum=momentum)
    elif name == "rmsprop":
        return torch.optim.RMSprop(params, lr=learning_rate, momentum=momentum, alpha=beta2)
    else:
        raise ValueError(f"Unknown optimizer: {name}. Choose from adam, adamw, sgd, rmsprop.")


def save_run_params(run_dir, params):
    """Writes every hyperparameter actually used for this run to params.csv."""
    with open(run_dir / "params.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value"])
        for key, value in params.items():
            writer.writerow([key, value])


def save_predicted_masks(model, dataset, device, output_dir, idx_to_split=None):
    """Runs inference over every sample in dataset and saves the predicted
    mask, using the same filename as the original image crop.

    idx_to_split: optional {index: "train"|"val"|"test"} mapping (built
    from the same train_idx/val_idx/test_idx used to split the data).
    When given, each prediction is saved into a train/, val/, or test/
    subfolder of output_dir instead of one flat folder, so it's clear
    which split each predicted mask actually came from."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i, sample in enumerate(dataset.samples):
            image, _ = dataset[i]
            pred = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred_mask = (pred > 0.5).float().squeeze().cpu().numpy()

            # 1 = boundary line, 0 = background -- invert back to
            # white-background/black-line, matching the original masks.
            out_img = ((1 - pred_mask) * 255).astype("uint8")
            filename = sample["name"]

            if idx_to_split is not None:
                split_dir = output_dir / idx_to_split.get(i, "not_used")
                split_dir.mkdir(parents=True, exist_ok=True)
                save_path = split_dir / filename
            else:
                save_path = output_dir / filename

            Image.fromarray(out_img).save(save_path)


def plot_training_history(history, save_path, metric="boundary_f1"):
    train_losses, val_losses, val_scores, lrs = zip(*history)
    epochs = range(1, len(train_losses) + 1)
    metric_label = "boundary F1" if metric == "boundary_f1" else "Dice"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))

    ax1.plot(epochs, train_losses, marker="o", label="Train loss")
    ax1.plot(epochs, val_losses, marker="o", label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss per epoch")
    ax1.set_ylim(top=1.0) #avoid ugly val loss plot
    ax1.legend()

    ax2.plot(epochs, val_scores, marker="o", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(f"Validation {metric_label} score")
    ax2.set_title(f"Validation {metric_label} score per epoch")

    ax3.plot(epochs, lrs, marker="o", color="purple")
    ax3.set_yscale("log")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning rate")
    ax3.set_title("Learning rate per epoch")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_prediction_grid(model, dataset, device, save_path, num_samples=6,
                         channel_names=("Input image",)):
    """One row per sample: every input channel, then ground truth, then
    prediction. channel_names labels the input columns."""
    num_samples = min(num_samples, len(dataset))
    n_in = len(channel_names)
    n_cols = n_in + 2
    fig, axes = plt.subplots(num_samples, n_cols, figsize=(3 * n_cols, 3 * num_samples))
    if num_samples == 1:
        axes = axes[None, :]  # keep indexing consistent for the single-sample case

    for c, name in enumerate(channel_names):
        axes[0, c].set_title(name)
    axes[0, n_in].set_title("Ground truth mask")
    axes[0, n_in + 1].set_title("Predicted mask")

    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            image, gt_mask = dataset[i]
            pred = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred_mask = (pred > 0.5).float()

            # image is (C, H, W): one grayscale panel per channel
            gt_np = gt_mask.squeeze(0).numpy()
            pred_np = pred_mask.squeeze(0).squeeze(0).cpu().numpy()

            for c in range(n_in):
                axes[i, c].imshow(image[c].numpy(), cmap="gray")
            # invert so lines display as black-on-white, like the originals
            axes[i, n_in].imshow(1 - gt_np, cmap="gray", vmin=0, vmax=1)
            axes[i, n_in + 1].imshow(1 - pred_np, cmap="gray", vmin=0, vmax=1)
            for ax in axes[i]:
                ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train_model(image_dir="datasets/cropped/SDA", mask_dir="datasets/cropped/PGs",
                 orientation_dir=None,
                 learning_rate=0.0003, pos_weight_value=3.0, batch_size=16,
                 num_epochs=80, experiments_dir="experiments/training",
                 num_prediction_samples=6,
                 save_history=True, verbose=True, use_augmentation=True,
                 optimizer_name="adamw", train_frac=0.8, val_frac=0.1,
                 modality="both", metric="boundary_f1", tolerance=3,
                 momentum=0.9, beta2=0.95,
                 save_visualizations=True, use_lr_scheduler=True,
                 test_groups=None, val_groups=None, group_by="location", seed=None,
                 run_dir=None, split_indices=None, lr_milestones=None, extra_test_splits=None,
                 loss="dice_bce"):
    """Trains a UNet with the given hyperparameters.

    Every call creates a new run directory at
    experiments_dir/<mm.dd.yy>/run<N>/, and saves everything from that run
    into it: params.csv (the actual hyperparameters used), the best
    checkpoint, history.csv, training_history.png, predictions.png, and a
    predicted_label/ folder with every predicted mask.

    train_frac / val_frac are fractions of the total dataset (default 80%/10%,
    with the remaining 10% used as the test set).

    modality selects which crops are used for training:
    "both" (default), "iq", "adp", "stacked" (iq and adp of the same
    location as two input channels), or the orientation modalities "mis" (1),
    "euler" (3), "mis_adp" (2), "euler_adp" (4 channels)
    -- see src/dataset.py. For those only flips/rotations are used as augmentation.

    orientation_dir is the folder with the euler/mis .npy crops (default: the
    "orientation" folder next to image_dir). Only used by the orientation modalities.

    metric selects the validation/test score: "boundary_f1" (default; ignores
    line thickness and allows a `tolerance`-pixel shift) or "dice" (pixel
    Dice). The best checkpoint is chosen by this score.

    momentum is beta1 for Adam/AdamW and `momentum` for SGD/RMSprop; beta2 is
    beta2 for Adam/AdamW and `alpha` for RMSprop (unused for SGD).

    test_groups / val_groups: split by SCAN instead of by random crops (used by
    scripts/cross_validate.py). Give lists of group names; every crop whose group is in
    test_groups goes to test, in val_groups to validation, and all other crops to training.
    group_by="location" groups by <sample>_<location> (scans of the same place at different
    magnifications stay together), group_by="map" by <sample>_<location>_<mag>.
    If test_groups is None, the old random 80/10/10 split of crops is used.

    seed: if given, fixes the random model initialisation and batch order.

    run_dir: save the run in exactly this folder instead of a new
    experiments_dir/<date>/run<N>/ (used by scripts/cross_validate.py).

    loss: which loss to train with (see LOSSES):
        "dice_bce"       1 * Dice + 0.001 * BCE (Deng et al. 2018) -- pos_weight has
                         almost no effect here
        "bce"            weighted BCE only, with pos_weight on the boundary class
                         (as Chowdhury et al. 2023)
        "dice_bce_equal" 0.5 * Dice + 0.5 * BCE
    split_indices: {"train": [...], "val": [...], "test": [...]} -- use exactly these
    dataset indices (used by scripts/holdout_cv.py). Overrides test_groups and the random
    split. "val" may be empty: then there is no validation, the model after the LAST epoch
    is kept, and the LR scheduler follows the training loss instead of the validation loss.

    lr_milestones: list of epochs after which the learning rate is halved (a FIXED schedule,
    MultiStepLR) instead of ReduceLROnPlateau. Used by scripts/holdout_cv.py for the final
    models, which have no validation set. Ignored if use_lr_scheduler is False.

    extra_test_splits: {name: [dataset indices]} -- extra sets evaluated once at the end with
    the same model as the test set (e.g. a held-out map, or the test crops of each map).
    Their loss and score are written to <run_dir>/extra_test_scores.csv.

    Returns (run_dir, best_val_loss, best_val_score, best_train_loss,
    test_loss, test_score).
    """
    if seed is not None:
        torch.manual_seed(seed)
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {list(LOSSES)}, got {loss!r}")
    if metric not in ("boundary_f1", "dice"):
        raise ValueError(f"metric must be 'boundary_f1' or 'dice', got {metric!r}")

    if run_dir is None:
        run_dir = create_run_dir(experiments_dir)
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = run_dir / "best_unet.pth"
    history_path = run_dir / "history.csv"

    if verbose:
        print(f"Run directory: {run_dir}")

    save_run_params(run_dir, {
        "image_dir": image_dir, "mask_dir": mask_dir,
        "orientation_dir": ((orientation_dir or "default: 'orientation' next to image_dir")
                            if modality in ORIENTATION_MODALITIES else ""),
        "learning_rate": learning_rate, "pos_weight_value": pos_weight_value,
        "loss": f"{loss} ({LOSSES[loss][2]})",
        "batch_size": batch_size, "num_epochs": num_epochs,
        "use_augmentation": use_augmentation, "optimizer_name": optimizer_name,
        "momentum": momentum, "beta2": beta2 if optimizer_name.lower() != "sgd" else "",
        "train_frac": train_frac, "val_frac": val_frac, "modality": modality,
        "in_channels": MODALITY_CHANNELS[modality],
        "metric": metric, "tolerance": tolerance if metric == "boundary_f1" else "",
        "use_lr_scheduler": use_lr_scheduler,
        "lr_schedule": ("none" if not use_lr_scheduler
                        else f"halve after epochs {list(lr_milestones)}" if lr_milestones is not None
                        else "ReduceLROnPlateau(factor 0.5, patience 6)"),
        "split": ("explicit indices" if split_indices is not None
                  else "by " + group_by if test_groups is not None else "random crops"),
        "test_groups": " ".join(test_groups) if test_groups else "",
        "val_groups": " ".join(val_groups) if val_groups else "",
        "seed": "" if seed is None else seed,
    })

    device = get_device()
    if verbose:
        print("Using device:", device)

    # orientation inputs are angles, so they only get flips/rotations (no brightness/gamma)
    aug = (build_train_transform(geometric_only=modality in ORIENTATION_MODALITIES)
           if use_augmentation else None)
    train_dataset = SegmentationDataset(image_dir, mask_dir, transform=aug, modality=modality,
                                        orientation_dir=orientation_dir)
    plain_dataset = SegmentationDataset(image_dir, mask_dir, transform=None, modality=modality,
                                        orientation_dir=orientation_dir)

    n = len(plain_dataset)
    if split_indices is not None:
        # exact split given by the caller (e.g. held-out test crops + one validation map)
        train_idx = list(split_indices.get("train", []))
        val_idx = list(split_indices.get("val", []))
        test_idx = list(split_indices.get("test", []))
        if set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx):
            raise ValueError("split_indices: a crop is in more than one of train/val/test")
        if not train_idx:
            raise ValueError("split_indices: empty training set")
    elif test_groups is not None:
        # split by scan: no crop from a test/val scan is ever used for training
        groups = [group_of(s["map_key"], group_by) for s in plain_dataset.samples]
        test_set_g, val_set_g = set(test_groups), set(val_groups or [])
        if test_set_g & val_set_g:
            raise ValueError(f"A group is in both test and val: {test_set_g & val_set_g}")
        test_idx = [i for i, g in enumerate(groups) if g in test_set_g]
        val_idx = [i for i, g in enumerate(groups) if g in val_set_g]
        train_idx = [i for i, g in enumerate(groups) if g not in test_set_g | val_set_g]
        if (test_groups and not test_idx) or not val_idx or not train_idx:   # test_groups=[] -> no test set
            raise ValueError(f"Empty split (train {len(train_idx)}, val {len(val_idx)}, "
                             f"test {len(test_idx)}). Groups found: {sorted(set(groups))}")
    else:
        train_split = int(n * train_frac)
        val_split = int(n * val_frac)
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
        train_idx = indices[:train_split]
        val_idx = indices[train_split:train_split + val_split]
        test_idx = indices[train_split + val_split:]

    if verbose:
        print(f"Dataset size: {n} -> train={len(train_idx)}, val={len(val_idx)}, "
              f"test={len(test_idx)}")

    idx_to_split = {}
    for i in train_idx:
        idx_to_split[i] = "train"
    for i in val_idx:
        idx_to_split[i] = "val"
    for i in test_idx:
        idx_to_split[i] = "test"
    for name, idx in (extra_test_splits or {}).items():   # e.g. a held-out map -> predicted_label/new_map/
        if ":" not in name:
            for i in idx:
                idx_to_split.setdefault(i, name)

    train_set = Subset(train_dataset, train_idx)
    val_set = Subset(plain_dataset, val_idx)
    test_set = Subset(plain_dataset, test_idx)  # never touched until final evaluation

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    #model = UNet(n_classes=1, n_channels=train_dataset.in_channels).to(device)
    model = build_model(train_dataset.in_channels).to(device)
    
    pos_weight = torch.tensor([pos_weight_value]).to(device)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight) # if weighted, use argument pos_weight=pos_weight
    dice_loss = DiceLoss()

    w_dice, w_bce, _ = LOSSES[loss]

    def criterion(outputs, masks):
        total = 0.0
        if w_bce:
            total = total + w_bce * bce_loss(outputs, masks)
        if w_dice:
            total = total + w_dice * dice_loss(outputs, masks)
        return total

    optimizer = build_optimizer(optimizer_name, model.parameters(), learning_rate,
                                momentum=momentum, beta2=beta2)

    scheduler = None
    if use_lr_scheduler and lr_milestones is not None:
        # fixed schedule: halve the learning rate after the given epochs
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=sorted(int(m) for m in lr_milestones), gamma=0.5)
    elif use_lr_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6
        )

    best_val_loss = float("inf")
    best_val_score = -1.0
    best_train_loss = float("inf")
    history = []

    for epoch in range(1, num_epochs + 1):
        # LR used for this epoch (read before the scheduler may lower it)
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        # loss and score in a single pass over the validation set (if there is one)
        if val_idx:
            val_loss, val_score = evaluate_model(model, val_loader, criterion, device,
                                                 metric=metric, tolerance=tolerance)
        else:
            val_loss = val_score = float("nan")

        #to avoid ugly plots
        if train_loss > 1:
            train_loss = 1
        if val_loss > 1:
            val_loss = 1

        if isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR):
            scheduler.step()                      # fixed schedule: only counts epochs
        elif scheduler is not None:
            # no validation set: the scheduler follows the training loss instead
            scheduler.step(val_loss if val_idx else train_loss)
        history.append((train_loss, val_loss, val_score, current_lr))

        if verbose:
            print(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"train loss: {train_loss:.4f} | "
                f"val loss: {val_loss:.4f} | "
                f"val {metric}: {val_score:.4f} | "
                f"lr: {current_lr:.2e}"
            )

        if not val_idx:
            # no validation set: keep the model after the last epoch
            best_val_loss, best_val_score, best_train_loss = val_loss, val_score, train_loss
            if epoch == num_epochs:
                torch.save(model.state_dict(), checkpoint_path)
        elif val_score > best_val_score:
            best_val_score = val_score
            best_val_loss = val_loss
            best_train_loss = train_loss
            torch.save(model.state_dict(), checkpoint_path)
            if verbose:
                print(f"  -> saved new best model (val {metric} {val_score:.4f})")

    # Final, one-time evaluation on the held-out test set using the best
    # checkpoint (selected via validation, never touched by test data).
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    if test_idx:
        test_loss, test_score = evaluate_model(model, test_loader, criterion, device,
                                               metric=metric, tolerance=tolerance)
    else:                                       # no test set (e.g. grid search with test_groups=[])
        test_loss = test_score = float("nan")

    if verbose:
        print(f"Test loss: {test_loss:.4f} | Test {metric}: {test_score:.4f}")

    # extra evaluation sets (same model, evaluated once)
    if extra_test_splits:
        with open(run_dir / "extra_test_scores.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "n_crops", "loss", metric])
            for name, idx in extra_test_splits.items():
                if not idx:
                    continue
                loader = DataLoader(Subset(plain_dataset, list(idx)), batch_size=batch_size)
                e_loss, e_score = evaluate_model(model, loader, criterion, device,
                                                 metric=metric, tolerance=tolerance)
                writer.writerow([name, len(idx), e_loss, e_score])
                if verbose:
                    print(f"{name}: loss {e_loss:.4f} | {metric} {e_score:.4f}")

    if save_history:
        with open(history_path, "w") as f:
            f.write(f"train_loss,val_loss,val_{metric},lr\n")
            for train_loss, val_loss, val_score, lr in history:
                f.write(f"{train_loss},{val_loss},{val_score},{lr}\n")
            f.write(f"\nbest_train_loss,best_val_loss,best_val_{metric}")
            f.write(f"\n{best_train_loss},{best_val_loss},{best_val_score}\n")
            f.write(f"\ntest_loss,test_{metric}")
            f.write(f"\n{test_loss},{test_score}")
        if verbose:
            print(f"Saved training history to {history_path}")

    if save_visualizations:
        # Reuses the same best-checkpoint model already in memory, no need
        # to reload it a second time.
        plot_training_history(history, run_dir / "training_history.png", metric=metric)
        euler_names = ("Euler φ1", "Euler Φ", "Euler φ2")
        channel_names = {"stacked": ("Input IQ", "Input ADP"),
                         "mis": ("Misorientation",), "euler": euler_names,
                         "mis_adp": ("Misorientation", "ADP"),
                         "mispag": ("Misorientation 20-47°",),
                         "mispag_adp": ("Misorientation 20-47°", "ADP"),
                         "euler_adp": euler_names + ("ADP",),
                         }.get(modality, (f"Input image ({modality})",))
        if test_idx or val_idx:   # nothing to show if the model was trained on all crops
            plot_prediction_grid(model, test_set if test_idx else val_set, device,  # test if there is one
                                  run_dir / "predictions.png",
                                  num_samples=num_prediction_samples,
                                  channel_names=channel_names)
        save_predicted_masks(model, plain_dataset, device, run_dir / "predicted_label", idx_to_split)

        if verbose:
            print(f"Saved training_history.png, predictions.png, and predicted_label/ to {run_dir}")

    return run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score