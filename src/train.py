"""Training one model: train_model() and the helpers it uses."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset

from src.dataset import (SegmentationDataset, build_train_transform,
                         MODALITY_CHANNELS, ORIENTATION_MODALITIES, group_of)
from src.evaluate import evaluate_model
from src.experiment_utils import create_run_dir
from src.history_plots import plot_training_history
from src.losses import DiceLoss, LOSSES
from src.model import build_model, get_device

EULER_NAMES = ("Euler φ1", "Euler Φ", "Euler φ2")
# titles of the input columns in predictions.png
CHANNEL_NAMES = {
    "stacked": ("Input IQ", "Input ADP"),
    "mis": ("Misorientation",),
    "euler": EULER_NAMES,
    "mis_adp": ("Misorientation", "ADP"),
    "euler_adp": EULER_NAMES + ("ADP",),
}


# ------------------------------------------------------------------ building blocks
def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over loader. Trains if an optimizer is given. Returns the mean loss per crop."""
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    with torch.set_grad_enabled(is_training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            loss = criterion(model(images), masks)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def build_optimizer(name, params, learning_rate, momentum=0.9, beta2=0.999):
    """momentum is beta1 for Adam/AdamW. beta2 is alpha for RMSprop (not used by SGD)."""
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=learning_rate, betas=(momentum, beta2))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=learning_rate, betas=(momentum, beta2))
    if name == "sgd":
        return torch.optim.SGD(params, lr=learning_rate, momentum=momentum)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=learning_rate, momentum=momentum, alpha=beta2)
    raise ValueError(f"Unknown optimizer: {name}. Choose from adam, adamw, sgd, rmsprop.")


def build_criterion(loss, pos_weight_value, device):
    """Weighted sum of Dice and BCE, with the weights from LOSSES[loss]."""
    w_dice, w_bce, _ = LOSSES[loss]
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value]).to(device))
    dice_loss = DiceLoss()

    def criterion(outputs, masks):
        total = 0.0
        if w_bce:
            total = total + w_bce * bce_loss(outputs, masks)
        if w_dice:
            total = total + w_dice * dice_loss(outputs, masks)
        return total
    return criterion


def build_scheduler(optimizer, use_lr_scheduler, lr_milestones):
    """Halves the learning rate after the given epochs (lr_milestones), or when the
    loss stops improving for 6 epochs (ReduceLROnPlateau). None = constant."""
    if not use_lr_scheduler:
        return None
    if lr_milestones is not None:
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=sorted(int(m) for m in lr_milestones), gamma=0.5)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6)


def split_dataset(dataset, split_indices, test_groups, val_groups, group_by, train_frac, val_frac):
    """Returns (train_idx, val_idx, test_idx), in this order of priority:
    split_indices as given / whole maps from test_groups and val_groups / random crops."""
    if split_indices is not None:
        train_idx = list(split_indices.get("train", []))
        val_idx = list(split_indices.get("val", []))
        test_idx = list(split_indices.get("test", []))
        if set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx):
            raise ValueError("split_indices: a crop is in more than one of train/val/test")
        if not train_idx:
            raise ValueError("split_indices: empty training set")
        return train_idx, val_idx, test_idx

    if test_groups is not None:
        # split by map: no crop of a test/val map is used for training
        groups = [group_of(s["map_key"], group_by) for s in dataset.samples]
        test_set, val_set = set(test_groups), set(val_groups or [])
        if test_set & val_set:
            raise ValueError(f"A group is in both test and val: {test_set & val_set}")
        test_idx = [i for i, g in enumerate(groups) if g in test_set]
        val_idx = [i for i, g in enumerate(groups) if g in val_set]
        train_idx = [i for i, g in enumerate(groups) if g not in test_set | val_set]
        if (test_groups and not test_idx) or not val_idx or not train_idx:   # test_groups=[]: no test set
            raise ValueError(f"Empty split (train {len(train_idx)}, val {len(val_idx)}, "
                             f"test {len(test_idx)}). Groups found: {sorted(set(groups))}")
        return train_idx, val_idx, test_idx

    # random crops, always the same split (seed 42)
    n = len(dataset)
    n_train, n_val = int(n * train_frac), int(n * val_frac)
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
    return indices[:n_train], indices[n_train:n_train + n_val], indices[n_train + n_val:]


# ------------------------------------------------------------------ saving results
def save_run_params(run_dir, params):
    """Writes the settings of the run to params.csv."""
    with open(run_dir / "params.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value"])
        for key, value in params.items():
            writer.writerow([key, value])


def write_history_csv(path, history, best, test, metric):
    """history.csv: one row per epoch, then the best epoch and the test scores."""
    with open(path, "w") as f:
        f.write(f"train_loss,val_loss,val_{metric},lr\n")
        for train_loss, val_loss, val_score, lr in history:
            f.write(f"{train_loss},{val_loss},{val_score},{lr}\n")
        f.write(f"\nbest_train_loss,best_val_loss,best_val_{metric}")
        f.write(f"\n{best[0]},{best[1]},{best[2]}\n")
        f.write(f"\ntest_loss,test_{metric}")
        f.write(f"\n{test[0]},{test[1]}")


def save_predicted_masks(model, dataset, device, output_dir, idx_to_split=None):
    """Saves the predicted mask of every crop (black lines on white, same name as the crop).
    idx_to_split {index: "train"/"val"/"test"} puts each one in a subfolder per split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i, sample in enumerate(dataset.samples):
            image, _ = dataset[i]
            pred = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred_mask = (pred > 0.5).float().squeeze().cpu().numpy()
            out_img = ((1 - pred_mask) * 255).astype("uint8")     # boundary = black

            if idx_to_split is not None:
                folder = output_dir / idx_to_split.get(i, "not_used")
                folder.mkdir(parents=True, exist_ok=True)
            else:
                folder = output_dir
            Image.fromarray(out_img).save(folder / sample["name"])


def plot_prediction_grid(model, dataset, device, save_path, num_samples=6,
                         channel_names=("Input image",)):
    """One row per crop: every input channel, the ground truth and the prediction."""
    num_samples = min(num_samples, len(dataset))
    n_in = len(channel_names)
    fig, axes = plt.subplots(num_samples, n_in + 2, figsize=(3 * (n_in + 2), 3 * num_samples))
    if num_samples == 1:
        axes = axes[None, :]                # keep axes 2D

    for c, name in enumerate(channel_names):
        axes[0, c].set_title(name)
    axes[0, n_in].set_title("Ground truth mask")
    axes[0, n_in + 1].set_title("Predicted mask")

    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            image, gt_mask = dataset[i]
            pred = (torch.sigmoid(model(image.unsqueeze(0).to(device))) > 0.5).float()
            gt_np = gt_mask.squeeze(0).numpy()
            pred_np = pred.squeeze(0).squeeze(0).cpu().numpy()

            for c in range(n_in):
                axes[i, c].imshow(image[c].numpy(), cmap="gray")
            # 1 - mask, so the lines are black on white like the originals
            axes[i, n_in].imshow(1 - gt_np, cmap="gray", vmin=0, vmax=1)
            axes[i, n_in + 1].imshow(1 - pred_np, cmap="gray", vmin=0, vmax=1)
            for ax in axes[i]:
                ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ training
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
    """Trains one model and saves everything in its run folder (params.csv, best_unet.pth,
    history.csv, training_history.png, predictions.png, predicted_label/).

    Data
        modality        see SegmentationDataset (iq, adp, both, stacked, mis, euler, ...)
        orientation_dir folder with the .npy crops (default: "orientation" next to image_dir)
    Split (the first one given is used)
        split_indices   {"train": [...], "val": [...], "test": [...]} dataset indices.
                        If "val" is empty the model after the last epoch is kept.
        test_groups,    whole maps for test / validation, the rest is training.
        val_groups      group_by "map" or "location" (all magnifications of one place)
        train_frac,     otherwise a random split of the crops
        val_frac
    Training
        loss            "dice_bce" (1*Dice + 0.001*BCE), "bce" (weighted BCE) or
                        "dice_bce_equal" (0.5/0.5). pos_weight_value weights the boundary class.
        momentum, beta2 beta1/beta2 for Adam(W); momentum/alpha for RMSprop
        lr_milestones   halve the LR after these epochs instead of ReduceLROnPlateau
        seed            fixes the model initialisation and batch order
    Evaluation
        metric          "boundary_f1" or "dice"; the best epoch is chosen by it
        extra_test_splits  {name: [indices]} evaluated at the end, saved in extra_test_scores.csv
    Output
        run_dir         folder to use (default: a new experiments_dir/<date>/run<N>/)

    Returns (run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score).
    """
    if seed is not None:
        torch.manual_seed(seed)
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {list(LOSSES)}, got {loss!r}")
    if metric not in ("boundary_f1", "dice"):
        raise ValueError(f"metric must be 'boundary_f1' or 'dice', got {metric!r}")

    # run folder and settings
    if run_dir is None:
        run_dir = create_run_dir(experiments_dir)
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = run_dir / "best_unet.pth"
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

    # data
    # two copies of the dataset: with augmentation (training) and without (val/test)
    # orientation inputs are angles, so they only get flips/rotations
    aug = (build_train_transform(geometric_only=modality in ORIENTATION_MODALITIES)
           if use_augmentation else None)
    train_dataset = SegmentationDataset(image_dir, mask_dir, transform=aug, modality=modality,
                                        orientation_dir=orientation_dir)
    plain_dataset = SegmentationDataset(image_dir, mask_dir, transform=None, modality=modality,
                                        orientation_dir=orientation_dir)

    train_idx, val_idx, test_idx = split_dataset(plain_dataset, split_indices, test_groups,
                                                 val_groups, group_by, train_frac, val_frac)
    if verbose:
        print(f"Dataset size: {len(plain_dataset)}, train={len(train_idx)}, "
              f"val={len(val_idx)}, test={len(test_idx)}")

    # which split every crop is in, for the predicted_label/ subfolders
    idx_to_split = {i: "train" for i in train_idx}
    idx_to_split.update({i: "val" for i in val_idx})
    idx_to_split.update({i: "test" for i in test_idx})
    for name, idx in (extra_test_splits or {}).items():
        if ":" not in name:                 # e.g. a held-out map, saved in predicted_label/<name>/
            for i in idx:
                idx_to_split.setdefault(i, name)

    train_set = Subset(train_dataset, train_idx)
    val_set = Subset(plain_dataset, val_idx)
    test_set = Subset(plain_dataset, test_idx)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    # model, loss, optimizer
    model = build_model(train_dataset.in_channels).to(device)
    criterion = build_criterion(loss, pos_weight_value, device)
    optimizer = build_optimizer(optimizer_name, model.parameters(), learning_rate,
                                momentum=momentum, beta2=beta2)
    scheduler = build_scheduler(optimizer, use_lr_scheduler, lr_milestones)

    # training loop
    best_val_loss, best_val_score, best_train_loss = float("inf"), -1.0, float("inf")
    history = []                            # (train_loss, val_loss, val_score, lr) per epoch

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]      # before the scheduler can lower it
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        if val_idx:
            val_loss, val_score = evaluate_model(model, val_loader, criterion, device,
                                                 metric=metric, tolerance=tolerance)
        else:
            val_loss = val_score = float("nan")

        # cap the loss at 1, so the first epochs don't ruin the plots
        train_loss = min(train_loss, 1)
        val_loss = min(val_loss, 1)

        # update the learning rate
        if isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR):
            scheduler.step()
        elif scheduler is not None:
            scheduler.step(val_loss if val_idx else train_loss)   # no val set: follow the train loss
        history.append((train_loss, val_loss, val_score, current_lr))

        if verbose:
            print(f"Epoch {epoch:3d}/{num_epochs} | train loss: {train_loss:.4f} | "
                  f"val loss: {val_loss:.4f} | val {metric}: {val_score:.4f} | lr: {current_lr:.2e}")

        # keep the best epoch (or the last one if there is no validation set)
        if not val_idx:
            best_val_loss, best_val_score, best_train_loss = val_loss, val_score, train_loss
            if epoch == num_epochs:
                torch.save(model.state_dict(), checkpoint_path)
        elif val_score > best_val_score:
            best_val_loss, best_val_score, best_train_loss = val_loss, val_score, train_loss
            torch.save(model.state_dict(), checkpoint_path)
            if verbose:
                print(f"  saved new best model (val {metric} {val_score:.4f})")

    # test the kept model once
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    if test_idx:
        test_loss, test_score = evaluate_model(model, test_loader, criterion, device,
                                               metric=metric, tolerance=tolerance)
    else:
        test_loss = test_score = float("nan")
    if verbose:
        print(f"Test loss: {test_loss:.4f} | Test {metric}: {test_score:.4f}")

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

    # save history and figures
    if save_history:
        history_path = run_dir / "history.csv"
        write_history_csv(history_path, history, (best_train_loss, best_val_loss, best_val_score),
                          (test_loss, test_score), metric)
        if verbose:
            print(f"Saved training history to {history_path}")

    if save_visualizations:
        plot_training_history(history, run_dir / "training_history.png", metric=metric)
        if test_idx or val_idx:             # nothing to show if every crop was used for training
            plot_prediction_grid(model, test_set if test_idx else val_set, device,
                                 run_dir / "predictions.png", num_samples=num_prediction_samples,
                                 channel_names=CHANNEL_NAMES.get(modality, (f"Input image ({modality})",)))
        save_predicted_masks(model, plain_dataset, device, run_dir / "predicted_label", idx_to_split)
        if verbose:
            print(f"Saved training_history.png, predictions.png, and predicted_label/ to {run_dir}")

    return run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score
