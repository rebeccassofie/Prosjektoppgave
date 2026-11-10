import argparse
import sys
from pathlib import Path

from src.train import train_model

MODALITIES = ["both", "iq", "adp", "stacked",
              "mis", "mis2", "euler", "mis_adp", "mis2_adp", "euler_adp"]


def main():
    # best params from grid search 10.26.26
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", default="datasets/cropped/SDA")
    parser.add_argument("--mask-dir", default="datasets/cropped/PGs")
    parser.add_argument("--orientation-dir", default=None,
                        help="euler/mis2 .npy crops (default: the 'orientation' folder next to --image-dir)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--optimizer", default="rmsprop",
                         choices=["adam", "adamw", "sgd", "rmsprop"])
    parser.add_argument("--experiments-dir", default="experiments/training")
    parser.add_argument("--modality", default="adp", choices=MODALITIES,
                         help="stacked = iq and adp as two channels; mis / mis2 / euler (+ _adp) = "
                              "orientation inputs, see src/dataset.py")
    parser.add_argument("--metric", default="boundary_f1",
                         choices=["boundary_f1", "dice"])
    parser.add_argument("--tolerance", type=int, default=3) #hvor mange pixler boundarien kan være
    parser.add_argument("--momentum", type=float, default=0.8)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--num-prediction-samples", type=int, default=6)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-lr-scheduler", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score = train_model(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        orientation_dir=args.orientation_dir,
        learning_rate=args.lr,
        pos_weight_value=args.pos_weight,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        experiments_dir=args.experiments_dir,
        num_prediction_samples=args.num_prediction_samples,
        use_augmentation=not args.no_augmentation,
        use_lr_scheduler=not args.no_lr_scheduler,
        optimizer_name=args.optimizer,
        verbose=not args.quiet,
        modality=args.modality,
        metric=args.metric,
        tolerance=args.tolerance,
        momentum=args.momentum,
        beta2=args.beta2,
    )

    print(f"\nRun saved to: {run_dir}")
    print(f"Training complete. Best train loss: {best_train_loss:.4f}, best val loss: {best_val_loss:.4f}, best val {args.metric}: {best_val_score:.4f}")
    print(f"Final test loss: {test_loss:.4f}, final test {args.metric}: {test_score:.4f}")


if __name__ == "__main__":
    main()