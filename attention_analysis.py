
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from prepare import prepare
from model import HARNet

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]


def main():

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    torch.set_num_threads(2)

    print("Loading test data...")

    # Task 1 prepared data
    data, info, raw = prepare(verbose=False)

    X_test = data["X_test"]
    y_test = data["y_test"].numpy()

    # Load trained model checkpoint
    print("Loading trained model...")

    checkpoint = torch.load(
        "results/har_best.pt",
        map_location=device,
        weights_only=False
    )

    model = HARNet().to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    # Generate predictions and attention
    print("Generating predictions and attention weights...")

    all_predictions = []
    all_attention = []

    with torch.no_grad():

        batch_size = 128

        for start in range(0, len(X_test), batch_size):

            batch = X_test[start:start + batch_size].to(device)

            logits, attention = model(batch)

            predictions = logits.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_attention.extend(
                attention.cpu().numpy()
            )

    predictions = np.array(all_predictions)
    attention_weights = np.array(all_attention)

    # Output folder
    output_dir = "results/task5"

    os.makedirs(output_dir, exist_ok=True)

    time_axis = np.arange(128) / 50.0

    # ==================================================
    # TASK 5.1
    # One correctly classified example per activity
    # ==================================================

    print("\nGenerating Task 5.1 attention plots...")

    for activity_idx, activity_name in enumerate(ACTIVITIES):

        correct_indices = np.where(
            (y_test == activity_idx) &
            (predictions == activity_idx)
        )[0]

        if len(correct_indices) == 0:

            print(f"No correct sample found for {activity_name}")

            continue

        # Select first correct sample
        sample_idx = correct_indices[0]

        signals = X_test[sample_idx].numpy()

        weights = attention_weights[sample_idx]

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(12, 6),
            sharex=True
        )

        # Body acceleration X, Y, Z
        axes[0].plot(
            time_axis,
            signals[:, 0],
            label="X"
        )

        axes[0].plot(
            time_axis,
            signals[:, 1],
            label="Y"
        )

        axes[0].plot(
            time_axis,
            signals[:, 2],
            label="Z"
        )

        axes[0].set_title(
            f"{activity_name} - Correctly Classified"
        )

        axes[0].set_ylabel("Body acceleration")
        axes[0].legend()
        axes[0].grid(True)

        # Attention weights
        axes[1].plot(
            time_axis,
            weights,
            label="Attention"
        )

        axes[1].fill_between(
            time_axis,
            weights,
            0.0,
            alpha=0.2
        )

        axes[1].set_xlabel("Time (seconds)")
        axes[1].set_ylabel("Attention weight")
        axes[1].set_title("Temporal Attention")
        axes[1].grid(True)

        plt.tight_layout()

        file_path = os.path.join(
            output_dir,
            f"{activity_name}.png"
        )

        plt.savefig(
            file_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {file_path}")

    print("\nTask 5.1 completed!")


if __name__ == "__main__":
    main()
