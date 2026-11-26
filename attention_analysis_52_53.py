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

    # Load prepared dataset
    data, info, raw = prepare(verbose=False)

    X_test = data["X_test"]
    y_test = data["y_test"].numpy()

    # Load trained model
    print("Loading trained model...")

    checkpoint = torch.load(
        "results/har_best.pt",
        map_location=device,
        weights_only=False
    )

    model = HARNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Generate attention weights
    print("Generating attention weights...")

    all_attention = []

    with torch.no_grad():

        batch_size = 128

        for start in range(0, len(X_test), batch_size):

            batch = X_test[start:start + batch_size].to(device)

            logits, attention = model(batch)

            all_attention.extend(
                attention.cpu().numpy()
            )

    attention_weights = np.array(all_attention)

    # Create output directory
    output_dir = "results/task5"

    os.makedirs(output_dir, exist_ok=True)

    time_axis = np.arange(128) / 50.0

    # ==================================================
    # TASK 5.2
    # Average attention for each activity
    # ==================================================

    print("\nGenerating Task 5.2 plot...")

    plt.figure(figsize=(12, 7))

    for activity_idx, activity_name in enumerate(ACTIVITIES):

        activity_indices = np.where(
            y_test == activity_idx
        )[0]

        average_attention = attention_weights[
            activity_indices
        ].mean(axis=0)

        plt.plot(
            time_axis,
            average_attention,
            label=activity_name
        )

    # Uniform attention reference
    plt.axhline(
        y=1 / 128,
        linestyle="--",
        label="Uniform attention (1/128)"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Average attention weight")
    plt.title("Average Attention Across Activities")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "task5_2_average_attention.png"
        ),
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Task 5.2 plot saved successfully!")

    # ==================================================
    # TASK 5.3
    # Mean of maximum attention per activity
    # ==================================================

    print("\nTask 5.3 - Mean Maximum Attention")
    print("=" * 45)

    for activity_idx, activity_name in enumerate(ACTIVITIES):

        activity_indices = np.where(
            y_test == activity_idx
        )[0]

        # Maximum attention for every test window
        maximum_attention = attention_weights[
            activity_indices
        ].max(axis=1)

        # Mean of maximum attention values
        mean_max_attention = maximum_attention.mean()

        print(
            f"{activity_name:25s}: {mean_max_attention:.6f}"
        )

    print("\nTask 5.2 and Task 5.3 completed successfully!")


if __name__ == "__main__":
    main()