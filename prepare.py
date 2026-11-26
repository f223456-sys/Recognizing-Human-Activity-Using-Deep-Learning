"""Task 1: load, subject split, training-only channel standardisation, tensors."""
import json, os
import numpy as np
import torch
from load_data import load_raw, CHANNELS

VAL_SUBJECTS = [3, 15, 25, 30]
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
EXPECTED_TRAIN = [1226, 1073, 986, 1286, 1374, 1407]
EXPECTED_TEST = [496, 471, 420, 491, 532, 537]

def prepare(data_dir="data", verbose=True):
    raw = load_raw(data_dir)
    train, test = raw["train"], raw["test"]
    X_all, y_all, subjects = train["X"], train["y"] - 1, train["subject"]
    X_test, y_test = test["X"], test["y"] - 1
    if verbose:
        print(f"Raw train X: {train['X'].shape}; y: {train['y'].shape}; subject: {train['subject'].shape}")
        print(f"Raw test  X: {test['X'].shape}; y: {test['y'].shape}; subject: {test['subject'].shape}")
        print("Activity labels converted 1..6 -> 0..5")
    counts_train = np.bincount(train["y"], minlength=7)[1:].tolist()
    counts_test = np.bincount(test["y"], minlength=7)[1:].tolist()
    if counts_train != EXPECTED_TRAIN or counts_test != EXPECTED_TEST:
        raise ValueError(f"Counts differ from assignment table: train={counts_train}, test={counts_test}")
    val_mask = np.isin(subjects, VAL_SUBJECTS)
    tr_mask = ~val_mask
    X_train, y_train = X_all[tr_mask], y_all[tr_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    # channel statistics over all time points of all training windows only
    mean = X_train.mean(axis=(0,1), keepdims=True)
    std = X_train.std(axis=(0,1), keepdims=True)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std
    arrays = {"X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val, "X_test": X_test, "y_test": y_test}
    data = {}
    for k, v in arrays.items():
        dtype = torch.float32 if k.startswith("X") else torch.long
        data[k] = torch.as_tensor(v, dtype=dtype)
    info = {
        "raw_train_shape": list(train["X"].shape), "raw_test_shape": list(test["X"].shape),
        "train_windows": int(len(y_train)), "validation_windows": int(len(y_val)), "test_windows": int(len(y_test)),
        "train_subjects": sorted(set(subjects[tr_mask].tolist())), "validation_subjects": VAL_SUBJECTS,
        "test_subjects": sorted(set(test["subject"].tolist())),
        "counts_train_file": counts_train, "counts_test_file": counts_test,
        "counts_train_split": np.bincount(y_train, minlength=6).tolist(), "counts_validation_split": np.bincount(y_val, minlength=6).tolist(),
        "channel_mean_train": mean.reshape(-1).tolist(), "channel_std_train": std.reshape(-1).tolist(),
        "channel_names": CHANNELS, "activity_names": raw["activity_names"],
    }
    if verbose:
        for k, v in data.items(): print(f"{k}: shape={tuple(v.shape)}, dtype={v.dtype}")
        print(f"Window split: train={info['train_windows']}, validation={info['validation_windows']}, test={info['test_windows']}")
        print(f"Subjects: train={info['train_subjects']}, validation={info['validation_subjects']}, test={info['test_subjects']}")
        print("Train-file counts:", counts_train, "Test-file counts:", counts_test)
    return data, info, raw

def save_info(info, path="results/data_info.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump(info, f, indent=2)

def write_table(info, path="results/table1_data.md"):
    names = ["Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Laying"]
    rows = ["# Table 1 - Data\n", "| Item | Value |", "|---|---|",
            f"| Train / validation / test windows | {info['train_windows']:,} / {info['validation_windows']:,} / {info['test_windows']:,} |",
            f"| Train / validation / test subjects | {info['train_subjects']} / {info['validation_subjects']} / {info['test_subjects']} |",
            "| Training-file windows per activity | " + "; ".join(f"{n}: {c:,}" for n,c in zip(names,info['counts_train_file'])) + " |",
            "| Training split windows per activity | " + "; ".join(f"{n}: {c:,}" for n,c in zip(names,info['counts_train_split'])) + " |",
            "| Validation split windows per activity | " + "; ".join(f"{n}: {c:,}" for n,c in zip(names,info['counts_validation_split'])) + " |",
            "| Test-file windows per activity | " + "; ".join(f"{n}: {c:,}" for n,c in zip(names,info['counts_test_file'])) + " |",
            "| Training channel means | " + ", ".join(f"{v:.5f}" for v in info['channel_mean_train']) + " |",
            "| Training channel standard deviations | " + ", ".join(f"{v:.5f}" for v in info['channel_std_train']) + " |"]
    with open(path,"w") as f: f.write("\n".join(rows)+"\n")

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    data, info, raw = prepare()
    save_info(info); write_table(info)
    # Plot one example window per activity; show body acceleration and gyroscope channels.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(128)/50.0
    fig, axes = plt.subplots(2,6,figsize=(19,6),sharex=True)
    for c, name in enumerate(raw["activity_names"]):
        idx = int(np.flatnonzero(raw["train"]["y"] == c+1)[0])
        for j in range(3):
            axes[0,c].plot(t,raw["train"]["X"][idx,:,j],label=CHANNELS[j])
            axes[1,c].plot(t,raw["train"]["X"][idx,:,j+3],label=CHANNELS[j+3])
        axes[0,c].set_title(name,fontsize=8); axes[1,c].set_xlabel("Time (s)")
    axes[0,0].set_ylabel("Body acceleration (g)"); axes[1,0].set_ylabel("Gyroscope (rad/s)")
    axes[0,0].legend(fontsize=6); axes[1,0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig("results/example_windows.png",dpi=140); plt.close(fig)
    print("Saved results/example_windows.png")
