from pathlib import Path
import numpy as np

CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]

def find_root(data_dir="data"):
    data_dir = Path(data_dir)
    candidates = [data_dir] + list(data_dir.rglob("UCI HAR Dataset")) + list(data_dir.rglob("*"))
    for root in candidates:
        if (root / "train" / "Inertial Signals").is_dir() and (root / "test" / "Inertial Signals").is_dir():
            return root
    raise FileNotFoundError(f"Could not find UCI HAR Dataset under {data_dir}; extract the nested UCI HAR Dataset.zip first.")

def load_raw(data_dir="data"):
    root = find_root(data_dir)
    out = {}
    for split in ("train", "test"):
        sig_dir = root / split / "Inertial Signals"
        X = np.stack([np.loadtxt(sig_dir / f"{ch}_{split}.txt", dtype=np.float32) for ch in CHANNELS], axis=-1)
        y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64)
        subject = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
        out[split] = {"X": X, "y": y, "subject": subject}
    names = [line.split()[1] for line in (root / "activity_labels.txt").read_text().splitlines() if line.strip()]
    out["activity_names"] = names
    out["root"] = str(root)
    return out
