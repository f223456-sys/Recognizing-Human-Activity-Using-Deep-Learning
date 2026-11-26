"""Task 1 helper: plot one raw window per activity (body acceleration + gyroscope)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import load_raw, CHANNELS

def plot_one_per_activity(split,names,out_path="results/example_windows.png"):
    fs=50; t=np.arange(128)/fs
    fig,axes=plt.subplots(2,6,figsize=(19,6),sharex=True)
    for k,name in enumerate(names):
        idx=int(np.flatnonzero(split["y"]==k+1)[0])
        for c in range(3):
            axes[0,k].plot(t,split["X"][idx,:,c],label=CHANNELS[c])
            axes[1,k].plot(t,split["X"][idx,:,3+c],label=CHANNELS[3+c])
        axes[0,k].set_title(name,fontsize=8); axes[1,k].set_xlabel("Time (s)")
    axes[0,0].set_ylabel("Body acceleration (g)"); axes[1,0].set_ylabel("Gyroscope (rad/s)")
    axes[0,0].legend(fontsize=6); axes[1,0].legend(fontsize=6)
    fig.tight_layout(); os.makedirs(os.path.dirname(out_path),exist_ok=True); fig.savefig(out_path,dpi=140); plt.close(fig)
    print(f"Saved {out_path}")

if __name__=="__main__":
    raw=load_raw("data")
    plot_one_per_activity(raw["train"],raw["activity_names"])
