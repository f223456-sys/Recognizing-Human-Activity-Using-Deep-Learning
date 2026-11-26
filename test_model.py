"""Task 4: evaluate the saved best model on the test set exactly once."""
import os,json
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from prepare import prepare
from model import HARNet
from metrics import accuracy,confusion_matrix,per_class_accuracy

ACTIVITY_NAMES=["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"]
def main():
    data,info,_=prepare(verbose=False); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2)
    checkpoint=torch.load("results/har_best.pt",map_location=device,weights_only=False)
    model=HARNet().to(device); model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    loader=DataLoader(TensorDataset(data["X_test"],data["y_test"]),batch_size=128,shuffle=False)
    predictions=[]; targets=[]
    with torch.no_grad():
        for X,y in loader:
            logits,_=model(X.to(device)); predictions.extend(logits.argmax(1).cpu().tolist()); targets.extend(y.tolist())
    y_true=np.array(targets); y_pred=np.array(predictions); cm=confusion_matrix(y_true,y_pred); pc=per_class_accuracy(cm); acc=accuracy(y_true,y_pred)
    assert cm.sum()==2947 and np.array_equal(cm.sum(axis=1),np.array([496,471,420,491,532,537]))
    results={"test_accuracy":acc,"confusion_matrix":cm.tolist(),"per_class_accuracy":pc.tolist(),"per_class_correct":cm.diagonal().tolist(),"per_class_total":cm.sum(axis=1).tolist(),"best_epoch_loaded":checkpoint["epoch"]}
    os.makedirs("results",exist_ok=True)
    with open("results/test_results.json","w") as f: json.dump(results,f,indent=2)
    with open("results/table4_test_results.md","w") as f:
        f.write("# Table 3 - Test Results\n\n")
        f.write(f"**Test accuracy:** {acc*100:.2f}%\n\n")
        f.write("## Per-class accuracy\n\n| Activity | Correct / Total | Accuracy |\n|---|---:|---:|\n")
        for n,c,t,a in zip(ACTIVITY_NAMES,cm.diagonal(),cm.sum(axis=1),pc): f.write(f"| {n} | {c} / {t} | {a*100:.2f}% |\n")
        f.write("\n## Confusion matrix\n\nRows = true activity; columns = predicted activity.\n\n| True \\ Predicted | "+" | ".join(ACTIVITY_NAMES)+" |\n|---|"+"---|"*6+"\n")
        for name,row in zip(ACTIVITY_NAMES,cm): f.write("| "+name+" | "+" | ".join(map(str,row))+" |\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap="Blues"); ax.set_xticks(range(6),ACTIVITY_NAMES,rotation=45,ha="right"); ax.set_yticks(range(6),ACTIVITY_NAMES); ax.set_xlabel("Predicted activity"); ax.set_ylabel("True activity"); ax.set_title(f"Test Confusion Matrix (accuracy {acc*100:.2f}%)")
    for i in range(6):
        for j in range(6): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig("results/confusion_matrix.png",dpi=150); plt.close(fig)
    print(f"Test accuracy: {acc*100:.2f}%")
    print("Confusion matrix (rows=true, columns=predicted):\n",cm)
    print("Per-class accuracy:")
    for name,a in zip(ACTIVITY_NAMES,pc): print(f"{name:24s}: {a*100:.2f}%")
    print("Saved results/test_results.json and table4_test_results.md")
if __name__=="__main__": main()
