"""Task 3: train HARNet with specified settings; save lowest-validation-loss weights."""
import os, json, time
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from prepare import prepare, save_info, write_table
from model import HARNet, count_parameters, parameter_count_hand

EPOCHS=30; BATCH_SIZE=64; LR=1e-3

def evaluate_loss_acc(model,loader,device):
    model.eval(); loss_sum=0.; n=0; correct=0
    with torch.no_grad():
        for X,y in loader:
            X,y=X.to(device),y.to(device)
            logits,_=model(X); loss=torch.nn.functional.cross_entropy(logits,y,reduction="sum")
            loss_sum+=float(loss); n+=len(y); correct+=(logits.argmax(1)==y).sum().item()
    return loss_sum/n, correct/n

def main():
    os.makedirs("results",exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    data,info,_=prepare(); save_info(info); write_table(info)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader=DataLoader(TensorDataset(data["X_train"],data["y_train"]),batch_size=BATCH_SIZE,shuffle=True)
    train_eval=DataLoader(TensorDataset(data["X_train"],data["y_train"]),batch_size=BATCH_SIZE,shuffle=False)
    val_loader=DataLoader(TensorDataset(data["X_val"],data["y_val"]),batch_size=BATCH_SIZE,shuffle=False)
    model=HARNet().to(device)
    hand,n_hand=parameter_count_hand(); n=count_parameters(model)
    assert n==n_hand==46982
    init_loss,_=evaluate_loss_acc(model,train_eval,device)
    print("Parameter count calculation:\n"+hand); print(f"Trainable parameters: {n:,}"); print(f"Initial train loss: {init_loss:.5f} (expected near log(6)={__import__('math').log(6):.5f})")
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    hist={"train_loss":[],"val_loss":[],"val_accuracy":[]}
    best_loss=float("inf"); best_epoch=0; start=time.time()
    progress_path="results/training_progress.pt"
    if os.path.exists(progress_path):
        progress=torch.load(progress_path,map_location=device,weights_only=False)
        model.load_state_dict(progress["model_state_dict"]); optimizer.load_state_dict(progress["optimizer_state_dict"])
        hist=progress["history"]; best_loss=progress["best_loss"]; best_epoch=progress["best_epoch"]; start=time.time()-progress.get("elapsed_seconds",0)
        torch.set_rng_state(progress["torch_rng_state"])
        print(f"Resuming at epoch {len(hist['train_loss'])+1}")
    for epoch in range(len(hist["train_loss"])+1,EPOCHS+1):
        model.train(); total_loss=0.; total=0
        for X,y in train_loader:
            X,y=X.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits,_=model(X); loss=torch.nn.functional.cross_entropy(logits,y)
            loss.backward(); clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total_loss+=loss.item()*len(y); total+=len(y)
        train_loss=total_loss/total
        val_loss,val_acc=evaluate_loss_acc(model,val_loader,device)
        hist["train_loss"].append(train_loss); hist["val_loss"].append(val_loss); hist["val_accuracy"].append(val_acc)
        if val_loss<best_loss:
            best_loss=val_loss; best_epoch=epoch
            torch.save({"model_state_dict":model.state_dict(),"epoch":epoch,"val_loss":val_loss,"model_config":{"input_size":9,"hidden_size":64,"num_classes":6,"attention_size":64}},"results/har_best.pt")
        print(f"Epoch {epoch:02d}/{EPOCHS} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_accuracy={val_acc:.4f} best={best_epoch}",flush=True)
        torch.save({"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"history":hist,"best_loss":best_loss,"best_epoch":best_epoch,"elapsed_seconds":time.time()-start,"torch_rng_state":torch.get_rng_state()},progress_path)
    elapsed=time.time()-start
    history={**hist,"best_epoch":best_epoch,"best_val_loss":best_loss,"train_time_seconds":elapsed,"device":str(device),"initial_loss":init_loss,"parameters":n}
    with open("results/history.json","w") as f: json.dump(history,f,indent=2)
    with open("results/train_log.txt","w") as f:
        f.write(f"epochs={EPOCHS}, batch_size={BATCH_SIZE}, Adam lr={LR}, gradient_clip_norm=1.0\n")
        f.write(f"initial_loss={init_loss:.6f}, best_epoch={best_epoch}, best_validation_loss={best_loss:.6f}, training_time_seconds={elapsed:.2f}, device={device}\n")
        for e,(tl,vl,va) in enumerate(zip(hist["train_loss"],hist["val_loss"],hist["val_accuracy"]),1): f.write(f"{e:02d},{tl:.6f},{vl:.6f},{va:.6f}\n")
    # Curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs=range(1,EPOCHS+1)
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(epochs,hist["train_loss"],label="Training loss"); ax.plot(epochs,hist["val_loss"],label="Validation loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss"); ax.set_title("Training and Validation Loss"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig("results/loss_curves.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(epochs,hist["val_accuracy"],label="Validation accuracy"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.set_ylim(0,1); ax.set_title("Validation Accuracy"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig("results/accuracy_curve.png",dpi=150); plt.close(fig)
    with open("results/table2_network_training.md","w") as f:
        f.write("# Table 2 - Network and training\n\n| Item | Value |\n|---|---|\n")
        f.write(f"| Trainable parameters | {n:,} |\n| Initial loss (before training) | {init_loss:.5f} (log 6 = {__import__('math').log(6):.5f}) |\n| Best epoch (lowest validation loss) | {best_epoch} |\n| Training / validation loss at best epoch | {hist['train_loss'][best_epoch-1]:.5f} / {best_loss:.5f} |\n| Validation accuracy at best epoch | {hist['val_accuracy'][best_epoch-1]*100:.2f}% |\n| Training time and hardware | {elapsed:.1f} s on {device} |\n")
    print(f"Training complete. Best epoch {best_epoch}; val loss {best_loss:.4f}; elapsed {elapsed:.1f}s")
if __name__=="__main__": main()
