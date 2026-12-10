"""train.py - pré-entraînement du LSTM sur les nuits synthétiques.

    python train.py --data data/synth
Remplace main.py : on n'utilise plus fake_10min.csv ni tracker.py (la chaîne
étoiles -> star_matching -> fenêtres est déjà faite par synth_nights.py).
"""
import argparse

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load, rms_px, report, baselines, ridge_fit, ridge_predict
from interfaces import FEATURES, GRAD_CLIP_NORM, WINDOW
from model import DriftLSTM


def predict(model, X, dev, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="drift_lstm.pt")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    Xtr, Ytr, _, _, _ = load(a.data, "train", a.stride)
    Xva, Yva, Yvac, Sva, _ = load(a.data, "val", a.stride)
    Xte, Yte, Ytec, Ste, _ = load(a.data, "test", a.stride)
    print(f"fenêtres : train {len(Xtr)}, val {len(Xva)}, test {len(Xte)}  "
          f"({Xtr.shape[1]} s x {Xtr.shape[2]} features : {FEATURES})")
    assert Xtr.shape[1] == WINDOW and Xtr.shape[2] == len(FEATURES)

    print("\nRéférences sur la validation (erreur en pixels) :")
    baselines(Xtr, Ytr, Xva, Yva, Yvac, Sva)

    model = DriftLSTM(hidden_size=a.hidden).to(dev)
    print(f"\nLSTM hidden={a.hidden} : {sum(p.numel() for p in model.parameters())} paramètres, "
          f"device {dev}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    lossfn = nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                    batch_size=a.batch, shuffle=True)

    best, best_state, bad = np.inf, None, 0
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
            tot += loss.item() * len(xb)
        val_px = rms_px(predict(model, Xva, dev), Yva, Sva)   # critère d'arrêt en PIXELS
        sched.step(val_px)
        print(f"epoch {ep:3d}  loss {tot / len(Xtr):.4f}  val {val_px:.3f} px")
        if val_px < best - 1e-4:
            best, bad = val_px, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("arrêt anticipé"); break

    model.load_state_dict(best_state)
    print("\nTEST (nuits jamais vues, erreur en pixels) :")
    baselines(Xtr, Ytr, Xte, Yte, Ytec, Ste)
    report("LSTM", predict(model, Xte, dev), Yte, Ytec, Ste)
    print("\nAttention : c'est de la prédiction hors boucle. Le vrai score est en boucle fermée :"
          "\n  python closed_loop_eval.py --nights 300  puis evaluate(lambda: OnlineGuider(...))")

    torch.save({"model_state_dict": best_state, "hidden_size": a.hidden, "features": FEATURES,
                "window": WINDOW}, a.out)
    print(f"checkpoint : {a.out}")


if __name__ == "__main__":
    main()
