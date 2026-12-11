"""train.py - Offline pre-training of the LSTM (DriftLSTM, model.py) on the
synthetic nights.

    python train.py --data data/synth                      # -> drift_lstm.pt
    python train.py --data data/synth --extra dagger/*.npz --init drift_lstm.pt --out v2.pt

--extra   additional window sets (from dagger.py: nights flown by the LSTM itself)
--init    start from an existing checkpoint instead of random weights
Early stopping on the validation RMS in PIXELS.
"""
import argparse
import glob

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load, rms_px, report, baselines
from interfaces import FEATURES, GRAD_CLIP_NORM, WINDOW
from model import DriftLSTM


def predict(model, X, bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out)


def load_model(path):
    c = torch.load(path, map_location="cpu")
    m = DriftLSTM(hidden_size=c["hidden_size"])
    m.load_state_dict(c["model_state_dict"])
    return m


def save_model(model, hidden, path, info=None):
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "hidden_size": hidden, "features": FEATURES, "window": WINDOW,
                "info": info or {}}, path)


def fit(model, Xtr, Ytr, Xva, Yva, Sva, epochs=40, patience=6, batch=256, lr=2e-3,
        huber=1.0, log=print, keep_last=False):
    """Trains with early stopping on the validation RMS in pixels. keep_last=True returns
    the weights of the last epoch instead (used by dagger.py, where the open-loop validation
    set, flown by the data policy, is not the right judge: closed loop decides)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                    batch_size=batch, shuffle=True)
    best, best_state, bad = rms_px(predict(model, Xva), Yva, Sva), None, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    log(f"  start: val {best:.3f} px")
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = nn.functional.huber_loss(model(xb), yb, delta=huber)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
            tot += loss.item() * len(xb)
        val_px = rms_px(predict(model, Xva), Yva, Sva)       # stopping criterion in PIXELS
        sched.step(val_px)
        log(f"  epoch {ep:3d}  loss {tot / len(Xtr):.4f}  val {val_px:.3f} px")
        if val_px < best - 1e-4:
            best, bad = val_px, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log("  early stop"); break
    if not keep_last:
        model.load_state_dict(best_state)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--init", default=None)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="drift_lstm.pt")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, Ytr, _, _, _ = load(a.data, "train", a.stride)
    for pat in a.extra:
        for f in sorted(glob.glob(pat)):
            z = np.load(f)
            Xtr = np.concatenate([Xtr, z["X"]]); Ytr = np.concatenate([Ytr, z["Y"]])
    Xva, Yva, Yvac, Sva, _ = load(a.data, "val", a.stride)
    Xte, Yte, Ytec, Ste, _ = load(a.data, "test", a.stride)
    print(f"windows: train {len(Xtr)}, val {len(Xva)}, test {len(Xte)}  "
          f"({Xtr.shape[1]} s x {Xtr.shape[2]} features: {FEATURES})")
    assert Xtr.shape[1] == WINDOW and Xtr.shape[2] == len(FEATURES)

    model = load_model(a.init) if a.init else DriftLSTM(hidden_size=a.hidden)
    print(f"LSTM hidden={a.hidden}: {sum(p.numel() for p in model.parameters())} parameters")
    fit(model, Xtr, Ytr, Xva, Yva, Sva, a.epochs, a.patience, a.batch, a.lr)

    print("\nTEST (nights never seen, error in pixels):")
    baselines(Xtr, Ytr, Xte, Yte, Ytec, Ste)
    report("LSTM", predict(model, Xte), Yte, Ytec, Ste)
    print("\nThis is open-loop prediction. The real score is closed loop: evaluate.py")
    save_model(model, a.hidden, a.out)
    print(f"checkpoint: {a.out}")


if __name__ == "__main__":
    main()
