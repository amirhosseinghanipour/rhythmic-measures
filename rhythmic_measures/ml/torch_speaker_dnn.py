"""PyTorch SpeakerDNN and speaker-independent CV helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    optim = None  # type: ignore
    DataLoader = TensorDataset = None  # type: ignore

from rhythmic_measures.config.reproducibility import (
    DEFAULT_SEED,
    preferred_torch_device,
    set_torch_seed,
)
from rhythmic_measures.evaluation.metrics import macro_averaged_one_vs_rest_eer
from rhythmic_measures.evaluation.cv_splits import (
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    make_utterance_cv,
)

multiclass_eer = macro_averaged_one_vs_rest_eer


def get_torch_device():
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch is not installed. Install torch or run with --skip-dnn."
        )
    return preferred_torch_device()


if HAS_TORCH:

    class SpeakerDNN(nn.Module):
        def __init__(
            self,
            input_dim: int,
            n_classes: int = 24,
            hidden_dims: list[int] | None = None,
            dropout: float = 0.3,
        ):
            super().__init__()
            if hidden_dims is None:
                hidden_dims = [512, 256, 128]
            layers: list[nn.Module] = []
            in_d = input_dim
            for hd in hidden_dims:
                layers += [
                    nn.Linear(in_d, hd),
                    nn.BatchNorm1d(hd),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
                in_d = hd
            layers += [nn.Linear(in_d, n_classes)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    def train_dnn(
        X_train,
        y_train,
        X_val,
        y_val,
        input_dim: int,
        n_classes: int = 24,
        epochs: int = 80,
        lr: float = 1e-3,
        batch_size: int = 64,
        device=None,
        hidden_dims: list[int] | None = None,
        *,
        seed: int = DEFAULT_SEED,
    ):
        set_torch_seed(seed)
        if device is None:
            device = get_torch_device()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        model = SpeakerDNN(input_dim, n_classes, hidden_dims).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_t = torch.tensor(y_train, dtype=torch.long).to(device)
        X_v = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_v = torch.tensor(y_val, dtype=torch.long).to(device)

        dataset = TensorDataset(X_t, y_t)
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, generator=generator
        )

        for _epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_v).argmax(dim=1).cpu().numpy()
        return (
            model,
            float(accuracy_score(y_val, preds)),
            float(balanced_accuracy_score(y_val, preds)),
            preds,
        )

    def cv_dnn(
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = DEFAULT_CV_SPLITS,
        epochs: int = 60,
        device=None,
        log_fold=None,
        *,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        set_torch_seed(random_state)
        if device is None:
            device = get_torch_device()
        skf = make_utterance_cv(n_splits=n_splits, random_state=random_state)
        n_classes = len(np.unique(y))
        accs, uars, f1s, eers = [], [], [], []
        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X[tr_idx]).astype(np.float32)
            Xval = scaler.transform(X[val_idx]).astype(np.float32)
            ytr, yval = y[tr_idx], y[val_idx]
            fold_seed = random_state + fold
            model, acc, uar, preds = train_dnn(
                Xtr,
                ytr,
                Xval,
                yval,
                input_dim=X.shape[1],
                n_classes=n_classes,
                epochs=epochs,
                device=device,
                seed=fold_seed,
            )
            f1 = float(f1_score(yval, preds, average="macro"))
            model.eval()
            with torch.no_grad():
                X_vt = torch.tensor(Xval, dtype=torch.float32).to(device)
                proba = torch.softmax(model(X_vt), dim=1).cpu().numpy()
            eer = multiclass_eer(yval, proba)
            accs.append(acc)
            uars.append(uar)
            f1s.append(f1)
            eers.append(eer)
            if log_fold:
                log_fold(fold + 1, n_splits, acc, uar, f1, eer)
        return (
            float(np.mean(accs)),
            float(np.std(accs)),
            float(np.mean(uars)),
            float(np.std(uars)),
            float(np.mean(f1s)),
            float(np.std(f1s)),
            float(np.mean(eers)),
            float(np.std(eers)),
        )

    def train_dnn_with_history(
        X_train,
        y_train,
        X_val,
        y_val,
        input_dim: int,
        n_classes: int = 24,
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 64,
        device=None,
        hidden_dims: list[int] | None = None,
        *,
        seed: int = DEFAULT_SEED,
    ) -> tuple[SpeakerDNN, dict[str, list[float]]]:
        set_torch_seed(seed)
        if device is None:
            device = get_torch_device()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        model = SpeakerDNN(input_dim, n_classes, hidden_dims).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_t = torch.tensor(y_train, dtype=torch.long).to(device)
        X_v = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_v = torch.tensor(y_val, dtype=torch.long).to(device)
        ds = TensorDataset(X_t, y_t)
        generator = torch.Generator()
        generator.manual_seed(seed)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=generator)

        hist: dict[str, list[float]] = {"train_loss": [], "val_acc": [], "val_uar": []}

        for _epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            for xb, yb in dl:
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
            scheduler.step()

            model.eval()
            with torch.no_grad():
                preds = model(X_v).argmax(dim=1).cpu().numpy()
            hist["train_loss"].append(epoch_loss / len(dl))
            hist["val_acc"].append(float(accuracy_score(y_val, preds)))
            hist["val_uar"].append(float(balanced_accuracy_score(y_val, preds)))

        return model, hist

else:

    class SpeakerDNN:  # type: ignore
        pass

    def train_dnn(*_args, **_kwargs) -> Any:
        raise RuntimeError("PyTorch not installed")

    def cv_dnn(*_args, **_kwargs) -> Any:
        raise RuntimeError("PyTorch not installed")

    def train_dnn_with_history(*_args, **_kwargs) -> Any:
        raise RuntimeError("PyTorch not installed")
