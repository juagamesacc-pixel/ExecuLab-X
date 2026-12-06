import json
import math
import time
from ._bridge_ctx import get_bridge, get_project_id


def capabilities():
    has_np = False
    np_ver = None
    try:
        import numpy as np
        has_np = True
        np_ver = getattr(np, "__version__", "unknown")
    except Exception:
        pass
    has_torch = False
    try:
        import torch
        has_torch = True
    except Exception:
        pass
    return {
        "numpy_available": has_np,
        "numpy_version": np_ver,
        "torch_available": has_torch,
        "engine_note": (
            "Vectorized NumPy neural network training available. Full PyTorch autograd is not bundled in Android Chaquopy ABI."
            if not has_torch else "PyTorch + NumPy available."
        ),
    }


def list_models():
    return json.loads(get_bridge().listTrainingModels())


def create_model(
    name,
    architecture_type="mlp_classifier",
    input_dim=4,
    output_dim=3,
    hidden_units=None,
    loss_function=None,
    optimizer="adam",
):
    if hidden_units is None:
        hidden_units = [16, 8]
    if loss_function is None:
        loss_function = "mse" if architecture_type == "mlp_regressor" else "cross_entropy"
    return json.loads(
        get_bridge().createTrainingModel(
            get_project_id(),
            str(name),
            "python_numpy_nn",
            str(architecture_type),
            int(input_dim),
            int(output_dim),
            json.dumps(list(hidden_units)),
            str(loss_function),
            str(optimizer),
        )
    )


def get_dataset_arrays(dataset_id, feature_columns=None, label_column=None):
    import numpy as np

    preview = json.loads(get_bridge().previewDataset(str(dataset_id), 0, 10000))
    headers = preview["headers"]
    rows = preview["rows"]
    if not feature_columns:
        feature_columns = headers[:-1]
    if not label_column:
        label_column = headers[-1]

    f_idx = [headers.index(c) for c in feature_columns]
    l_idx = headers.index(label_column)

    x_list = []
    raw_y = []
    for r in rows:
        try:
            vec = [float(r[i]) for i in f_idx]
            lbl = str(r[l_idx]).strip()
            if lbl == "":
                continue
            x_list.append(vec)
            raw_y.append(lbl)
        except Exception:
            continue

    X = np.array(x_list, dtype=np.float64)
    return X, raw_y, feature_columns, label_column


def should_stop(job_id):
    try:
        return bool(get_bridge().isTrainingStopRequested(str(job_id)))
    except Exception:
        return False


def report_epoch(job_id, epoch, total_epochs, train_loss, val_loss, train_acc, val_acc, lr, log_line=""):
    get_bridge().updateTrainingJobProgress(
        str(job_id),
        int(epoch),
        int(total_epochs),
        float(train_loss),
        float(val_loss),
        float(train_acc),
        float(val_acc),
        float(lr),
        str(log_line),
    )


def save_checkpoint(training_model_id, job_id, epoch, checkpoint_dict, train_loss, val_loss, val_acc, is_best=False):
    return json.loads(
        get_bridge().saveTrainingCheckpointFromPython(
            str(training_model_id),
            str(job_id),
            int(epoch),
            json.dumps(checkpoint_dict),
            float(train_loss),
            float(val_loss),
            float(val_acc),
            bool(is_best),
        )
    )


def _act(z, name):
    import numpy as np
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(np.clip(z, -20.0, 20.0))
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    return z


def _act_deriv(z, name):
    import numpy as np
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "tanh":
        t = np.tanh(np.clip(z, -20.0, 20.0))
        return 1.0 - t * t
    if name == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return s * (1.0 - s)
    return np.ones_like(z, dtype=np.float64)


def _softmax(logits):
    import numpy as np
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -50.0, 50.0))
    return exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12)


def train_numpy_mlp(
    X,
    y,
    hidden_dims=None,
    epochs=20,
    batch_size=16,
    lr=0.01,
    optimizer="adam",
    task="classification",
    seed=42,
    model_name=None,
    job_id=None,
    training_model_id=None,
    split_ratios=(0.7, 0.15, 0.15),
    val_frequency=1,
    checkpoint_frequency=5,
    early_stopping_patience=0,
    hidden_activation="relu",
):
    """Real vectorized NumPy MLP training with Adam/SGD, train/val/test split, and checkpointing."""
    import numpy as np

    X = np.asarray(X, dtype=np.float64)
    n_samples, in_dim = X.shape
    rng = np.random.default_rng(int(seed))

    is_cls = (task == "classification")
    if is_cls:
        labels_raw = [str(v) for v in y]
        class_labels = sorted(set(labels_raw))
        y_idx = np.array([class_labels.index(v) for v in labels_raw], dtype=np.int64)
        out_dim = max(2, len(class_labels))
    else:
        class_labels = []
        y_vals = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        out_dim = 1

    perm = rng.permutation(n_samples)
    n_train = max(2, min(n_samples - 2, int(n_samples * split_ratios[0])))
    n_val = max(1, min(n_samples - n_train - 1, int(n_samples * split_ratios[1])))
    tr_i, va_i, te_i = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
    if len(te_i) == 0:
        te_i = va_i

    mean = X[tr_i].mean(axis=0)
    std = X[tr_i].std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    X_norm = (X - mean) / std

    X_tr, X_va, X_te = X_norm[tr_i], X_norm[va_i], X_norm[te_i]
    if is_cls:
        y_tr, y_va, y_te = y_idx[tr_i], y_idx[va_i], y_idx[te_i]
    else:
        y_tr, y_va, y_te = y_vals[tr_i], y_vals[va_i], y_vals[te_i]

    if hidden_dims is None:
        hidden_dims = [16, 8]
    dims = [in_dim] + [int(h) for h in hidden_dims if int(h) > 0] + [out_dim]
    layers = []
    for i in range(len(dims) - 1):
        scale = math.sqrt(2.0 / max(1, dims[i] + dims[i + 1]))
        W = rng.uniform(-scale, scale, size=(dims[i], dims[i + 1]))
        b = np.zeros(dims[i + 1], dtype=np.float64)
        act = hidden_activation if i < len(dims) - 2 else "linear"
        layers.append({"W": W, "b": b, "act": act})

    mW = [np.zeros_like(l["W"]) for l in layers]
    vW = [np.zeros_like(l["W"]) for l in layers]
    mb = [np.zeros_like(l["b"]) for l in layers]
    vb = [np.zeros_like(l["b"]) for l in layers]
    adam_step = 0

    def forward_all(batch_x):
        zs, acts = [], [batch_x]
        cur = batch_x
        for l in layers:
            z = cur @ l["W"] + l["b"]
            a = _act(z, l["act"])
            zs.append(z)
            acts.append(a)
            cur = a
        return zs, acts

    def eval_split(xs, ys):
        _, acts = forward_all(xs)
        out = acts[-1]
        if is_cls:
            probs = _softmax(out)
            loss = float(-np.mean(np.log(np.maximum(probs[np.arange(len(ys)), ys], 1e-12))))
            acc = float(np.mean(np.argmax(probs, axis=1) == ys))
            return loss, acc
        else:
            err = out - ys
            loss = float(np.mean(err * err))
            acc = float(np.mean(np.abs(err) <= 0.5))
            return loss, acc

    best_val_loss = float("inf")
    no_improve = 0
    history = []
    last_ckpt_dict = None

    for ep in range(1, int(epochs) + 1):
        if job_id and should_stop(job_id):
            break
        t_ep = time.perf_counter()
        ep_perm = rng.permutation(len(X_tr))
        bs = max(1, min(int(batch_size), len(X_tr)))
        for start in range(0, len(X_tr), bs):
            idx = ep_perm[start:start + bs]
            bx = X_tr[idx]
            by = y_tr[idx]
            zs, acts = forward_all(bx)
            out = acts[-1]
            nb = len(bx)
            if is_cls:
                probs = _softmax(out)
                d_out = probs.copy()
                d_out[np.arange(nb), by] -= 1.0
                d_out /= nb
            else:
                d_out = (2.0 * (out - by) / max(1, out.shape[1])) / nb

            dA = d_out
            gWs = [None] * len(layers)
            gbs = [None] * len(layers)
            for l_idx in range(len(layers) - 1, -1, -1):
                if is_cls and l_idx == len(layers) - 1:
                    dZ = dA
                else:
                    dZ = dA * _act_deriv(zs[l_idx], layers[l_idx]["act"])
                gWs[l_idx] = np.clip(acts[l_idx].T @ dZ, -5.0, 5.0)
                gbs[l_idx] = np.clip(np.sum(dZ, axis=0), -5.0, 5.0)
                if l_idx > 0:
                    dA = dZ @ layers[l_idx]["W"].T

            if optimizer == "adam":
                adam_step += 1
                b1, b2, eps_a = 0.9, 0.999, 1e-8
                c1, c2 = 1.0 - b1 ** adam_step, 1.0 - b2 ** adam_step
                for i, l in enumerate(layers):
                    mW[i] = b1 * mW[i] + (1.0 - b1) * gWs[i]
                    vW[i] = b2 * vW[i] + (1.0 - b2) * (gWs[i] ** 2)
                    mb[i] = b1 * mb[i] + (1.0 - b1) * gbs[i]
                    vb[i] = b2 * vb[i] + (1.0 - b2) * (gbs[i] ** 2)
                    l["W"] -= lr * (mW[i] / c1) / (np.sqrt(vW[i] / c2) + eps_a)
                    l["b"] -= lr * (mb[i] / c1) / (np.sqrt(vb[i] / c2) + eps_a)
            else:
                for i, l in enumerate(layers):
                    l["W"] -= lr * gWs[i]
                    l["b"] -= lr * gbs[i]

        tr_loss, tr_acc = eval_split(X_tr, y_tr)
        if ep % max(1, int(val_frequency)) == 0 or ep == int(epochs):
            va_loss, va_acc = eval_split(X_va, y_va)
        else:
            va_loss, va_acc = (history[-1]["val_loss"], history[-1]["val_acc"]) if history else (tr_loss, tr_acc)

        improved = va_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = va_loss
            no_improve = 0
        else:
            no_improve += 1

        history.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "train_acc": tr_acc,
            "val_acc": va_acc,
            "duration_ms": int((time.perf_counter() - t_ep) * 1000),
        })

        last_ckpt_dict = {
            "format": "execlab_ckpt_json",
            "architecture_type": "mlp_classifier" if is_cls else "mlp_regressor",
            "input_dim": int(in_dim),
            "output_dim": int(out_dim),
            "loss_function": "cross_entropy" if is_cls else "mse",
            "optimizer_type": optimizer,
            "adam_step": adam_step,
            "epoch": ep,
            "feature_means": mean.tolist(),
            "feature_stds": std.tolist(),
            "class_labels": class_labels,
            "layers": [
                {
                    "in_features": int(l["W"].shape[0]),
                    "out_features": int(l["W"].shape[1]),
                    "activation": l["act"],
                    "weights": l["W"].reshape(-1).tolist(),
                    "biases": l["b"].tolist(),
                }
                for l in layers
            ],
        }

        log_msg = f"[NumPy] Epoch {ep}/{epochs} | train_loss={tr_loss:.4f} val_loss={va_loss:.4f} train_acc={tr_acc:.3f} val_acc={va_acc:.3f}"
        print(log_msg)
        if job_id:
            report_epoch(job_id, ep, epochs, tr_loss, va_loss, tr_acc, va_acc, lr, log_msg)
        if training_model_id and job_id and (ep % max(1, int(checkpoint_frequency)) == 0 or ep == int(epochs) or improved):
            save_checkpoint(training_model_id, job_id, ep, last_ckpt_dict, tr_loss, va_loss, va_acc, is_best=improved)

        if early_stopping_patience > 0 and no_improve >= early_stopping_patience:
            print(f"[NumPy] Early stopping at epoch {ep}")
            break

    te_loss, te_acc = eval_split(X_te, y_te)
    try:
        from . import app as ex_app
        ex_app.plot(f"{model_name or 'NumPy MLP'} Loss", [h["train_loss"] for h in history], kind="line")
    except Exception:
        pass

    return {
        "epochs_completed": len(history),
        "final_train_loss": history[-1]["train_loss"] if history else 0.0,
        "final_val_loss": history[-1]["val_loss"] if history else 0.0,
        "final_val_acc": history[-1]["val_acc"] if history else 0.0,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "checkpoint": last_ckpt_dict,
    }


def run_managed_training_job(cfg):
    job_id = cfg["job_id"]
    model_id = cfg["training_model_id"]
    dataset_id = cfg["dataset_id"]
    feat_cols = cfg["feature_columns"]
    label_col = cfg["label_column"]
    split_cfg = cfg["split_config"]
    hyper = cfg["hyperparams"]
    layers_cfg = cfg.get("layers", [])
    hidden_dims = [int(l["out_features"]) for l in layers_cfg[:-1]] if len(layers_cfg) > 1 else [16, 8]
    hidden_act = layers_cfg[0].get("activation", "relu") if layers_cfg else "relu"

    X, raw_y, _, _ = get_dataset_arrays(dataset_id, feat_cols, label_col)
    task = "regression" if hyper.get("loss_function") == "mse" else "classification"
    y_arg = [float(v) for v in raw_y] if task == "regression" else raw_y

    return train_numpy_mlp(
        X=X,
        y=y_arg,
        hidden_dims=hidden_dims,
        epochs=int(hyper.get("epochs", 20)),
        batch_size=int(hyper.get("batch_size", 16)),
        lr=float(hyper.get("learning_rate", 0.01)),
        optimizer=hyper.get("optimizer", "adam"),
        task=task,
        seed=int(hyper.get("seed", 42)),
        model_name=model_id,
        job_id=job_id,
        training_model_id=model_id,
        split_ratios=(
            float(split_cfg.get("train_ratio", 0.7)),
            float(split_cfg.get("val_ratio", 0.15)),
            float(split_cfg.get("test_ratio", 0.15)),
        ),
        val_frequency=int(hyper.get("validation_frequency", 1)),
        checkpoint_frequency=int(hyper.get("checkpoint_frequency", 5)),
        early_stopping_patience=int(hyper.get("early_stopping_patience", 0)),
        hidden_activation=hidden_act,
    )
