"""Task 16 helpers — neural networks with Keras on Fashion MNIST and California Housing.

  load_fashion()   Fashion MNIST (first 5 000 training images = validation set, pixels scaled to 0-1)
  load_housing()   California Housing (80/20 test split, 25 % of the rest = validation, features standardised with train statistics)
  ScoreKeeper      rubric PASS/FAIL checks + numeric metrics per phase  ->  scores/phaseNN.json
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; os.environ["GLOG_minloglevel"] = "3"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # CPU-only, silence TensorFlow start-up noise
import gzip, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA, ART, SCORE_DIR = BASE / "data", BASE / "artifacts", BASE / "scores"
ART.mkdir(exist_ok=True); SCORE_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def tf_keras():
    import tensorflow as tf, keras
    tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
    return tf, keras


def seed_all(s=42):
    tf, keras = tf_keras(); keras.utils.set_random_seed(s)


# ----------------------------------------------------------------------------- data
def _idx(fname, kind):
    raw = gzip.open(DATA / fname).read()
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28) if kind == "img" else np.frombuffer(raw, np.uint8, offset=8)


def load_fashion():
    """-> X_train, y_train, X_valid, y_valid, X_test, y_test  (X float32 in [0,1], y int). Validation = first 5 000 of the 60 000 training images."""
    Xf, yf = _idx("train-images-idx3-ubyte.gz", "img"), _idx("train-labels-idx1-ubyte.gz", "lab")
    Xt, yt = _idx("t10k-images-idx3-ubyte.gz", "img"), _idx("t10k-labels-idx1-ubyte.gz", "lab")
    f = lambda a: (a / 255.0).astype("float32")
    return f(Xf[5000:]), yf[5000:].astype("int64"), f(Xf[:5000]), yf[:5000].astype("int64"), f(Xt), yt.astype("int64")


def load_housing(seed=42):
    """-> X_train, y_train, X_valid, y_valid, X_test, y_test, feature_names (standardised with TRAIN statistics; target in units of $100 000)."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    h = pd.read_csv(DATA / "housing.csv"); h["total_bedrooms"] = h["total_bedrooms"].fillna(h["total_bedrooms"].median())
    h = pd.concat([h.drop(columns=["ocean_proximity"]), pd.get_dummies(h["ocean_proximity"], prefix="ocean").astype(float)], axis=1)
    y = (h.pop("median_house_value") / 1e5).values.astype("float32"); names = list(h.columns); X = h.values.astype("float32")
    X_tf, X_test, y_tf, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train, X_valid, y_train, y_valid = train_test_split(X_tf, y_tf, test_size=0.25, random_state=seed)
    sc = StandardScaler().fit(X_train); g = lambda a: sc.transform(a).astype("float32")
    return g(X_train), y_train, g(X_valid), y_valid, g(X_test), y_test, names


# ----------------------------------------------------------------------------- small helpers
def hist_df(history):
    d = pd.DataFrame(history.history if hasattr(history, "history") else history); d.index = np.arange(1, len(d) + 1); d.index.name = "epoch"; return d


def epochs_to(series, target):
    """first epoch (1-based) at which a validation-accuracy series reaches `target`; NaN if never."""
    s = np.asarray(series); hit = np.flatnonzero(s >= target); return float(hit[0] + 1) if len(hit) else float("nan")


def n_params(model): return int(model.count_params())


def mlp(layers=(300, 100), n_out=10, act="relu", init="glorot_uniform", out_act="softmax", input_shape=(28, 28), bn=False, bn_before_act=True, dropout=0.0, l2=0.0, max_norm=None, name=None):
    """Fashion-MNIST style Sequential MLP; options toggle the Phase 6-8 ingredients."""
    tf, keras = tf_keras(); L = keras.layers; reg = keras.regularizers.l2(l2) if l2 else None; con = keras.constraints.max_norm(max_norm) if max_norm else None
    m = keras.Sequential(name=name); m.add(keras.Input(shape=input_shape)); m.add(L.Flatten())
    if bn: m.add(L.BatchNormalization())
    for u in layers:
        if dropout: m.add(L.Dropout(dropout))
        if bn and bn_before_act:
            m.add(L.Dense(u, kernel_initializer=init, use_bias=False, kernel_regularizer=reg, kernel_constraint=con)); m.add(L.BatchNormalization()); m.add(L.Activation(act))
        else:
            m.add(L.Dense(u, activation=act, kernel_initializer=init, kernel_regularizer=reg, kernel_constraint=con))
            if bn: m.add(L.BatchNormalization())
    if dropout: m.add(L.Dropout(dropout))
    m.add(L.Dense(n_out, activation=out_act)); return m


def fit_quiet(model, X, y, epochs, validation_data=None, batch_size=32, callbacks=None, seed=42, **kw):
    seed_all(seed); t0 = time.time(); h = model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_data=validation_data, callbacks=callbacks, verbose=0, **kw)
    d = hist_df(h); d.attrs["seconds"] = time.time() - t0; return d


# ----------------------------------------------------------------------------- scoring
def _jsonable(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


class ScoreKeeper:
    """Collects PASS/FAIL rubric checks + numeric metrics for one phase and saves them to scores/."""

    def __init__(self, phase, title, notebook):
        self.phase, self.title, self.notebook = phase, title, notebook; self.checks, self.metrics = [], {}

    def check(self, name, condition, detail=""):
        ok = bool(condition); self.checks.append({"check": name, "passed": ok, "detail": str(detail)})
        print(("✅ PASS  " if ok else "❌ FAIL  ") + name + (f"   → {detail}" if detail != "" else "")); return ok

    def metric(self, name, value): self.metrics[name] = value

    @property
    def score(self): return 100.0 * sum(c["passed"] for c in self.checks) / max(len(self.checks), 1)

    def save(self):
        passed = sum(c["passed"] for c in self.checks)
        out = {"phase": self.phase, "title": self.title, "notebook": self.notebook, "checks_passed": passed, "checks_total": len(self.checks), "score": round(self.score, 1),
               "checks": self.checks, "metrics": self.metrics, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(SCORE_DIR / f"phase{self.phase:02d}.json", "w") as f: json.dump(out, f, indent=2, default=_jsonable)
        print(f"\n=== Phase {self.phase} score: {passed}/{len(self.checks)} checks passed = {self.score:.1f}% (saved to scores/phase{self.phase:02d}.json) ===")


def load_metric(phase, key, default=None):
    try: return json.load(open(SCORE_DIR / f"phase{phase:02d}.json"))["metrics"].get(key, default)
    except Exception: return default
