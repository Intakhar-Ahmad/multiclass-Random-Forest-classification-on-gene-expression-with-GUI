# -*- coding: utf-8 -*-
"""
Multiclass Random Forest (Scikit-learn only) GUI with Tkinter
============================================================

Excel expectations:
- metadata       (must have columns: SampleID, Y_multiclass)
- expression     (rows indexed by SampleID; columns = features/genes)
- label_mapping  (optional; columns: ClassName, ClassID). If missing, names default to Class0..K.

Outputs:
- metrics_summary.csv
- rf_report.txt
- rf_confusion_matrix.png
- rf_roc_ovr.png
- rf_predictions.csv
- (optional) rf_predictions_perfold.csv  [if toggle ON]
- pca_true.png, pca_pred.png  [PCA sanity-check plots]

Run:
  python multiclass_rf_tk.py

Requires:
  pip install scikit-learn pandas numpy matplotlib openpyxl
"""

import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# -----------------------------
# Data utilities
# -----------------------------
def load_dataset(xls_path: Path, log=lambda *a, **k: None):
    log(f"Loading dataset: {xls_path}")
    if not xls_path.exists():
        raise FileNotFoundError(f"Excel file not found: {xls_path}")

    try:
        meta = pd.read_excel(xls_path, sheet_name="metadata")
        expr = pd.read_excel(xls_path, sheet_name="expression", index_col=0)
    except ValueError as e:
        raise ValueError("Excel must contain sheets: 'metadata' and 'expression'") from e

    if "SampleID" not in meta.columns:
        raise ValueError("metadata sheet must include a 'SampleID' column.")
    if "Y_multiclass" not in meta.columns:
        raise ValueError("metadata sheet must include 'Y_multiclass' (integer class IDs).")

    meta = meta.set_index("SampleID")

    # Optional label mapping
    try:
        labelmap = pd.read_excel(xls_path, sheet_name="label_mapping").sort_values("ClassID")
        class_names = labelmap["ClassName"].tolist()
    except Exception:
        ytemp = meta["Y_multiclass"].dropna().astype(int).unique()
        k = int(ytemp.max()) + 1
        class_names = [f"Class{i}" for i in range(k)]

    common = meta.index.intersection(expr.index)
    if len(common) == 0:
        raise ValueError("No overlapping SampleID between metadata and expression.")

    X = expr.loc[common].copy()
    y = meta.loc[common, "Y_multiclass"].astype(int).values

    log(f"Samples: {len(common)} | Features: {X.shape[1]} | Classes: {len(class_names)}")
    return X, y, class_names


def plot_confusion(cm, class_names, title, out_png):
    fig = plt.figure(figsize=(6, 5))
    ax = plt.gca()
    ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_ovr(y_true, y_score, class_names, title, out_png):
    n_classes = len(class_names)
    y_bin = np.eye(n_classes)[y_true]
    fpr, tpr, roc_auc_vals = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc_vals[i] = auc(fpr[i], tpr[i])

    # micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_score.ravel())
    roc_auc_vals["micro"] = auc(fpr["micro"], tpr["micro"])

    macro_auc = float(np.mean([roc_auc_vals[i] for i in range(n_classes)]))

    fig = plt.figure(figsize=(6.5, 5.5))
    ax = plt.gca()
    for i in range(n_classes):
        ax.plot(fpr[i], tpr[i], label=f"{class_names[i]} (AUC={roc_auc_vals[i]:.3f})")
    ax.plot(fpr["micro"], tpr["micro"], linestyle="--", label=f"micro (AUC={roc_auc_vals['micro']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle=":")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} | macro AUC={macro_auc:.3f}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_pca_plots(X, y, y_pred, class_names, outdir, log=lambda *a, **k: None):
    # Standardize then PCA to 2D (for visualization only)
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xz = scaler.fit_transform(X.values)
    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(Xz)

    # Plot by TRUE labels
    fig = plt.figure(figsize=(6.2, 5.2))
    ax = plt.gca()
    for i in range(len(class_names)):
        ax.scatter(Xp[y == i, 0], Xp[y == i, 1], label=class_names[i], s=18)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("PCA (colored by TRUE class)")
    ax.legend(loc="best", fontsize=8, markerscale=1.2)
    fig.tight_layout()
    fig.savefig(outdir / "pca_true.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot by PREDICTED labels
    fig = plt.figure(figsize=(6.2, 5.2))
    ax = plt.gca()
    for i in range(len(class_names)):
        ax.scatter(Xp[y_pred == i, 0], Xp[y_pred == i, 1], label=class_names[i], s=18)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("PCA (colored by PREDICTED class)")
    ax.legend(loc="best", fontsize=8, markerscale=1.2)
    fig.tight_layout()
    fig.savefig(outdir / "pca_pred.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    log("Saved PCA plots: pca_true.png, pca_pred.png")


def sequential_cv_predict(model, X, y, skf, on_fold=lambda *a, **k: None, save_per_fold=False):
    n = len(y)
    n_classes = len(np.unique(y))
    y_proba = np.zeros((n, n_classes), dtype=float)
    y_pred = np.zeros(n, dtype=int)
    fold_ids = np.zeros(n, dtype=int)  # which fold a sample was tested in (1..K)
    perfold_rows = []

    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        on_fold(i)
        model.fit(X.iloc[tr], y[tr])
        proba = model.predict_proba(X.iloc[te])
        y_proba[te] = proba
        y_pred[te] = np.argmax(proba, axis=1)
        fold_ids[te] = i

        if save_per_fold:
            for idx_pos, idx in enumerate(te):
                row = {
                    "fold": i,
                    "SampleID": X.index[idx],
                    "true_id": int(y[idx]),
                    "pred_id": int(y_pred[idx])
                }
                for c in range(n_classes):
                    row[f"proba_{c}"] = float(proba[idx_pos, c])
                perfold_rows.append(row)

    perfold_df = pd.DataFrame(perfold_rows) if save_per_fold else None
    return y_pred, y_proba, fold_ids, perfold_df


def run_pipeline(infile: Path, outdir: Path, n_estimators=300, cv_folds=5,
                 save_per_fold=False, log=lambda *a, **k: None, progress=lambda v: None):
    outdir.mkdir(parents=True, exist_ok=True)
    X, y, class_names = load_dataset(infile, log=log)

    log(f"Training RandomForest (n_estimators={n_estimators}, folds={cv_folds})")
    rf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42
    )

    skf = StratifiedKFold(n_splits=int(cv_folds), shuffle=True, random_state=42)
    total_folds = int(cv_folds)

    def on_fold(i):
        log(f"  Fold {i}/{total_folds} ...")
        progress(i)

    y_pred, y_proba, fold_ids, perfold_df = sequential_cv_predict(
        rf, X, y, skf, on_fold=on_fold, save_per_fold=save_per_fold
    )

    # Metrics
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")
    try:
        auc_macro = roc_auc_score(y, y_proba, multi_class="ovr", average="macro")
    except Exception:
        auc_macro = float("nan")

    # Reports
    metrics_df = pd.DataFrame([{
        "model": "RandomForest",
        "cv_folds": int(cv_folds),
        "n_estimators": int(n_estimators),
        "accuracy": acc,
        "f1_macro": f1,
        "auc_macro_ovr": auc_macro
    }])
    metrics_csv = outdir / "metrics_summary.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    report_txt = classification_report(y, y_pred, target_names=class_names, digits=4, zero_division=0)
    (outdir / "rf_report.txt").write_text(
        f"Accuracy: {acc:.4f}\nF1_macro: {f1:.4f}\nAUC_macro(OvR): {auc_macro:.4f}\n\n{report_txt}",
        encoding="utf-8"
    )

    # Confusion matrix & ROC
    cm = confusion_matrix(y, y_pred)
    plot_confusion(cm, class_names, "RF Confusion Matrix", outdir / "rf_confusion_matrix.png")
    plot_roc_ovr(y, y_proba, class_names, "RF ROC (OvR)", outdir / "rf_roc_ovr.png")

    # Per-sample predictions
    pred_df = pd.DataFrame({
        "SampleID": X.index,
        "true_id": y,
        "true_name": [class_names[i] for i in y],
        "pred_id": y_pred,
        "pred_name": [class_names[i] for i in y_pred],
        "cv_fold": fold_ids
    })
    for i, cname in enumerate(class_names):
        pred_df[f"proba_{i}_{cname}"] = y_proba[:, i]
    pred_df.to_csv(outdir / "rf_predictions.csv", index=False)

    if save_per_fold and perfold_df is not None:
        perfold_df.to_csv(outdir / "rf_predictions_perfold.csv", index=False)
        log("Saved per-fold predictions: rf_predictions_perfold.csv")

    # PCA sanity check plots
    make_pca_plots(X, y, y_pred, class_names, outdir, log=log)

    log("Done.")
    return {
        "metrics_csv": str(metrics_csv),
        "confusion_png": str(outdir / "rf_confusion_matrix.png"),
        "roc_png": str(outdir / "rf_roc_ovr.png"),
        "report_txt": str(outdir / "rf_report.txt"),
        "predictions_csv": str(outdir / "rf_predictions.csv"),
        "pca_true_png": str(outdir / "pca_true.png"),
        "pca_pred_png": str(outdir / "pca_pred.png"),
        "perfold_csv": str(outdir / "rf_predictions_perfold.csv") if save_per_fold else ""
    }

# -----------------------------
# Tkinter GUI
# -----------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Multiclass RF (Scikit-learn only)")
        self.geometry("900x640")
        self.resizable(True, True)

        self.in_var = tk.StringVar()
        self.out_var = tk.StringVar()
        self.estimators_var = tk.IntVar(value=300)
        self.folds_var = tk.IntVar(value=5)
        self.save_perfold_var = tk.BooleanVar(value=True)  # default ON

        self._build_widgets()

    def _build_widgets(self):
        pad = {"padx": 10, "pady": 6}
        frm = ttk.Frame(self)
        frm.pack(fill="both", expand=True, **pad)

        # Row 1: Input file
        row1 = ttk.Frame(frm); row1.pack(fill="x", **pad)
        ttk.Label(row1, text="Excel file:").pack(side="left")
        ttk.Entry(row1, textvariable=self.in_var, width=70).pack(side="left", padx=6)
        ttk.Button(row1, text="Browse...", command=self.browse_in).pack(side="left")

        # Row 2: Output folder
        row2 = ttk.Frame(frm); row2.pack(fill="x", **pad)
        ttk.Label(row2, text="Output folder:").pack(side="left")
        ttk.Entry(row2, textvariable=self.out_var, width=70).pack(side="left", padx=6)
        ttk.Button(row2, text="Choose...", command=self.browse_out).pack(side="left")

        # Row 3: Params + toggles
        row3 = ttk.Frame(frm); row3.pack(fill="x", **pad)
        ttk.Label(row3, text="n_estimators:").pack(side="left")
        ttk.Spinbox(row3, from_=10, to=1000, increment=10, textvariable=self.estimators_var, width=8).pack(side="left", padx=8)
        ttk.Label(row3, text="CV folds:").pack(side="left")
        ttk.Spinbox(row3, from_=2, to=10, increment=1, textvariable=self.folds_var, width=5).pack(side="left", padx=8)
        ttk.Checkbutton(row3, text="Save per-fold predictions", variable=self.save_perfold_var).pack(side="left", padx=12)
        ttk.Button(row3, text="Run", command=self.on_run).pack(side="right")

        # Row 4: Progress
        row4 = ttk.Frame(frm); row4.pack(fill="x", **pad)
        ttk.Label(row4, text="Progress:").pack(side="left")
        self.pbar = ttk.Progressbar(row4, length=520, mode="determinate")
        self.pbar.pack(side="left", padx=8)

        # Row 5: Log + Metrics preview
        row5 = ttk.Frame(frm); row5.pack(fill="both", expand=True, **pad)
        left = ttk.Frame(row5); left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(row5); right.pack(side="left", fill="both", expand=True, padx=10)

        ttk.Label(left, text="Log:").pack(anchor="w")
        self.txt = tk.Text(left, height=16, wrap="word")
        self.txt.pack(fill="both", expand=True)
        self.txt.configure(state="disabled")

        ttk.Label(right, text="Metrics preview:").pack(anchor="w")
        self.tree = ttk.Treeview(right, columns=("model","cv_folds","n_estimators","accuracy","f1_macro","auc_macro_ovr"), show="headings", height=8)
        for col in ("model","cv_folds","n_estimators","accuracy","f1_macro","auc_macro_ovr"):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=120 if col!="model" else 140, anchor="center")
        self.tree.pack(fill="both", expand=True)

        # Footer
        row6 = ttk.Frame(frm); row6.pack(fill="x", **pad)
        ttk.Label(row6, text="Sheets required: metadata, expression; Optional: label_mapping").pack(anchor="w")

    def log(self, msg: str):
        self.txt.configure(state="normal")
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")
        self.txt.configure(state="disabled")
        self.update_idletasks()

    def browse_in(self):
        path = filedialog.askopenfilename(
            title="Select Excel dataset",
            filetypes=[("Excel files", "*.xlsx *.xls")]
        )
        if path:
            self.in_var.set(path)

    def browse_out(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.out_var.set(path)

    def _update_metrics_table(self, metrics_csv_path: Path):
        for r in self.tree.get_children():
            self.tree.delete(r)
        try:
            df = pd.read_csv(metrics_csv_path)
            for _, row in df.iterrows():
                vals = [row.get(c, "") for c in ("model","cv_folds","n_estimators","accuracy","f1_macro","auc_macro_ovr")]
                self.tree.insert("", "end", values=vals)
        except Exception as e:
            self.log(f"Could not load metrics for preview: {e}")

    def on_run(self):
        infile = Path(self.in_var.get()).expanduser()
        outdir = Path(self.out_var.get()).expanduser()

        if not infile.exists():
            messagebox.showerror("Error", "Please select a valid Excel file.")
            return
        if not outdir.exists():
            try:
                outdir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Error", f"Cannot create output folder:\n{e}")
                return

        n_estimators = int(self.estimators_var.get())
        folds = int(self.folds_var.get())
        save_perfold = bool(self.save_perfold_var.get())

        if folds < 2:
            messagebox.showerror("Error", "CV folds must be at least 2.")
            return

        self.pbar.configure(maximum=folds, value=0)
        self.log("Starting run...")

        def update_progress(val):
            self.pbar.configure(value=val)
            self.update_idletasks()

        def task():
            try:
                outputs = run_pipeline(
                    infile=infile,
                    outdir=outdir,
                    n_estimators=n_estimators,
                    cv_folds=folds,
                    save_per_fold=save_perfold,
                    log=self.log,
                    progress=update_progress
                )
                self.log("Outputs:")
                for k, v in outputs.items():
                    if v:
                        self.log(f"  {k}: {v}")
                self._update_metrics_table(Path(outputs["metrics_csv"]))
                messagebox.showinfo("Done", "Run completed successfully.")
            except Exception as e:
                self.log("ERROR:\n" + traceback.format_exc())
                messagebox.showerror("Error", str(e))

        threading.Thread(target=task, daemon=True).start()


if __name__ == "__main__":
    app = App()
    app.mainloop()
