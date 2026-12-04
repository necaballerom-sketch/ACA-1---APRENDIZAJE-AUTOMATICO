"""
Entrenamiento comparativo, evaluación cuantitativa y generación de visualizaciones
para 3 modelos de Machine Learning (Regresión Logística, XGBoost y Red Neuronal MLP PyTorch).

Proyecto Integrador ACA 1 - Aprendizaje Automático (CUN)
Integrantes: Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from mlp_model import TabularRiskMLP


RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "dias_entrega_real",
    "dias_entrega_estimada",
    "dias_retraso",
    "es_tardio",
    "ratio_entrega_estimada",
    "horas_aprobacion",
    "dias_despacho_carrier",
    "dias_transito",
    "num_items",
    "num_productos_unicos",
    "num_vendedores",
    "precio_total",
    "flete_total",
    "ratio_flete_precio",
    "precio_promedio_item",
    "pago_total",
    "num_cuotas",
    "num_pagos",
    "peso_total_g",
    "volumen_total_cm3",
    "fotos_promedio",
    "longitud_descripcion",
    "distancia_km",
    "mismo_estado",
    "mes_compra",
    "dia_semana_compra",
    "hora_compra",
    "es_fin_de_semana",
    "tasa_insatisfaccion_vendedor",
    "log_pedidos_vendedor",
]

CATEGORICAL_FEATURES = [
    "categoria_agrupada",
    "estado_cliente_agrupado",
    "metodo_pago_principal",
]


def set_seeds(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_oof_seller_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    smoothing: float = 15.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Codificación objetivo suavizada (m-estimate Bayesiano) fuera de pliegue (OOF)
    para el historial del vendedor, calculada estrictamente sobre Train para evitar fuga de datos.
    """
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    global_mean = float(train_df["insatisfecho"].mean())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    oof_rate = np.full(len(train_df), global_mean, dtype=float)
    oof_cnt = np.zeros(len(train_df), dtype=float)

    for tr_idx, hold_idx in skf.split(train_df, train_df["insatisfecho"]):
        tr_sub = train_df.iloc[tr_idx]
        stats = tr_sub.groupby("seller_id_principal")["insatisfecho"].agg(["sum", "count"])
        smoothed = (stats["sum"] + smoothing * global_mean) / (stats["count"] + smoothing)
        hold_sellers = train_df.iloc[hold_idx]["seller_id_principal"]
        oof_rate[hold_idx] = hold_sellers.map(smoothed).fillna(global_mean).to_numpy()
        oof_cnt[hold_idx] = hold_sellers.map(stats["count"]).fillna(0.0).to_numpy()

    train_df["tasa_insatisfaccion_vendedor"] = oof_rate
    train_df["log_pedidos_vendedor"] = np.log1p(oof_cnt)

    # Estadísticas globales de Train aplicadas a Val y Test
    full_stats = train_df.groupby("seller_id_principal")["insatisfecho"].agg(["sum", "count"])
    full_smoothed = (full_stats["sum"] + smoothing * global_mean) / (full_stats["count"] + smoothing)

    for split_df in (val_df, test_df):
        split_df["tasa_insatisfaccion_vendedor"] = (
            split_df["seller_id_principal"].map(full_smoothed).fillna(global_mean)
        )
        split_df["log_pedidos_vendedor"] = np.log1p(
            split_df["seller_id_principal"].map(full_stats["count"]).fillna(0.0)
        )

    seller_meta = {
        "global_mean": round(global_mean, 4),
        "median_log_pedidos": round(float(np.median(train_df["log_pedidos_vendedor"])), 4),
        "smoothing_m": smoothing,
        "vendedores_unicos_train": int(len(full_stats)),
    }
    return train_df, val_df, test_df, seller_meta


def build_preprocessor() -> ColumnTransformer:
    """Construye el pipeline de preprocesamiento numérico y categórico."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Selecciona el umbral óptimo en el conjunto de validación maximizando F1-Score."""
    thresholds = np.linspace(0.20, 0.80, 121)
    best_thr, best_f1 = 0.50, -1.0
    for thr in thresholds:
        f1 = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 3)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    train_seconds: float,
    infer_ms_1k: float,
) -> dict:
    """Calcula métricas estadísticas y valor económico estimado de intervención CRM."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Modelo financiero CRM (valores en reales brasileños R$):
    # Costo acción preventiva (cupón + contacto): R$ 15
    # Pérdida esperada CLV por cliente insatisfecho: R$ 120; tasa recuperación proactiva: 35% -> R$ 42 recuperados
    # Beneficio neto por TP = +27 R$, costo por FP = -15 R$
    net_gain_test = float(tp * 27.0 - fp * 15.0)
    net_gain_per_10k = net_gain_test * (10000.0 / len(y_true))

    # Precisión y Lift en el decil de mayor riesgo (Top 10% alertas prioritarias CRM)
    top_k = max(int(len(y_true) * 0.10), 1)
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    prec_top10 = float(y_true[top_idx].mean())
    base_rate = float(y_true.mean())
    lift_top10 = prec_top10 / max(base_rate, 1e-6)

    # Umbral económicamente óptimo sobre el mismo set? No: mantenemos el umbral de validación
    # y también reportamos ahorro bajo política de intervención Top 10% (1,000 alertas / 10k pedidos)
    tp_top10 = float(y_true[top_idx].sum())
    fp_top10 = float(top_k - tp_top10)
    ahorro_top10_10k = (tp_top10 * 27.0 - fp_top10 * 15.0) * (10000.0 / len(y_true))

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "precision_top10": round(prec_top10, 4),
        "lift_top10": round(lift_top10, 2),
        "threshold": float(threshold),
        "train_seconds": round(float(train_seconds), 2),
        "infer_ms_1k": round(float(infer_ms_1k), 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "ahorro_neto_10k_brl": round(float(ahorro_top10_10k), 0),
        "ahorro_umbral_f1_10k_brl": round(float(net_gain_per_10k), 0),
    }


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pos_weight: float,
    max_epochs: int = 35,
    batch_size: int = 512,
    patience: int = 7,
) -> tuple[TabularRiskMLP, dict, float]:
    """Entrena la Red Neuronal Tabular PyTorch con early stopping sobre Val ROC-AUC."""
    set_seeds(RANDOM_STATE)
    device = torch.device("cpu")
    model = TabularRiskMLP(input_dim=X_train.shape[1], hidden_dim=128, dropout=0.25).to(device)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_auc": []}
    best_auc = -1.0
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += loss.item() * len(xb)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_auc = float(roc_auc_score(y_val, val_probs))

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_auc"].append(round(val_auc, 4))

        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history, elapsed


def predict_mlp_probs(model: TabularRiskMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).cpu().numpy()


def generate_figures(
    df: pd.DataFrame,
    y_test: np.ndarray,
    probs_test: dict[str, np.ndarray],
    metrics: dict[str, dict],
    mlp_history: dict,
    feature_names: list[str],
    xgb_importances: np.ndarray,
    fig_dir: Path,
) -> None:
    """Genera gráficos de alta resolución (300 DPI) para notebook, póster y video."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    palette = {
        "Regresión Logística": "#64748B",
        "XGBoost": "#0F766E",
        "Red Neuronal MLP (PyTorch)": "#2563EB",
    }

    # --- Figura 1: EDA - Impacto del retraso logístico y distribución de puntajes ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=240)
    score_counts = df["review_score"].value_counts().sort_index()
    colors_score = ["#DC2626", "#EF4444", "#F59E0B", "#10B981", "#059669"]
    bars = axes[0].bar(score_counts.index.astype(str), score_counts.values, color=colors_score, width=0.62)
    axes[0].set_title("Distribución de Calificaciones (Review Score)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
    axes[0].set_xlabel("Puntaje de Reseña (1-3: Insatisfecho | 4-5: Satisfecho)", fontsize=10, color="#334155")
    axes[0].set_ylabel("Número de Pedidos Entregados", fontsize=10, color="#334155")
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    for b in bars:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 700, f"{int(h):,}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E293B")

    bins = [-60, -10, -3, 0, 3, 7, 15, 120]
    labels = ["<-10d\n(Muy antes)", "-10 a -3d", "-3 a 0d\n(A tiempo)", "0 a +3d\n(Leve)", "+3 a +7d", "+7 a +15d", ">+15d\n(Crítico)"]
    delay_bin = pd.cut(df["dias_retraso"], bins=bins, labels=labels)
    rate_by_delay = df.groupby(delay_bin, observed=False)["insatisfecho"].mean() * 100
    bar_colors = ["#0EA5E9", "#0EA5E9", "#14B8A6", "#F59E0B", "#EA580C", "#DC2626", "#991B1B"]
    bars2 = axes[1].bar(range(len(rate_by_delay)), rate_by_delay.values, color=bar_colors, width=0.65)
    axes[1].set_xticks(range(len(rate_by_delay)))
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Tasa de Insatisfacción según Desviación de Entrega", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
    axes[1].set_ylabel("Clientes Insatisfechos (%)", fontsize=10, color="#334155")
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    for b in bars2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")

    plt.tight_layout(pad=2.0)
    fig.savefig(fig_dir / "01_eda_insatisfaccion_logistica.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figura 2: Curvas ROC y Precision-Recall comparativas ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=240)
    for name, probs in probs_test.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        lw = 2.6 if name == "XGBoost" else 2.1
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {metrics[name]['roc_auc']:.4f})", color=palette[name], linewidth=lw)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {metrics[name]['pr_auc']:.4f})", color=palette[name], linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2, label="Azar (AUC = 0.5000)")
    axes[0].set_title("Curva ROC Comparativa (Conjunto de Prueba)", fontsize=12.5, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=10)
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (TPR)", fontsize=10)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)
    axes[0].grid(True)

    base_rate = float(y_test.mean())
    axes[1].axhline(base_rate, linestyle="--", color="#94A3B8", linewidth=1.2, label=f"Línea base ({base_rate:.3f})")
    axes[1].set_title("Curva Precision-Recall Comparativa (Test)", fontsize=12.5, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Recall (Sensibilidad clase Insatisfecho)", fontsize=10)
    axes[1].set_ylabel("Precision (Valor Predictivo Positivo)", fontsize=10)
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", fontsize=9)
    axes[1].grid(True)

    plt.tight_layout(pad=2.0)
    fig.savefig(fig_dir / "02_roc_pr_comparativa.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figura 3: Matrices de Confusión de los 3 Modelos ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=240)
    cmaps = ["PuBu", "YlGnBu", "Blues"]
    for ax, (name, m), cmap in zip(axes, metrics.items(), cmaps):
        cm_dict = m["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt=",d",
            cmap=cmap,
            cbar=False,
            ax=ax,
            annot_kws={"size": 11.5, "weight": "bold"},
            linewidths=1.2,
            linecolor="white",
        )
        ax.set_title(f"{name}\n(Umbral={m['threshold']:.2f} | F1={m['f1']:.3f})", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticklabels(["Satisfecho (0)", "Insatisfecho (1)"], fontsize=9)
        ax.set_yticklabels(["Satisfecho (0)", "Insatisfecho (1)"], fontsize=9, rotation=0)
        ax.set_xlabel("Predicción", fontsize=9.5)
        ax.set_ylabel("Real", fontsize=9.5)

    plt.tight_layout(pad=1.8)
    fig.savefig(fig_dir / "03_matrices_confusion.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figura 4: Curvas de entrenamiento de la Red Neuronal PyTorch ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=240)
    ep = mlp_history["epoch"]
    axes[0].plot(ep, mlp_history["train_loss"], label="Train Loss (BCE Ponderada)", color="#1D4ED8", linewidth=2.2, marker="o", markersize=3.5)
    axes[0].plot(ep, mlp_history["val_loss"], label="Validation Loss", color="#DC2626", linewidth=2.2, marker="s", markersize=3.5)
    axes[0].set_title("Convergencia de Pérdida - Red Neuronal PyTorch MLP", fontsize=11.8, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("BCEWithLogitsLoss")
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(True)

    axes[1].plot(ep, mlp_history["val_auc"], label="Validation ROC-AUC", color="#0F766E", linewidth=2.4, marker="o", markersize=4)
    best_ep = ep[int(np.argmax(mlp_history["val_auc"]))]
    best_val = max(mlp_history["val_auc"])
    axes[1].axvline(best_ep, linestyle="--", color="#F59E0B", linewidth=1.5, label=f"Mejor época ({best_ep}: AUC={best_val:.4f})")
    axes[1].set_title("Evolución de ROC-AUC en Validación (Early Stopping)", fontsize=11.8, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend(frameon=True, facecolor="white")
    axes[1].grid(True)

    plt.tight_layout(pad=2.0)
    fig.savefig(fig_dir / "04_pytorch_mlp_curvas.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figura 5: Top 12 Drivers Predictivos (XGBoost) & Impacto de Negocio ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=240, gridspec_kw={"width_ratios": [1.35, 1]})
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": xgb_importances})
        .sort_values("importance", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    clean_names = (
        imp_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
    )
    axes[0].barh(clean_names, imp_df["importance"] * 100, color="#0F766E", height=0.68)
    axes[0].set_title("Top 12 Variables Predictivas (Importancia Gain - XGBoost)", fontsize=11.8, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Importancia Relativa (%)")
    axes[0].grid(axis="x")
    axes[0].set_axisbelow(True)

    model_names = list(metrics.keys())
    short_labels = ["Regresión\nLogística", "XGBoost\n(Ensamble)", "Red Neuronal\nMLP (PyTorch)"]
    savings = [metrics[m]["ahorro_neto_10k_brl"] / 1000.0 for m in model_names]
    prec10 = [metrics[m]["precision_top10"] * 100.0 for m in model_names]
    bars_sav = axes[1].bar(short_labels, savings, color=["#64748B", "#0F766E", "#2563EB"], width=0.52)
    max_sav = max(savings) if savings else 10.0
    axes[1].set_ylim(0, max_sav * 1.28)
    axes[1].set_title("Valor Económico CRM - Política Top 10% Riesgo\n(Ahorro Neto por cada 10,000 pedidos)", fontsize=11.3, fontweight="bold", color="#0F172A", pad=10)
    axes[1].set_ylabel("Ahorro Neto Estimado (Miles de R$)")
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    for b, p10 in zip(bars_sav, prec10):
        h = b.get_height()
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            h + max_sav * 0.03,
            f"R$ {h:.1f}k\n(Prec@10%: {p10:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    plt.tight_layout(pad=2.0)
    fig.savefig(fig_dir / "05_importancia_e_impacto_negocio.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_training_pipeline(base_dir: Path) -> dict:
    """Ejecuta split estratificado, preprocesamiento, entrenamiento de 3 modelos y exportación."""
    set_seeds(RANDOM_STATE)
    data_path = base_dir / "data" / "processed" / "olist_master_dataset.parquet"
    df = pd.read_parquet(data_path)

    # Split estratificado 70% Train / 15% Val / 15% Test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["insatisfecho"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["insatisfecho"], random_state=RANDOM_STATE
    )

    # Ingeniería de reputación histórica de vendedor estrictamente sin fuga de datos
    train_df, val_df, test_df, seller_meta = add_oof_seller_features(train_df, val_df, test_df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preprocessor = build_preprocessor()

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])
    X_test = preprocessor.transform(test_df[feature_cols])

    y_train = train_df["insatisfecho"].to_numpy()
    y_val = val_df["insatisfecho"].to_numpy()
    y_test = test_df["insatisfecho"].to_numpy()

    feature_names = list(preprocessor.get_feature_names_out())
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    # --- MODELO 1: Regresión Logística Regularizada (Clásico Lineal) ---
    t0 = time.perf_counter()
    lr_model = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_model.fit(X_train, y_train)
    lr_time = time.perf_counter() - t0

    lr_val_prob = lr_model.predict_proba(X_val)[:, 1]
    lr_thr = find_optimal_threshold(y_val, lr_val_prob)

    t_inf = time.perf_counter()
    lr_test_prob = lr_model.predict_proba(X_test)[:, 1]
    lr_inf_ms = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / len(X_test))

    # --- MODELO 2: XGBoost (Ensamble Gradient Boosting) ---
    t0 = time.perf_counter()
    xgb_model = XGBClassifier(
        n_estimators=700,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=10,
        reg_alpha=1.0,
        reg_lambda=2.0,
        scale_pos_weight=pos_weight,
        eval_metric="auc",
        early_stopping_rounds=40,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_time = time.perf_counter() - t0

    xgb_val_prob = xgb_model.predict_proba(X_val)[:, 1]
    xgb_thr = find_optimal_threshold(y_val, xgb_val_prob)

    t_inf = time.perf_counter()
    xgb_test_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_inf_ms = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / len(X_test))

    # --- MODELO 3: Red Neuronal Tabular Profunda (PyTorch MLP) ---
    mlp_model, mlp_history, mlp_time = train_pytorch_mlp(
        X_train, y_train, X_val, y_val, pos_weight=pos_weight
    )
    mlp_val_prob = predict_mlp_probs(mlp_model, X_val)
    mlp_thr = find_optimal_threshold(y_val, mlp_val_prob)

    t_inf = time.perf_counter()
    mlp_test_prob = predict_mlp_probs(mlp_model, X_test)
    mlp_inf_ms = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / len(X_test))

    # Consolidación de métricas en Test
    probs_test = {
        "Regresión Logística": lr_test_prob,
        "XGBoost": xgb_test_prob,
        "Red Neuronal MLP (PyTorch)": mlp_test_prob,
    }
    metrics = {
        "Regresión Logística": compute_metrics(y_test, lr_test_prob, lr_thr, lr_time, lr_inf_ms),
        "XGBoost": compute_metrics(y_test, xgb_test_prob, xgb_thr, xgb_time, xgb_inf_ms),
        "Red Neuronal MLP (PyTorch)": compute_metrics(y_test, mlp_test_prob, mlp_thr, mlp_time, mlp_inf_ms),
    }

    # Guardar artefactos de modelos para la app Streamlit
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib", compress=3)
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib", compress=3)
    joblib.dump(xgb_model, models_dir / "xgboost_model.joblib", compress=3)
    torch.save(
        {
            "state_dict": mlp_model.state_dict(),
            "input_dim": int(X_train.shape[1]),
            "hidden_dim": 128,
            "dropout": 0.25,
        },
        models_dir / "mlp_pytorch.pt",
    )

    # Guardar muestra real del conjunto de prueba (400 casos balanceados) para el explorador de Streamlit
    test_eval_df = test_df[
        ["order_id", "review_score", "insatisfecho"] + feature_cols
    ].copy()
    test_eval_df["prob_lr"] = np.round(lr_test_prob, 4)
    test_eval_df["prob_xgb"] = np.round(xgb_test_prob, 4)
    test_eval_df["prob_mlp"] = np.round(mlp_test_prob, 4)
    sample_pos = test_eval_df[test_eval_df["insatisfecho"] == 1].sample(200, random_state=RANDOM_STATE)
    sample_neg = test_eval_df[test_eval_df["insatisfecho"] == 0].sample(200, random_state=RANDOM_STATE)
    test_sample = pd.concat([sample_pos, sample_neg]).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    test_sample.to_parquet(models_dir / "test_sample_cases.parquet", index=False)

    # Curvas compactas ROC/PR (100 puntos) para Plotly interactivo en Streamlit sin almacenar arrays gigantes
    curves_data = {}
    for name, probs in probs_test.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        idx_roc = np.linspace(0, len(fpr) - 1, 120).astype(int)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        idx_pr = np.linspace(0, len(prec) - 1, 120).astype(int)
        curves_data[name] = {
            "fpr": np.round(fpr[idx_roc], 4).tolist(),
            "tpr": np.round(tpr[idx_roc], 4).tolist(),
            "recall": np.round(rec[idx_pr], 4).tolist(),
            "precision": np.round(prec[idx_pr], 4).tolist(),
        }

    # Importancias top 15 de XGBoost y coeficientes top de Regresión Logística
    top_xgb = (
        pd.DataFrame({"feature": feature_names, "importance": xgb_model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(15)
        .to_dict(orient="records")
    )
    lr_coefs = (
        pd.DataFrame({"feature": feature_names, "coef": lr_model.coef_[0]})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .head(12)[["feature", "coef"]]
        .to_dict(orient="records")
    )

    # Valores por defecto / medianas de Train para la UI de Streamlit
    numeric_defaults = {
        col: round(float(train_df[col].median()), 2) for col in NUMERIC_FEATURES
    }
    categorical_options = {
        col: sorted(train_df[col].dropna().unique().tolist()) for col in CATEGORICAL_FEATURES
    }

    champion = max(metrics.keys(), key=lambda k: metrics[k]["roc_auc"])
    metadata = {
        "split_sizes": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "n_features_raw": len(feature_cols),
        "n_features_encoded": int(X_train.shape[1]),
        "pos_weight": round(pos_weight, 3),
        "seller_encoding": seller_meta,
        "champion_model": champion,
        "metrics_test": metrics,
        "xgb_best_iteration": int(xgb_model.best_iteration),
        "mlp_history": mlp_history,
        "mlp_epochs_trained": len(mlp_history["epoch"]),
        "curves_test": curves_data,
        "top_xgb_features": top_xgb,
        "top_lr_coefs": lr_coefs,
        "numeric_defaults": numeric_defaults,
        "categorical_options": categorical_options,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Guardar resumen EDA para la pestaña de datos en Streamlit sin necesitar el parquet completo
    bins = [-60, -10, -3, 0, 3, 7, 15, 120]
    labels = ["<-10d", "-10 a -3d", "-3 a 0d", "0 a +3d", "+3 a +7d", "+7 a +15d", ">+15d"]
    delay_rate = (
        df.groupby(pd.cut(df["dias_retraso"], bins=bins, labels=labels), observed=False)
        .agg(pedidos=("insatisfecho", "count"), tasa_insatisfaccion=("insatisfecho", "mean"))
        .reset_index()
    )
    delay_rate["dias_retraso"] = delay_rate["dias_retraso"].astype(str)
    delay_rate["tasa_insatisfaccion"] = np.round(delay_rate["tasa_insatisfaccion"] * 100, 2)

    cat_rate = (
        df.groupby("categoria_agrupada")
        .agg(pedidos=("insatisfecho", "count"), tasa_insatisfaccion=("insatisfecho", "mean"))
        .sort_values("tasa_insatisfaccion", ascending=False)
        .reset_index()
    )
    cat_rate["tasa_insatisfaccion"] = np.round(cat_rate["tasa_insatisfaccion"] * 100, 2)

    eda_summary = {
        "retraso_vs_insatisfaccion": delay_rate.to_dict(orient="records"),
        "categoria_vs_insatisfaccion": cat_rate.to_dict(orient="records"),
    }
    with open(models_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    # Generar las 5 figuras de alta calidad
    generate_figures(
        df=df,
        y_test=y_test,
        probs_test=probs_test,
        metrics=metrics,
        mlp_history=mlp_history,
        feature_names=feature_names,
        xgb_importances=xgb_model.feature_importances_,
        fig_dir=base_dir / "outputs" / "figures",
    )

    return metadata


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    res = run_training_pipeline(base)
    print(f"Modelo campeón (ROC-AUC Test): {res['champion_model']}")
    for m_name, m_vals in res["metrics_test"].items():
        print(
            f"  - {m_name:28s} | ROC-AUC: {m_vals['roc_auc']:.4f} | PR-AUC: {m_vals['pr_auc']:.4f} "
            f"| F1: {m_vals['f1']:.4f} | Recall: {m_vals['recall']:.4f} | Prec: {m_vals['precision']:.4f} "
            f"| Ahorro 10k: R$ {m_vals['ahorro_neto_10k_brl']:,.0f}"
        )
