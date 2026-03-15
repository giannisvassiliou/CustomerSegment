#!/usr/bin/env python3
"""
Baseline Comparison for Customer Segmentation (robust loader)
============================================================

Compares:
1. Static KMeans clustering (offline baseline)
2. RFM rule-based segmentation (marketing baseline)
3. Periodic batch KMeans clustering (approximation of monitoring system core)

Expected dataset columns (Online Retail typical variants supported):
InvoiceNo / Invoice, Quantity, InvoiceDate, UnitPrice / Price, CustomerID / Customer ID
"""

from __future__ import annotations
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _clean_col(c: str) -> str:
    c = str(c).replace("\ufeff", "").strip()
    c = re.sub(r"\s+", " ", c)
    return c


def _normalize_key(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = None
    last_err = None

    if p.suffix.lower() in {".xlsx", ".xls"}:
        try:
            df = pd.read_excel(p)
        except Exception as e:
            raise ValueError(f"Failed to read Excel file '{path}': {e}")
    else:
        read_attempts = [
            dict(encoding="utf-8-sig", engine="c"),
            dict(encoding="latin1", engine="c"),
            dict(encoding="utf-8-sig", engine="python", on_bad_lines="skip"),
            dict(encoding="latin1", engine="python", on_bad_lines="skip"),
        ]
        for opts in read_attempts:
            try:
                kwargs = dict(filepath_or_buffer=p, **opts, sep=",", quotechar='"', escapechar="\\")
                if opts.get("engine") != "python":
                    kwargs["low_memory"] = False
                df = pd.read_csv(**kwargs)
                if df.shape[1] == 1:
                    kwargs["sep"] = ";"
                    df = pd.read_csv(**kwargs)
                break
            except Exception as e:
                last_err = e
                df = None

    if df is None:
        raise ValueError(f"Failed to read dataset '{path}'. Last error: {last_err}")

    df.columns = [_clean_col(c) for c in df.columns]
    norm_map = {_normalize_key(c): c for c in df.columns}

    def _pick(*candidates: str):
        for cand in candidates:
            k = _normalize_key(cand)
            if k in norm_map:
                return norm_map[k]
        return None

    col_invoice = _pick("InvoiceNo", "Invoice", "Invoice Number")
    col_qty = _pick("Quantity", "Qty")
    col_date = _pick("InvoiceDate", "Invoice Date", "Date")
    col_price = _pick("UnitPrice", "Unit Price", "Price")
    col_cust = _pick("CustomerID", "Customer ID", "Customer Id", "Customer")

    resolved = {
        "InvoiceNo": col_invoice,
        "Quantity": col_qty,
        "InvoiceDate": col_date,
        "UnitPrice": col_price,
        "CustomerID": col_cust,
    }
    missing = [k for k, v in resolved.items() if v is None]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    df = df.rename(columns={v: k for k, v in resolved.items()})

    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    df = df.dropna(subset=["CustomerID", "Quantity", "UnitPrice", "InvoiceDate"])
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Amount"] = df["Quantity"] * df["UnitPrice"]
    return df


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    snapshot_date = df["InvoiceDate"].max()
    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
        "InvoiceNo": "nunique",
        "Amount": "sum",
    })
    rfm.columns = ["Recency", "Frequency", "Monetary"]
    return rfm


def static_kmeans(rfm: pd.DataFrame, k: int = 5):
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = model.fit_predict(X)
    sil = silhouette_score(X, labels) if len(set(labels)) > 1 else float("nan")
    out = rfm.copy()
    out["cluster"] = labels
    stats = out.groupby("cluster").agg(
        Recency_mean=("Recency", "mean"),
        Frequency_mean=("Frequency", "mean"),
        Monetary_mean=("Monetary", "mean"),
        Count=("Monetary", "size"),
    ).sort_values("Count", ascending=False)
    return sil, stats


def rfm_rules(rfm: pd.DataFrame):
    out = rfm.copy()
    out["R"] = pd.qcut(out["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F"] = pd.qcut(out["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M"] = pd.qcut(out["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    def label(row):
        if row.R >= 4 and row.F >= 4 and row.M >= 4:
            return "Champions"
        if row.R >= 3 and row.F >= 3:
            return "Loyal"
        if row.R <= 2 and row.F >= 3:
            return "At Risk"
        if row.F <= 2 and row.M <= 2:
            return "Low Value"
        return "Regular"

    out["segment"] = out.apply(label, axis=1)
    stats = out.groupby("segment").agg(
        Recency_mean=("Recency", "mean"),
        Frequency_mean=("Frequency", "mean"),
        Monetary_mean=("Monetary", "mean"),
        Count=("Monetary", "size"),
    ).sort_values("Count", ascending=False)
    return stats


def periodic_kmeans(df: pd.DataFrame, k: int = 5, window_days: int = 30):
    df = df.sort_values("InvoiceDate")
    start = df["InvoiceDate"].min()
    end = df["InvoiceDate"].max()
    sils = []
    current = start + pd.Timedelta(days=window_days)

    while current <= end:
        subset = df[df["InvoiceDate"] <= current]
        if subset["CustomerID"].nunique() >= max(k + 1, 10):
            rfm = compute_rfm(subset)
            scaler = StandardScaler()
            X = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
            model = KMeans(n_clusters=min(k, len(rfm) - 1), random_state=42, n_init=20)
            labels = model.fit_predict(X)
            if len(set(labels)) > 1:
                sils.append(float(silhouette_score(X, labels)))
        current += pd.Timedelta(days=window_days)

    return float(np.mean(sils)) if sils else float("nan")


def main():
    path = input("Dataset path (CSV/XLSX): ").strip()
    try:
        df = load_dataset(path)
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        sys.exit(1)

    rfm = compute_rfm(df)
    print(f"\nCustomers: {len(rfm)}")
    print(f"Transactions: {len(df)}")

    print("\n--- Static KMeans baseline ---")
    sil, stats = static_kmeans(rfm.copy(), k=5)
    print("Silhouette:", round(sil, 3) if pd.notna(sil) else "N/A")
    print(stats.to_string())

    print("\n--- RFM rule-based baseline ---")
    rules = rfm_rules(rfm.copy())
    print(rules.to_string())

    print("\n--- Periodic batch clustering baseline ---")
    periodic_sil = periodic_kmeans(df, k=5, window_days=30)
    print("Average silhouette across windows:", round(periodic_sil, 3) if pd.notna(periodic_sil) else "N/A")


if __name__ == "__main__":
    main()
