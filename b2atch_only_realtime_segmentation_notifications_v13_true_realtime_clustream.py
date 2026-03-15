#!/usr/bin/env python3
"""
Batch-only Real-Time Segmentation with Adaptive Event Detection
==============================================================

Adapted from the user's batch-only segmentation prototype to add:
1) adaptive confidence scoring
2) stability-aware event detection
3) drift-aware clustering threshold
4) event persistence filtering

Dependencies:
  pip install numpy pandas scikit-learn

Notes:
  This variant swaps fixed-k KMeans for a lightweight CluStream-style
  clustering implementation (online micro-clusters + macro-clustering).
"""

from __future__ import annotations
import re
import os
import time
import queue
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
log = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def jaccard_similarity(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))




@dataclass
class _MicroCluster:
    n: int
    ls: np.ndarray
    ss: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return self.ls / max(1, self.n)

    @property
    def radius(self) -> float:
        mu = self.center
        var = np.maximum(self.ss / max(1, self.n) - mu * mu, 0.0)
        return float(np.sqrt(np.sum(var)))

    def add(self, x: np.ndarray) -> None:
        self.n += 1
        self.ls = self.ls + x
        self.ss = self.ss + x * x


class CluStream:
    """
    Lightweight CluStream-style clustering.

    Phase 1: build/update online micro-clusters.
    Phase 2: merge micro-clusters into k macro-clusters using
    weighted farthest-first initialization followed by Lloyd-style updates.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        max_micro_clusters: int = 25,
        radius_factor: float = 2.0,
        max_macro_iter: int = 25,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.max_micro_clusters = int(max_micro_clusters)
        self.radius_factor = float(radius_factor)
        self.max_macro_iter = int(max_macro_iter)
        self.cluster_centers_: np.ndarray | None = None
        self.microclusters_: List[_MicroCluster] = []
        self.macro_labels_: np.ndarray | None = None

    def _merge_closest_microclusters(self) -> None:
        if len(self.microclusters_) < 2:
            return
        best_i, best_j, best_d = 0, 1, float('inf')
        for i in range(len(self.microclusters_)):
            ci = self.microclusters_[i].center
            for j in range(i + 1, len(self.microclusters_)):
                d = float(np.linalg.norm(ci - self.microclusters_[j].center))
                if d < best_d:
                    best_i, best_j, best_d = i, j, d
        a = self.microclusters_[best_i]
        b = self.microclusters_[best_j]
        merged = _MicroCluster(n=a.n + b.n, ls=a.ls + b.ls, ss=a.ss + b.ss)
        kept = []
        for idx, mc in enumerate(self.microclusters_):
            if idx not in {best_i, best_j}:
                kept.append(mc)
        kept.append(merged)
        self.microclusters_ = kept

    def _build_microclusters(self, X: np.ndarray) -> None:
        self.microclusters_ = []
        if X.size == 0:
            return
        for x in X:
            if not self.microclusters_:
                self.microclusters_.append(_MicroCluster(n=1, ls=x.copy(), ss=x * x))
                continue
            dists = [float(np.linalg.norm(x - mc.center)) for mc in self.microclusters_]
            idx = int(np.argmin(dists))
            mc = self.microclusters_[idx]
            threshold = max(1e-8, self.radius_factor * max(mc.radius, 0.25))
            if dists[idx] <= threshold or len(self.microclusters_) >= self.max_micro_clusters:
                mc.add(x)
                if len(self.microclusters_) > self.max_micro_clusters:
                    self._merge_closest_microclusters()
            else:
                self.microclusters_.append(_MicroCluster(n=1, ls=x.copy(), ss=x * x))
                if len(self.microclusters_) > self.max_micro_clusters:
                    self._merge_closest_microclusters()

    def _weighted_farthest_init(self, centers: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
        m = len(centers)
        first = int(np.argmax(weights))
        chosen = [first]
        while len(chosen) < k:
            min_d2 = np.full(m, np.inf, dtype=float)
            for idx in chosen:
                d2 = np.sum((centers - centers[idx]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2)
            scores = min_d2 * np.maximum(weights, 1.0)
            scores[chosen] = -1.0
            nxt = int(np.argmax(scores))
            if nxt in chosen:
                remaining = [i for i in range(m) if i not in chosen]
                if not remaining:
                    break
                nxt = int(rng.choice(remaining))
            chosen.append(nxt)
        while len(chosen) < k:
            chosen.append(chosen[-1])
        return centers[np.array(chosen, dtype=int)].copy()

    def _macro_cluster(self) -> None:
        centers = np.array([mc.center for mc in self.microclusters_], dtype=float)
        weights = np.array([mc.n for mc in self.microclusters_], dtype=float)
        if len(centers) == 0:
            self.cluster_centers_ = np.empty((0, 0), dtype=float)
            self.macro_labels_ = np.empty(0, dtype=int)
            return
        k = max(1, min(self.n_clusters, len(centers)))
        rng = np.random.default_rng(self.random_state)
        macro = self._weighted_farthest_init(centers, weights, k, rng)

        labels = np.zeros(len(centers), dtype=int)
        for _ in range(self.max_macro_iter):
            dists = np.linalg.norm(centers[:, None, :] - macro[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1).astype(int)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            updated = macro.copy()
            for cid in range(k):
                mask = labels == cid
                if np.any(mask):
                    w = weights[mask]
                    updated[cid] = np.average(centers[mask], axis=0, weights=w)
            macro = updated

        self.cluster_centers_ = macro
        self.macro_labels_ = labels

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n = int(X.shape[0])
        if n == 0:
            self.cluster_centers_ = np.empty((0, 0), dtype=float)
            self.macro_labels_ = np.empty(0, dtype=int)
            return np.empty(0, dtype=int)

        self._build_microclusters(X)
        self._macro_cluster()

        macro = self.cluster_centers_
        if macro is None or len(macro) == 0:
            return np.zeros(n, dtype=int)

        dists = np.linalg.norm(X[:, None, :] - macro[None, :, :], axis=2)
        return np.argmin(dists, axis=1).astype(int)


class EvolutionEventType(str, Enum):
    BIRTH = "birth"
    DEATH = "death"
    SIZE_CHANGE = "size_change"


@dataclass(frozen=True)
class UserActivity:
    user_id: int
    amount: float
    timestamp: datetime
    invoice_id: str


@dataclass
class UserProfile:
    user_id: int
    first_seen: datetime
    last_seen: datetime
    total_revenue: float = 0.0
    invoice_ids: set = field(default_factory=set)
    activity_count: int = 0

    def update(self, a: UserActivity) -> None:
        ts = ensure_utc(a.timestamp)
        self.last_seen = max(self.last_seen, ts)
        self.total_revenue += float(a.amount)
        self.invoice_ids.add(a.invoice_id)
        self.activity_count += 1

    @property
    def frequency(self) -> float:
        return float(len(self.invoice_ids))

    def features(self, now: datetime) -> np.ndarray:
        now = ensure_utc(now)
        recency_days = (now - self.last_seen).total_seconds() / 86400.0
        return np.array([recency_days, self.frequency, self.total_revenue], dtype=float)


@dataclass
class Segment:
    seg_id: str
    size: int
    revenue: float
    revenue_per_user: float
    silhouette: float
    characterization: str
    behavior_summary: str
    centroid_std: np.ndarray
    centroid_raw: np.ndarray
    user_ids: set = field(default_factory=set)


@dataclass
class EvolutionEvent:
    event_type: EvolutionEventType
    seg_id: str
    timestamp: datetime
    old_size: int = 0
    new_size: int = 0
    size_change: int = 0
    old_revenue: float = 0.0
    new_revenue: float = 0.0
    revenue_change: float = 0.0
    confidence: float = 1.0
    stability: float = 1.0
    persistence_count: int = 1
    details: Dict[str, Any] = field(default_factory=dict)


class NotificationCallback:
    def notify(self, event: EvolutionEvent) -> None:
        raise NotImplementedError


class ConsoleNotificationCallback(NotificationCallback):
    def notify(self, event: EvolutionEvent) -> None:
        ts = ensure_utc(event.timestamp).strftime("%Y-%m-%d %H:%M:%S %Z")
        common = (
            f"   Confidence: {event.confidence:.3f}\n"
            f"   Stability: {event.stability:.3f}\n"
            f"   Persistence: {event.persistence_count}\n"
        )
        if event.event_type == EvolutionEventType.BIRTH:
            print("\n*** SEGMENT BIRTH ALERT! ***")
            print(f"   Segment: {event.seg_id}")
            print(f"   NEW USERS: +{event.new_size}")
            print(f"   REVENUE GAIN: ${event.new_revenue:,.2f}")
            print(common, end="")
            if event.details.get("characterization"):
                print(f"   Type: {event.details.get('characterization')}")
            print(f"   Timestamp: {ts}")
            print("-" * 60)
        elif event.event_type == EvolutionEventType.DEATH:
            print("\n*** SEGMENT DEATH ALERT! ***")
            print(f"   Segment: {event.seg_id}")
            print(f"   USERS LOST: -{event.old_size}")
            print(f"   REVENUE LOST: ${event.old_revenue:,.2f}")
            print(common, end="")
            print(f"   Timestamp: {ts}")
            print("-" * 60)
        else:
            direction = "GROWTH" if event.size_change > 0 else "SHRINKAGE"
            print(f"\n*** SEGMENT {direction} ALERT! ***")
            print(f"   Segment: {event.seg_id}")
            print(f"   User Change: {event.size_change:+d} users")
            print(f"   Size: {event.old_size} -> {event.new_size}")
            print(f"   Revenue Change: ${event.revenue_change:,.2f}")
            print(common, end="")
            if event.details.get("characterization"):
                print(f"   Type: {event.details.get('characterization')}")
            print(f"   Timestamp: {ts}")
            print("-" * 60)


class LogFileNotificationCallback(NotificationCallback):
    def __init__(self, filepath: str = "segment_events.log") -> None:
        self.filepath = filepath
        with open(self.filepath, "a", encoding="utf-8"):
            pass

    def notify(self, event: EvolutionEvent) -> None:
        payload = {
            "timestamp": ensure_utc(event.timestamp).isoformat(),
            "event_type": event.event_type.value,
            "segment": event.seg_id,
            "old_size": event.old_size,
            "new_size": event.new_size,
            "size_change": event.size_change,
            "old_revenue": event.old_revenue,
            "new_revenue": event.new_revenue,
            "revenue_change": event.revenue_change,
            "confidence": event.confidence,
            "stability": event.stability,
            "persistence_count": event.persistence_count,
            "details": event.details,
        }
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


class UserProfileManager:
    def __init__(self) -> None:
        self._profiles: Dict[int, UserProfile] = {}
        self._lock = threading.Lock()

    def process(self, a: UserActivity) -> None:
        ts = ensure_utc(a.timestamp)
        with self._lock:
            p = self._profiles.get(a.user_id)
            if p is None:
                p = UserProfile(user_id=a.user_id, first_seen=ts, last_seen=ts)
                self._profiles[a.user_id] = p
            p.update(a)

    def snapshot(self) -> Dict[int, UserProfile]:
        with self._lock:
            return dict(self._profiles)

    def count(self) -> int:
        with self._lock:
            return len(self._profiles)


def _fixed_k_cluster(
    X: np.ndarray,
    n_clusters: int = 5,
    seed: int = 42,
    n_init: int = 20,
) -> Tuple[np.ndarray, CluStream | None, float, Dict[int, float]]:
    n = int(X.shape[0])
    if n < 2:
        return np.zeros(n, dtype=int), None, -1.0, {}

    k_eff = max(2, min(int(n_clusters), n - 1))
    try:
        km = CluStream(
            n_clusters=k_eff,
            random_state=seed,
            max_micro_clusters=max(10, min(50, 5 * k_eff)),
            radius_factor=2.0,
            max_macro_iter=max(10, n_init),
        )
        labels = km.fit_predict(X)

        if len(set(labels)) < 2:
            return labels, km, -1.0, {}

        sil = float(silhouette_score(X, labels))
        per_cluster: Dict[int, float] = {}
        try:
            samp = silhouette_samples(X, labels)
            for cid in set(labels):
                mask = labels == cid
                if mask.any():
                    per_cluster[int(cid)] = float(np.mean(samp[mask]))
        except Exception:
            per_cluster = {}
        return labels, km, sil, per_cluster
    except Exception:
        return np.zeros(n, dtype=int), None, -1.0, {}


def _match_centroids_raw(prev: Dict[str, Segment], new_centroids_raw: List[np.ndarray], min_sim: float = 0.75) -> Dict[int, str]:
    used_prev: set[str] = set()
    mapping: Dict[int, str] = {}
    pairs: List[Tuple[float, int, str]] = []
    for new_i, c in enumerate(new_centroids_raw):
        for seg_id, seg in prev.items():
            sim = cosine_sim(c, seg.centroid_raw)
            pairs.append((sim, new_i, seg_id))
    pairs.sort(reverse=True, key=lambda x: x[0])

    for sim, new_i, seg_id in pairs:
        if new_i in mapping or seg_id in used_prev or sim < min_sim:
            continue
        mapping[new_i] = seg_id
        used_prev.add(seg_id)
    return mapping


def _tier_low_mid_high(value: float, q1: float, q2: float) -> str:
    if value <= q1:
        return "low"
    if value <= q2:
        return "mid"
    return "high"


def _monetary_tier(value: float, q33: float, q66: float, q90: float) -> str:
    if value >= q90:
        return "vip"
    if value > q66:
        return "high"
    if value > q33:
        return "mid"
    return "low"


def _segment_characterization(centroid_raw: np.ndarray, pop_quantiles: Dict[str, Tuple[float, ...]]) -> Tuple[str, str]:
    recency, frequency, monetary = [float(x) for x in centroid_raw]
    rec_tier = _tier_low_mid_high(recency, *pop_quantiles["recency"])
    freq_tier = _tier_low_mid_high(frequency, *pop_quantiles["frequency"])
    mon_tier = _monetary_tier(monetary, *pop_quantiles["monetary"])

    if rec_tier == "low" and freq_tier == "high" and mon_tier == "vip":
        label = "VIP champions"
    elif rec_tier == "low" and freq_tier == "high" and mon_tier == "high":
        label = "Champions"
    elif rec_tier == "low" and freq_tier in {"mid", "high"} and mon_tier == "mid":
        label = "Loyal active customers"
    elif rec_tier == "low" and freq_tier == "low" and mon_tier in {"low", "mid"}:
        label = "Recent occasional buyers"
    elif rec_tier == "mid" and freq_tier == "high" and mon_tier in {"mid", "high"}:
        label = "Regular high-engagement customers"
    elif rec_tier == "high" and mon_tier == "vip":
        label = "VIP customers at risk"
    elif rec_tier == "high" and mon_tier == "high":
        label = "At-risk high-value customers"
    elif rec_tier == "high" and freq_tier == "low" and mon_tier in {"low", "mid"}:
        label = "Dormant low-value customers"
    elif freq_tier == "high" and mon_tier == "low":
        label = "Frequent low spenders"
    elif mon_tier in {"high", "vip"} and freq_tier == "low":
        label = "Infrequent big spenders"
    else:
        label = "Regular mid-value customers"

    rec_phrase = {"low": "very recent purchases", "mid": "moderately recent purchases", "high": "less recent purchases"}[rec_tier]
    freq_phrase = {"low": "low order frequency", "mid": "moderate order frequency", "high": "high order frequency"}[freq_tier]
    mon_phrase = {"low": "low spending", "mid": "medium spending", "high": "high spending", "vip": "VIP-level spending"}[mon_tier]
    summary = f"{label}: {rec_phrase}, {freq_phrase}, and {mon_phrase}."
    return label, summary


class DriftAwareThreshold:
    def __init__(self, base_sim: float = 0.75, beta: float = 0.20, min_sim: float = 0.55, max_sim: float = 0.95) -> None:
        self.base_sim = base_sim
        self.beta = beta
        self.min_sim = min_sim
        self.max_sim = max_sim
        self.prev_feature_mean: Optional[np.ndarray] = None

    def update(self, feats_raw: np.ndarray) -> Tuple[float, float]:
        if feats_raw.size == 0:
            return self.base_sim, 0.0
        current_mean = np.mean(feats_raw, axis=0)
        current_std = float(np.std(feats_raw)) + 1e-8
        if self.prev_feature_mean is None:
            self.prev_feature_mean = current_mean
            return self.base_sim, 0.0

        drift_score = float(np.linalg.norm(current_mean - self.prev_feature_mean) / current_std)
        self.prev_feature_mean = current_mean

        dynamic_sim = self.base_sim - self.beta * drift_score
        dynamic_sim = max(self.min_sim, min(self.max_sim, dynamic_sim))
        return dynamic_sim, max(0.0, drift_score)


class RunningFeatureMoments:
    def __init__(self, dim: int = 3) -> None:
        self.dim = int(dim)
        self.count = 0
        self.mean = np.zeros(self.dim, dtype=float)
        self.m2 = np.zeros(self.dim, dtype=float)

    def update(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        self.count += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        delta2 = x - self.mean
        self.m2 = self.m2 + delta * delta2
        if self.count < 2:
            var = np.ones(self.dim, dtype=float)
        else:
            var = np.maximum(self.m2 / (self.count - 1), 1e-6)
        return self.mean.copy(), np.sqrt(var)


@dataclass
class _TimedMicroCluster:
    n: float
    ls: np.ndarray
    ss: np.ndarray
    last_update_ts: float

    @property
    def center(self) -> np.ndarray:
        return self.ls / max(self.n, 1e-9)

    @property
    def radius(self) -> float:
        mu = self.center
        var = np.maximum(self.ss / max(self.n, 1e-9) - mu * mu, 0.0)
        return float(np.sqrt(np.sum(var)))

    def add(self, x: np.ndarray, ts: float, weight: float = 1.0) -> None:
        self.n += float(weight)
        self.ls = self.ls + float(weight) * x
        self.ss = self.ss + float(weight) * x * x
        self.last_update_ts = float(ts)


class RealTimeCluStream:
    def __init__(
        self,
        n_clusters: int = 5,
        max_micro_clusters: int = 32,
        radius_factor: float = 2.0,
        decay_halflife_sec: float = 300.0,
        random_state: int = 42,
        max_macro_iter: int = 20,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.max_micro_clusters = int(max_micro_clusters)
        self.radius_factor = float(radius_factor)
        self.decay_halflife_sec = float(decay_halflife_sec)
        self.random_state = int(random_state)
        self.max_macro_iter = int(max_macro_iter)
        self.microclusters: List[_TimedMicroCluster] = []
        self.cluster_centers_ = np.empty((0, 3), dtype=float)

    def _decay_factor(self, age_sec: float) -> float:
        if self.decay_halflife_sec <= 0:
            return 1.0
        return float(0.5 ** (max(0.0, age_sec) / self.decay_halflife_sec))

    def _apply_decay(self, now_ts: float) -> None:
        kept: List[_TimedMicroCluster] = []
        for mc in self.microclusters:
            factor = self._decay_factor(now_ts - mc.last_update_ts)
            if factor < 1.0:
                mc.n *= factor
                mc.ls *= factor
                mc.ss *= factor
                mc.last_update_ts = float(now_ts)
            if mc.n >= 0.25:
                kept.append(mc)
        self.microclusters = kept

    def _merge_closest(self, now_ts: float) -> None:
        if len(self.microclusters) < 2:
            return
        best_i, best_j, best_d = 0, 1, float('inf')
        for i in range(len(self.microclusters)):
            ci = self.microclusters[i].center
            for j in range(i + 1, len(self.microclusters)):
                d = float(np.linalg.norm(ci - self.microclusters[j].center))
                if d < best_d:
                    best_i, best_j, best_d = i, j, d
        a = self.microclusters[best_i]
        b = self.microclusters[best_j]
        merged = _TimedMicroCluster(
            n=a.n + b.n,
            ls=a.ls + b.ls,
            ss=a.ss + b.ss,
            last_update_ts=float(now_ts),
        )
        self.microclusters = [mc for idx, mc in enumerate(self.microclusters) if idx not in {best_i, best_j}]
        self.microclusters.append(merged)

    def partial_fit_one(self, x: np.ndarray, now: datetime) -> None:
        x = np.asarray(x, dtype=float)
        now_ts = ensure_utc(now).timestamp()
        self._apply_decay(now_ts)
        if not self.microclusters:
            self.microclusters.append(_TimedMicroCluster(1.0, x.copy(), x * x, now_ts))
            return

        dists = [float(np.linalg.norm(x - mc.center)) for mc in self.microclusters]
        idx = int(np.argmin(dists))
        mc = self.microclusters[idx]
        threshold = max(0.35, self.radius_factor * max(mc.radius, 0.15))
        if dists[idx] <= threshold or len(self.microclusters) >= self.max_micro_clusters:
            mc.add(x, now_ts)
        else:
            self.microclusters.append(_TimedMicroCluster(1.0, x.copy(), x * x, now_ts))
        while len(self.microclusters) > self.max_micro_clusters:
            self._merge_closest(now_ts)

    def _weighted_farthest_init(self, centers: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
        m = len(centers)
        first = int(np.argmax(weights))
        chosen = [first]
        rng = np.random.default_rng(self.random_state)
        while len(chosen) < k:
            min_d2 = np.full(m, np.inf, dtype=float)
            for idx in chosen:
                d2 = np.sum((centers - centers[idx]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2)
            scores = min_d2 * np.maximum(weights, 1.0)
            scores[chosen] = -1.0
            nxt = int(np.argmax(scores))
            if nxt in chosen:
                remaining = [i for i in range(m) if i not in chosen]
                if not remaining:
                    break
                nxt = int(rng.choice(remaining))
            chosen.append(nxt)
        while len(chosen) < k:
            chosen.append(chosen[-1])
        return centers[np.array(chosen, dtype=int)].copy()

    def macro_centers(self, now: datetime) -> np.ndarray:
        now_ts = ensure_utc(now).timestamp()
        self._apply_decay(now_ts)
        if not self.microclusters:
            self.cluster_centers_ = np.empty((0, 3), dtype=float)
            return self.cluster_centers_

        centers = np.array([mc.center for mc in self.microclusters], dtype=float)
        weights = np.array([max(mc.n, 1e-6) for mc in self.microclusters], dtype=float)
        k = max(1, min(self.n_clusters, len(centers)))
        macro = self._weighted_farthest_init(centers, weights, k)
        labels = np.zeros(len(centers), dtype=int)
        for _ in range(self.max_macro_iter):
            dists = np.linalg.norm(centers[:, None, :] - macro[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1).astype(int)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            updated = macro.copy()
            for cid in range(k):
                mask = labels == cid
                if np.any(mask):
                    updated[cid] = np.average(centers[mask], axis=0, weights=weights[mask])
            macro = updated
        self.cluster_centers_ = macro
        return self.cluster_centers_


class RealTimeSegmentationEngine:
    def __init__(
        self,
        n_clusters: int = 5,
        seed: int = 42,
        base_match_similarity: float = 0.75,
        drift_beta: float = 0.20,
        max_micro_clusters: int = 32,
        radius_factor: float = 2.0,
        decay_halflife_sec: float = 300.0,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.seed = int(seed)
        self.last_chosen_k = int(n_clusters)
        self.prev_user_assignments: Dict[int, str] = {}
        self._prev_segments: Dict[str, Segment] = {}
        self._next_seg_num = 0
        self.threshold_adapter = DriftAwareThreshold(base_sim=base_match_similarity, beta=drift_beta)
        self.last_match_similarity = base_match_similarity
        self.last_drift_score = 0.0
        self.last_silhouette = -1.0
        self.model = RealTimeCluStream(
            n_clusters=n_clusters,
            max_micro_clusters=max_micro_clusters,
            radius_factor=radius_factor,
            decay_halflife_sec=decay_halflife_sec,
            random_state=seed,
        )
        self.feature_moments = RunningFeatureMoments(dim=3)
        self.user_vectors_raw: Dict[int, np.ndarray] = {}
        self.user_revenues: Dict[int, float] = {}

    def update_user(self, profile: UserProfile, now: datetime) -> Tuple[Dict[str, Segment], float]:
        now = ensure_utc(now)
        raw_vec = np.asarray(profile.features(now), dtype=float)
        self.user_vectors_raw[profile.user_id] = raw_vec
        self.user_revenues[profile.user_id] = float(profile.total_revenue)

        mean, std = self.feature_moments.update(raw_vec)
        std_vec = (raw_vec - mean) / np.maximum(std, 1e-6)
        self.model.partial_fit_one(std_vec, now)

        dynamic_match_similarity, drift_score = self.threshold_adapter.update(np.expand_dims(raw_vec, axis=0))
        self.last_match_similarity = dynamic_match_similarity
        self.last_drift_score = drift_score
        segments, sil = self.rebuild_segments(now)
        return segments, sil

    def rebuild_segments(self, now: datetime) -> Tuple[Dict[str, Segment], float]:
        if not self.user_vectors_raw:
            self._prev_segments = {}
            self.prev_user_assignments = {}
            self.last_silhouette = -1.0
            return {}, -1.0

        now = ensure_utc(now)
        user_ids = sorted(self.user_vectors_raw.keys())
        feats_raw = np.vstack([self.user_vectors_raw[uid] for uid in user_ids])
        pop_quantiles = {
            "recency": (float(np.quantile(feats_raw[:, 0], 0.33)), float(np.quantile(feats_raw[:, 0], 0.67))),
            "frequency": (float(np.quantile(feats_raw[:, 1], 0.33)), float(np.quantile(feats_raw[:, 1], 0.67))),
            "monetary": (float(np.quantile(feats_raw[:, 2], 0.33)), float(np.quantile(feats_raw[:, 2], 0.67)), float(np.quantile(feats_raw[:, 2], 0.90))),
        }

        mean = self.feature_moments.mean
        std = np.sqrt(np.maximum(self.feature_moments.m2 / max(1, self.feature_moments.count - 1), 1e-6)) if self.feature_moments.count > 1 else np.ones(3, dtype=float)
        X = (feats_raw - mean) / np.maximum(std, 1e-6)

        macro_centers_std = self.model.macro_centers(now)
        if len(macro_centers_std) == 0:
            labels = np.zeros(len(user_ids), dtype=int)
            centroid_raws = [np.mean(feats_raw, axis=0)]
            centroid_stds = [np.mean(X, axis=0)]
        else:
            dists = np.linalg.norm(X[:, None, :] - macro_centers_std[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1).astype(int)
            centroid_stds = []
            centroid_raws = []
            for cid in sorted(set(labels)):
                mask = labels == cid
                centroid_stds.append(np.mean(X[mask], axis=0))
                centroid_raws.append(np.mean(feats_raw[mask], axis=0))

        unique_labels = sorted(set(int(l) for l in labels))
        label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}
        ordered_centroids_raw = [centroid_raws[label_to_index[lab]] for lab in unique_labels]
        mapping = _match_centroids_raw(self._prev_segments, ordered_centroids_raw, min_sim=self.last_match_similarity)

        label_to_seg_id: Dict[int, str] = {}
        for idx_in_list, lab in enumerate(unique_labels):
            if idx_in_list in mapping:
                label_to_seg_id[lab] = mapping[idx_in_list]
            else:
                seg_id = f"seg_{self._next_seg_num}"
                self._next_seg_num += 1
                label_to_seg_id[lab] = seg_id

        segid_to_raw_centroid = {
            label_to_seg_id[lab]: np.array(ordered_centroids_raw[idx_in_list], dtype=float)
            for idx_in_list, lab in enumerate(unique_labels)
        }

        user_to_seg: Dict[int, str] = {}
        switch_margin = 0.10
        for i, uid in enumerate(user_ids):
            raw_vec = feats_raw[i]
            proposed_seg = label_to_seg_id[int(labels[i])]
            prev_seg = self.prev_user_assignments.get(uid)
            if prev_seg is not None and prev_seg in segid_to_raw_centroid:
                prev_dist = float(np.linalg.norm(raw_vec - segid_to_raw_centroid[prev_seg]))
                new_dist = float(np.linalg.norm(raw_vec - segid_to_raw_centroid[proposed_seg]))
                if new_dist < prev_dist * (1.0 - switch_margin):
                    user_to_seg[uid] = proposed_seg
                else:
                    user_to_seg[uid] = prev_seg
            else:
                user_to_seg[uid] = proposed_seg

        seg_members: Dict[str, List[int]] = {}
        for uid, seg_id in user_to_seg.items():
            seg_members.setdefault(seg_id, []).append(uid)

        sil = -1.0
        per_cluster_sil: Dict[int, float] = {}
        if len(user_ids) >= 3 and len(set(labels)) >= 2:
            try:
                sil = float(silhouette_score(X, labels))
                samp = silhouette_samples(X, labels)
                for cid in set(labels):
                    mask = labels == cid
                    if np.any(mask):
                        per_cluster_sil[int(cid)] = float(np.mean(samp[mask]))
            except Exception:
                sil = -1.0
                per_cluster_sil = {}
        self.last_silhouette = sil
        self.last_chosen_k = len(unique_labels)

        segments: Dict[str, Segment] = {}
        for idx_in_list, lab in enumerate(unique_labels):
            seg_id = label_to_seg_id[lab]
            member_users = seg_members.get(seg_id, [])
            size = len(member_users)
            revenue = float(sum(self.user_revenues.get(uid, 0.0) for uid in member_users))
            rpu = revenue / size if size > 0 else 0.0
            label, summary = _segment_characterization(np.array(ordered_centroids_raw[idx_in_list], dtype=float), pop_quantiles)
            segments[seg_id] = Segment(
                seg_id=seg_id,
                size=size,
                revenue=revenue,
                revenue_per_user=rpu,
                silhouette=float(per_cluster_sil.get(int(lab), sil if sil is not None else float("nan"))),
                characterization=label,
                behavior_summary=summary,
                centroid_std=np.array(centroid_stds[label_to_index[lab]], dtype=float),
                centroid_raw=np.array(ordered_centroids_raw[idx_in_list], dtype=float),
                user_ids=set(member_users),
            )

        self._prev_segments = segments
        self.prev_user_assignments = dict(user_to_seg)
        return segments, float(sil)


class SegmentEvolutionDetector:
    def __init__(
        self,
        min_abs_users: int = 20,
        min_rel_change: float = 0.15,
        birth_min_users: int = 50,
        death_min_prev_users: int = 50,
        confidence_threshold: float = 0.60,
        stability_threshold: float = 0.35,
        persistence_required: int = 2,
        history_size: int = 4,
        separation_scale: float = 1.5,
    ) -> None:
        self.min_abs_users = int(min_abs_users)
        self.min_rel_change = float(min_rel_change)
        self.birth_min_users = int(birth_min_users)
        self.death_min_prev_users = int(death_min_prev_users)
        self.confidence_threshold = float(confidence_threshold)
        self.stability_threshold = float(stability_threshold)
        self.persistence_required = int(persistence_required)
        self.separation_scale = float(separation_scale)
        self.history: deque[Dict[str, Segment]] = deque(maxlen=history_size)
        self.persistence_counter: Dict[Tuple[str, str], int] = defaultdict(int)
        self._prev: Dict[str, Segment] = {}

    def _score_size(self, size: int, target: int) -> float:
        return clip01(size / max(1, target))

    def _score_stability(self, seg_id: str) -> float:
        if len(self.history) < 2:
            return 1.0
        sims = []
        hist = list(self.history)
        for prev_map, curr_map in zip(hist[:-1], hist[1:]):
            if seg_id in prev_map and seg_id in curr_map:
                sims.append(jaccard_similarity(prev_map[seg_id].user_ids, curr_map[seg_id].user_ids))
        if not sims:
            return 0.0
        return float(sum(sims) / len(sims))

    def _score_separation(self, seg: Segment, current: Dict[str, Segment]) -> float:
        dists = []
        for other_id, other in current.items():
            if other_id == seg.seg_id:
                continue
            dists.append(float(np.linalg.norm(seg.centroid_raw - other.centroid_raw)))
        if not dists:
            return 1.0
        return clip01(min(dists) / max(1e-8, self.separation_scale))

    def _birth_confidence(self, seg: Segment, stability: float, current: Dict[str, Segment]) -> float:
        size_score = self._score_size(seg.size, self.birth_min_users)
        stability_score = clip01(stability)
        persistence_score = 1.0 if stability > 0 else 0.5
        separation_score = self._score_separation(seg, current)
        silhouette_score_part = clip01((seg.silhouette + 1.0) / 2.0) if seg.silhouette is not None else 0.5
        return clip01(
            0.25 * size_score +
            0.20 * stability_score +
            0.20 * persistence_score +
            0.20 * separation_score +
            0.15 * silhouette_score_part
        )

    def _death_confidence(self, seg: Segment, stability: float) -> float:
        size_score = self._score_size(seg.size, self.death_min_prev_users)
        stability_score = clip01(stability)
        silhouette_score_part = clip01((seg.silhouette + 1.0) / 2.0) if seg.silhouette is not None else 0.5
        return clip01(0.40 + 0.25 * size_score + 0.20 * stability_score + 0.15 * silhouette_score_part)

    def _size_confidence(self, old: Segment, new: Segment, stability: float) -> float:
        rel_change = abs(new.size - old.size) / max(1, old.size)
        change_score = clip01(rel_change / max(1e-8, self.min_rel_change))
        stability_score = clip01(stability)
        separation_score = self._score_separation(new, {new.seg_id: new})
        silhouette_score_part = clip01((new.silhouette + 1.0) / 2.0) if new.silhouette is not None else 0.5
        return clip01(0.45 * change_score + 0.25 * stability_score + 0.15 * separation_score + 0.15 * silhouette_score_part)

    def _update_persistence(self, event_type: str, seg_id: str, active: bool) -> int:
        key = (event_type, seg_id)
        if active:
            self.persistence_counter[key] += 1
        else:
            self.persistence_counter[key] = 0
        return self.persistence_counter[key]

    def detect(self, current: Dict[str, Segment], now: datetime) -> List[EvolutionEvent]:
        now = ensure_utc(now)
        events: List[EvolutionEvent] = []
        prev_ids = set(self._prev.keys())
        cur_ids = set(current.keys())

        births = sorted(cur_ids - prev_ids)
        deaths = sorted(prev_ids - cur_ids)
        survived = sorted(cur_ids & prev_ids)

        for seg_id in births:
            s = current[seg_id]
            stability = self._score_stability(seg_id)
            confidence = self._birth_confidence(s, stability, current)
            p = self._update_persistence("birth", seg_id, s.size >= self.birth_min_users)

            if (
                s.size >= self.birth_min_users and
                confidence >= self.confidence_threshold and
                stability >= self.stability_threshold and
                p >= self.persistence_required
            ):
                events.append(EvolutionEvent(
                    event_type=EvolutionEventType.BIRTH,
                    seg_id=seg_id,
                    timestamp=now,
                    new_size=s.size,
                    new_revenue=s.revenue,
                    revenue_change=s.revenue,
                    confidence=confidence,
                    stability=stability,
                    persistence_count=p,
                    details={"revenue_per_user": s.revenue_per_user, "silhouette": s.silhouette, "characterization": s.characterization, "behavior_summary": s.behavior_summary},
                ))

        for seg_id in deaths:
            s = self._prev[seg_id]
            stability = self._score_stability(seg_id)
            confidence = self._death_confidence(s, stability)
            p = self._update_persistence("death", seg_id, s.size >= self.death_min_prev_users)

            if (
                s.size >= self.death_min_prev_users and
                confidence >= self.confidence_threshold and
                p >= self.persistence_required
            ):
                events.append(EvolutionEvent(
                    event_type=EvolutionEventType.DEATH,
                    seg_id=seg_id,
                    timestamp=now,
                    old_size=s.size,
                    old_revenue=s.revenue,
                    revenue_change=-s.revenue,
                    confidence=confidence,
                    stability=stability,
                    persistence_count=p,
                    details={"revenue_per_user": s.revenue_per_user, "silhouette": s.silhouette, "characterization": s.characterization, "behavior_summary": s.behavior_summary},
                ))

        for seg_id in survived:
            old = self._prev[seg_id]
            new = current[seg_id]
            delta = new.size - old.size
            abs_change = abs(delta)
            rel_change = abs_change / max(1, old.size)
            active = abs_change >= self.min_abs_users or rel_change >= self.min_rel_change
            p = self._update_persistence("size_change", seg_id, active)
            stability = self._score_stability(seg_id)
            confidence = self._size_confidence(old, new, stability)

            if (
                active and
                confidence >= self.confidence_threshold and
                stability >= self.stability_threshold and
                p >= self.persistence_required
            ):
                events.append(EvolutionEvent(
                    event_type=EvolutionEventType.SIZE_CHANGE,
                    seg_id=seg_id,
                    timestamp=now,
                    old_size=old.size,
                    new_size=new.size,
                    size_change=delta,
                    old_revenue=old.revenue,
                    new_revenue=new.revenue,
                    revenue_change=new.revenue - old.revenue,
                    confidence=confidence,
                    stability=stability,
                    persistence_count=p,
                    details={"revenue_per_user": new.revenue_per_user, "silhouette": new.silhouette, "characterization": new.characterization, "behavior_summary": new.behavior_summary},
                ))

        self.history.append(dict(current))
        self._prev = dict(current)
        return events


def load_online_retail_ii(csv_path: str) -> pd.DataFrame:
    df = None
    if str(csv_path).lower().endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(csv_path)
        except Exception as e:
            raise ValueError(f"Failed to read Excel file '{csv_path}'. Error: {e}")

    def _clean_col(c: str) -> str:
        c = str(c).replace("\ufeff", "").strip()
        c = re.sub(r"\s+", " ", c)
        return c

    def _normalize_key(c: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(c).lower())

    read_attempts = [
        dict(encoding="utf-8-sig", engine="c"),
        dict(encoding="latin1", engine="c"),
        dict(encoding="utf-8-sig", engine="python", on_bad_lines="skip"),
        dict(encoding="latin1", engine="python", on_bad_lines="skip"),
    ]

    if df is None:
        last_err = None
        for opts in read_attempts:
            try:
                read_kwargs = dict(filepath_or_buffer=csv_path, **opts, sep=",", quotechar='"', escapechar="\\")
                if (opts.get("engine") or "c") != "python":
                    read_kwargs["low_memory"] = False
                df = pd.read_csv(**read_kwargs)
                if df.shape[1] == 1:
                    read_kwargs["sep"] = ";"
                    df = pd.read_csv(**read_kwargs)
                break
            except Exception as e:
                last_err = e
                df = None
        if df is None:
            raise ValueError(f"Failed to read CSV '{csv_path}'. Last error: {last_err}")

    df.columns = [_clean_col(c) for c in df.columns]
    norm_map = {_normalize_key(c): c for c in df.columns}

    def _pick(*candidates: str) -> str | None:
        for cand in candidates:
            k = _normalize_key(cand)
            if k in norm_map:
                return norm_map[k]
        return None

    col_invoice = _pick("InvoiceNo", "Invoice", "Invoice Number", "InvoiceNo.")
    col_qty = _pick("Quantity", "Qty")
    col_date = _pick("InvoiceDate", "Invoice Date", "Date")
    col_price = _pick("UnitPrice", "Unit Price", "Price")
    col_cust = _pick("CustomerID", "Customer Id", "Customer ID", "Customer")
    required_resolved = {"InvoiceNo": col_invoice, "Quantity": col_qty, "InvoiceDate": col_date, "UnitPrice": col_price, "CustomerID": col_cust}
    missing = [k for k, v in required_resolved.items() if v is None]
    if missing:
        raise ValueError(f"Dataset missing required columns after normalization. Missing: {missing}. Found columns: {list(df.columns)}")

    df = df.rename(columns={v: k for k, v in required_resolved.items()})
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["CustomerID", "Quantity", "UnitPrice", "InvoiceDate"])
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    if getattr(df["InvoiceDate"].dt, "tz", None) is None:
        df["InvoiceDate"] = df["InvoiceDate"].dt.tz_localize("UTC", nonexistent="shift_forward", ambiguous="NaT")
        df = df.dropna(subset=["InvoiceDate"])

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Amount"] = df["Quantity"] * df["UnitPrice"]
    return df


class OnlineRetailIIStream:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.i = 0
        self.n = len(self.df)

    def next_activity(self) -> UserActivity:
        row = self.df.iloc[self.i]
        self.i = (self.i + 1) % self.n
        ts = row["InvoiceDate"].to_pydatetime()
        return UserActivity(
            user_id=int(row["CustomerID"]),
            amount=float(row["Amount"]),
            timestamp=ensure_utc(ts),
            invoice_id=str(row["InvoiceNo"]),
        )


class SyntheticStream:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.users = np.arange(1, 5000)

    def next_activity(self) -> UserActivity:
        uid = int(self.rng.choice(self.users))
        amt = float(abs(self.rng.normal(25.0, 18.0)) + 1.0)
        ts = utc_now()
        inv = f"SYN-{uid}-{int(ts.timestamp()*1000)}"
        return UserActivity(user_id=uid, amount=amt, timestamp=ts, invoice_id=inv)


class TrueRealTimeSegmentationSystem:
    def __init__(
        self,
        stream: Any,
        generation_rate_activities_per_sec: float = 40.0,
        monitoring_interval_sec: float = 5.0,
        k_clusters: int = 5,
        birth_min_users: int = 10,
        death_min_prev_users: int = 10,
        min_abs_users: int = 10,
        min_rel_change: float = 0.15,
        confidence_threshold: float = 0.60,
        stability_threshold: float = 0.35,
        persistence_required: int = 2,
        base_match_similarity: float = 0.75,
        drift_beta: float = 0.20,
        queue_maxsize: int = 5000,
    ) -> None:
        self.stream = stream
        self.generation_rate = float(generation_rate_activities_per_sec)
        self.monitoring_interval = float(monitoring_interval_sec)
        self.q: "queue.Queue[UserActivity]" = queue.Queue(maxsize=queue_maxsize)

        self.profile_mgr = UserProfileManager()
        self.engine = RealTimeSegmentationEngine(
            n_clusters=k_clusters,
            seed=42,
            base_match_similarity=base_match_similarity,
            drift_beta=drift_beta,
        )
        self.detector = SegmentEvolutionDetector(
            min_abs_users=int(min_abs_users),
            min_rel_change=float(min_rel_change),
            birth_min_users=int(birth_min_users),
            death_min_prev_users=int(death_min_prev_users),
            confidence_threshold=float(confidence_threshold),
            stability_threshold=float(stability_threshold),
            persistence_required=int(persistence_required),
        )

        self.callbacks: List[NotificationCallback] = []
        self._stop = threading.Event()

        self._lock = threading.Lock()
        self.stats = {
            "activities_generated": 0,
            "activities_processed": 0,
            "realtime_updates": 0,
            "total_users": 0,
            "notification_birth_death": 0,
            "notification_size_change": 0,
            "notification_total": 0,
            "last_silhouette": None,
            "last_drift_score": 0.0,
            "last_match_similarity": base_match_similarity,
            "queue_size": 0,
        }

        self.current_segments: Dict[str, Segment] = {}
        self._t_gen: Optional[threading.Thread] = None
        self._t_proc: Optional[threading.Thread] = None
        self._t_mon: Optional[threading.Thread] = None

    def add_callback(self, cb: NotificationCallback) -> None:
        self.callbacks.append(cb)
        log.info("Added notification callback: %s", cb.__class__.__name__)

    def start(self) -> None:
        self._stop.clear()
        self._t_gen = threading.Thread(target=self._generator_loop, daemon=True)
        self._t_proc = threading.Thread(target=self._processing_loop, daemon=True)
        self._t_mon = threading.Thread(target=self._monitoring_loop, daemon=True)
        self._t_gen.start()
        self._t_proc.start()
        self._t_mon.start()
        log.info("All threads started successfully")

    def stop(self) -> None:
        self._stop.set()
        for t in [self._t_gen, self._t_proc, self._t_mon]:
            if t:
                t.join(timeout=2.0)

    def _generator_loop(self) -> None:
        delay = 1.0 / max(1e-9, self.generation_rate)
        while not self._stop.is_set():
            try:
                a = self.stream.next_activity()
                self.q.put(a, timeout=0.5)
                with self._lock:
                    self.stats["activities_generated"] += 1
                    self.stats["queue_size"] = self.q.qsize()
            except queue.Full:
                continue
            time.sleep(delay)

    def _processing_loop(self) -> None:
        while not self._stop.is_set():
            try:
                a = self.q.get(timeout=0.5)
            except queue.Empty:
                continue

            self.profile_mgr.process(a)
            profile = self.profile_mgr.snapshot().get(a.user_id)
            if profile is None:
                continue
            now = ensure_utc(a.timestamp)
            segments, sil = self.engine.update_user(profile, now)
            self.current_segments = segments
            events = self.detector.detect(segments, now) if segments else []

            with self._lock:
                self.stats["activities_processed"] += 1
                self.stats["realtime_updates"] += 1
                self.stats["total_users"] = self.profile_mgr.count()
                self.stats["queue_size"] = self.q.qsize()
                self.stats["last_silhouette"] = sil
                self.stats["last_drift_score"] = self.engine.last_drift_score
                self.stats["last_match_similarity"] = self.engine.last_match_similarity

            for ev in events:
                self._dispatch(ev)

    def _monitoring_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self.monitoring_interval)
            now = utc_now()
            segments, sil = self.engine.rebuild_segments(now)
            self.current_segments = segments
            with self._lock:
                self.stats["last_silhouette"] = sil
                self.stats["last_drift_score"] = self.engine.last_drift_score
                self.stats["last_match_similarity"] = self.engine.last_match_similarity

    def _dispatch(self, ev: EvolutionEvent) -> None:
        with self._lock:
            if ev.event_type in (EvolutionEventType.BIRTH, EvolutionEventType.DEATH):
                self.stats["notification_birth_death"] += 1
            else:
                self.stats["notification_size_change"] += 1
            self.stats["notification_total"] += 1

        for cb in list(self.callbacks):
            try:
                cb.notify(ev)
            except Exception as e:
                log.warning("Notification callback %s failed: %s", cb.__class__.__name__, e)

    def status_text(self) -> str:
        with self._lock:
            s = dict(self.stats)
        segs = self.current_segments

        lines = []
        lines.append("\nReal-Time Clustering Status (TRUE REAL-TIME CLUSTREAM)")
        lines.append("-" * 60)
        lines.append(f"Activities generated: {s['activities_generated']}")
        lines.append(f"Activities processed: {s['activities_processed']}")
        lines.append(f"Queue size: {s['queue_size']}")
        lines.append("")
        lines.append("Streaming clustering:")
        lines.append(f"  Real-time updates: {s['realtime_updates']}")
        lines.append(f"  Total users (profiles): {s['total_users']}")
        lines.append(f"  Active macro-clusters (last): {self.engine.last_chosen_k}")
        lines.append(f"  Active micro-clusters: {len(self.engine.model.microclusters)}")
        lines.append(f"  Avg silhouette (last): {None if s['last_silhouette'] is None else round(float(s['last_silhouette']), 3)}")
        lines.append(f"  Drift score (last): {round(float(s['last_drift_score']), 3)}")
        lines.append(f"  Dynamic centroid-match similarity (last): {round(float(s['last_match_similarity']), 3)}")
        lines.append("")
        lines.append("Notifications:")
        lines.append(f"  Birth/Death: {s['notification_birth_death']}")
        lines.append(f"  Size Change: {s['notification_size_change']}")
        lines.append(f"  Total: {s['notification_total']}")
        lines.append(f"  Callbacks used: {len(self.callbacks)}")
        lines.append("")
        lines.append("ACTIVE SEGMENTS:")
        if not segs:
            lines.append("  (none yet)")
        else:
            for seg_id, seg in sorted(segs.items(), key=lambda kv: kv[1].size, reverse=True)[:12]:
                lines.append(f"  - {seg_id}: {seg.size} users (sil: {seg.silhouette:.3f}, rev/user: ${seg.revenue_per_user:,.2f})")
                lines.append(f"    Type: {seg.characterization}")
                lines.append(f"    Behavior: {seg.behavior_summary}")
        return "\n".join(lines)


def _try_make_stream() -> Any:
    candidates = [
        os.environ.get("ONLINE_RETAIL_II_CSV", "").strip(),
        os.environ.get("ONLINE_RETAIL_II_PATH", "").strip(),
        "OnlineRetailII.csv",
        "online_retail_II2.csv",
        "online_retail_ii.csv",
        "online_retail_ii2.csv",
        "online_retail_II.xlsx",
        "online_retail_ii.xlsx",
        "OnlineRetail.csv",
        "online_retail.csv",
    ]
    candidates = [c for c in candidates if c]
    for p in candidates:
        if os.path.exists(p) and os.path.isfile(p):
            log.info("[OnlineRetailII] Loading dataset from %s", p)
            df = load_online_retail_ii(p)
            log.info("[OnlineRetailII] Loaded dataset with %d rows. Cleaning OK.", len(df))
            return OnlineRetailIIStream(df)

    log.warning("[OnlineRetailII] No dataset found. Falling back to synthetic stream.")
    return SyntheticStream(seed=42)


def run_demo(
    duration_sec: int,
    rate: float,
    interval_sec: float,
    k_clusters: int = 5,
    birth_min_users: int = 10,
    death_min_prev_users: int = 10,
    min_abs_users: int = 20,
    min_rel_change: float = 0.15,
    confidence_threshold: float = 0.60,
    stability_threshold: float = 0.35,
    persistence_required: int = 2,
    base_match_similarity: float = 0.75,
    drift_beta: float = 0.20,
) -> None:
    stream = _try_make_stream()
    system = TrueRealTimeSegmentationSystem(
        stream=stream,
        generation_rate_activities_per_sec=rate,
        monitoring_interval_sec=interval_sec,
        k_clusters=k_clusters,
        birth_min_users=birth_min_users,
        death_min_prev_users=death_min_prev_users,
        min_abs_users=min_abs_users,
        min_rel_change=min_rel_change,
        confidence_threshold=confidence_threshold,
        stability_threshold=stability_threshold,
        persistence_required=persistence_required,
        base_match_similarity=base_match_similarity,
        drift_beta=drift_beta,
    )
    system.add_callback(ConsoleNotificationCallback())
    system.add_callback(LogFileNotificationCallback("segment_events.log"))

    print("\nTrue Real-Time Segmentation Demo with Adaptive Event Detection")
    print("=" * 60)
    print(f"Clustering: true real-time CluStream updates, online micro-clusters, streaming user reassignment")
    print("Added methods: adaptive confidence scoring, stability-aware event detection, drift-aware threshold, persistence filtering")
    print(f"Generation rate: {rate} activities/second")
    print(f"Status refresh every {interval_sec} seconds (clustering updates on every activity)")
    print(f"Confidence threshold: {confidence_threshold}")
    print(f"Stability threshold: {stability_threshold}")
    print(f"Persistence required: {persistence_required}\n")

    system.start()
    start = time.time()
    try:
        while time.time() - start < duration_sec:
            time.sleep(max(1.0, interval_sec))
            print(system.status_text())
    finally:
        log.info("Stopping monitoring system...")
        system.stop()

    print("\nFINAL RESULTS")
    print("=" * 60)
    print(system.status_text())
    print("\nCheck 'segment_events.log' for detailed event history!")


def main() -> None:
    print("Adaptive True Real-Time CluStream System")
    print("=" * 55)
    print("1. Quick Demo (2 minutes)")
    print("2. Extended Demo (5 minutes)")
    print("3. Custom Setup")

    choice = input("\nEnter choice (1-3): ").strip()

    if choice == "1":
        run_demo(duration_sec=120, rate=40.0, interval_sec=5.0, k_clusters=5)
    elif choice == "2":
        run_demo(duration_sec=300, rate=40.0, interval_sec=5.0, k_clusters=5)
    elif choice == "3":
        try:
            dur = int(input("Demo duration seconds (e.g., 180): ").strip())
        except Exception:
            dur = 180
        try:
            rate = float(input("Generation rate (activities/sec, e.g., 40): ").strip())
        except Exception:
            rate = 40.0
        try:
            interval = float(input("Monitoring interval seconds (e.g., 5): ").strip())
        except Exception:
            interval = 5.0
        try:
            k = int(input("Number of clusters k (e.g., 5): ").strip())
        except Exception:
            k = 5
        try:
            birth_min = int(input("Birth min users (e.g., 10): ").strip())
        except Exception:
            birth_min = 10
        try:
            death_min_prev = int(input("Death min previous users (e.g., 10): ").strip())
        except Exception:
            death_min_prev = 10
        try:
            min_abs = int(input("Size-change min abs users (e.g., 20): ").strip())
        except Exception:
            min_abs = 20
        try:
            min_rel = float(input("Size-change min relative change (e.g., 0.15): ").strip())
        except Exception:
            min_rel = 0.15
        try:
            conf = float(input("Confidence threshold (e.g., 0.60): ").strip())
        except Exception:
            conf = 0.60
        try:
            stab = float(input("Stability threshold (e.g., 0.35): ").strip())
        except Exception:
            stab = 0.35
        try:
            persist = int(input("Persistence required (e.g., 2): ").strip())
        except Exception:
            persist = 2

        run_demo(
            duration_sec=dur,
            rate=rate,
            interval_sec=interval,
            k_clusters=k,
            birth_min_users=birth_min,
            death_min_prev_users=death_min_prev,
            min_abs_users=min_abs,
            min_rel_change=min_rel,
            confidence_threshold=conf,
            stability_threshold=stab,
            persistence_required=persist,
        )
    else:
        print("Invalid choice. Exiting.")


if __name__ == "__main__":
    main()
