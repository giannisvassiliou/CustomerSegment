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
"""

from __future__ import annotations
import re
import os
import time
import queue
import json
import logging
import argparse
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
log = logging.getLogger(__name__)



# ---------------------------------------------------------------------
# Instacart Dataset Loader
# ---------------------------------------------------------------------
def load_instacart_user_activity(instacart_dir: str):
    orders = pd.read_csv(os.path.join(instacart_dir, "orders.csv"))
    prior = pd.read_csv(os.path.join(instacart_dir, "order_products__prior.csv"))

    train_path = os.path.join(instacart_dir, "order_products__train.csv")
    if os.path.exists(train_path):
        train = pd.read_csv(train_path)
        op = pd.concat([prior, train], ignore_index=True)
    else:
        op = prior

    basket_sizes = op.groupby("order_id").size().rename("basket_size").reset_index()

    df = orders.merge(basket_sizes, on="order_id", how="left").fillna({"basket_size": 1})
    df = df.sort_values(["user_id", "order_number"]).reset_index(drop=True)

    base_time = datetime(2017, 1, 1, tzinfo=timezone.utc)
    activities = []
    user_offsets = {}

    for row in df.itertuples():
        uid = int(row.user_id)
        user_offsets.setdefault(uid, 0)

        if not pd.isna(row.days_since_prior_order):
            user_offsets[uid] += int(row.days_since_prior_order)

        ts = base_time + timedelta(days=user_offsets[uid])
        ts = ts.replace(hour=int(row.order_hour_of_day), minute=0, second=0, microsecond=0)

        activities.append(
            UserActivity(
                user_id=uid,
                amount=float(row.basket_size),  # proxy: basket size
                timestamp=ts,
                invoice_id=str(row.order_id),
            )
        )

    activities.sort(key=lambda x: x.timestamp)
    return activities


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
) -> Tuple[np.ndarray, KMeans | None, float, Dict[int, float]]:
    n = int(X.shape[0])
    if n < 2:
        return np.zeros(n, dtype=int), None, -1.0, {}

    k_eff = max(2, min(int(n_clusters), n - 1))
    try:
        km = KMeans(n_clusters=k_eff, random_state=seed, n_init=n_init)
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


class BatchSegmentationEngine:
    def __init__(
        self,
        n_clusters: int = 5,
        seed: int = 42,
        n_init: int = 20,
        base_match_similarity: float = 0.75,
        drift_beta: float = 0.20,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.seed = seed
        self.n_init = int(n_init)
        self.last_chosen_k = int(n_clusters)
        self.prev_user_assignments: Dict[int, str] = {}
        self.scaler = StandardScaler()
        self._prev_segments: Dict[str, Segment] = {}
        self._next_seg_num = 0
        self.threshold_adapter = DriftAwareThreshold(base_sim=base_match_similarity, beta=drift_beta)
        self.last_match_similarity = base_match_similarity
        self.last_drift_score = 0.0

    def cluster(self, profiles: Dict[int, UserProfile], now: datetime) -> Tuple[Dict[str, Segment], float]:
        user_ids = list(profiles.keys())
        if not user_ids:
            return {}, -1.0

        now = ensure_utc(now)
        feats_raw = np.vstack([profiles[uid].features(now) for uid in user_ids])
        pop_quantiles = {
            "recency": (float(np.quantile(feats_raw[:, 0], 0.33)), float(np.quantile(feats_raw[:, 0], 0.67))),
            "frequency": (float(np.quantile(feats_raw[:, 1], 0.33)), float(np.quantile(feats_raw[:, 1], 0.67))),
            "monetary": (float(np.quantile(feats_raw[:, 2], 0.33)), float(np.quantile(feats_raw[:, 2], 0.67)), float(np.quantile(feats_raw[:, 2], 0.90))),
        }

        dynamic_match_similarity, drift_score = self.threshold_adapter.update(feats_raw)
        self.last_match_similarity = dynamic_match_similarity
        self.last_drift_score = drift_score

        X = self.scaler.fit_transform(feats_raw)
        labels, model, sil, per_cluster_sil = _fixed_k_cluster(X, self.n_clusters, self.seed, self.n_init)
        self.last_chosen_k = self.n_clusters

        segments_by_label: Dict[int, List[int]] = {}
        for i, lab in enumerate(labels):
            segments_by_label.setdefault(int(lab), []).append(i)

        label_order = sorted(segments_by_label.keys())
        centroids_std = [model.cluster_centers_[lab] for lab in label_order] if model is not None else []
        centroids_raw = [np.mean(feats_raw[segments_by_label[lab], :], axis=0) for lab in label_order]

        mapping = _match_centroids_raw(self._prev_segments, centroids_raw, min_sim=dynamic_match_similarity)

        label_to_seg_id: Dict[int, str] = {}
        for idx_in_list, lab in enumerate(label_order):
            if idx_in_list in mapping:
                label_to_seg_id[lab] = mapping[idx_in_list]
            else:
                seg_id = f"seg_{self._next_seg_num}"
                self._next_seg_num += 1
                label_to_seg_id[lab] = seg_id

        segid_to_raw_centroid = {
            label_to_seg_id[lab]: np.array(centroids_raw[idx_in_list], dtype=float)
            for idx_in_list, lab in enumerate(label_order)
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

        segments: Dict[str, Segment] = {}
        for idx_in_list, lab in enumerate(label_order):
            seg_id = label_to_seg_id[lab]
            member_users = seg_members.get(seg_id, [])
            size = len(member_users)
            revenue = float(sum(profiles[uid].total_revenue for uid in member_users))
            rpu = revenue / size if size > 0 else 0.0
            label, summary = _segment_characterization(np.array(centroids_raw[idx_in_list], dtype=float), pop_quantiles)
            segments[seg_id] = Segment(
                seg_id=seg_id,
                size=size,
                revenue=revenue,
                revenue_per_user=rpu,
                silhouette=float(per_cluster_sil.get(int(lab), sil if sil is not None else float("nan"))),
                characterization=label,
                behavior_summary=summary,
                centroid_std=np.array(centroids_std[idx_in_list], dtype=float) if idx_in_list < len(centroids_std) else np.zeros(feats_raw.shape[1]),
                centroid_raw=np.array(centroids_raw[idx_in_list], dtype=float),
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



class InstacartStream:
    def __init__(self, activities) -> None:
        self.activities = list(activities)
        if not self.activities:
            raise ValueError("Instacart dataset produced no activities.")
        self.i = 0
        self.n = len(self.activities)

    def next_activity(self) -> UserActivity:
        a = self.activities[self.i]
        self.i = (self.i + 1) % self.n
        return a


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


class BatchOnlyRealTimeSystem:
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
        self.engine = BatchSegmentationEngine(
            n_clusters=k_clusters,
            seed=42,
            n_init=20,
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
            "batch_runs": 0,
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
            with self._lock:
                self.stats["activities_processed"] += 1
                self.stats["total_users"] = self.profile_mgr.count()
                self.stats["queue_size"] = self.q.qsize()

    def _monitoring_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self.monitoring_interval)
            now = utc_now()
            profiles = self.profile_mgr.snapshot()
            if len(profiles) < 10:
                continue

            segments, sil = self.engine.cluster(profiles, now)
            self.current_segments = segments
            events = self.detector.detect(segments, now)

            with self._lock:
                self.stats["batch_runs"] += 1
                self.stats["last_silhouette"] = sil
                self.stats["last_drift_score"] = self.engine.last_drift_score
                self.stats["last_match_similarity"] = self.engine.last_match_similarity

            for ev in events:
                self._dispatch(ev)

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
        lines.append("\nReal-Time Clustering Status (BATCH-ONLY, ADAPTED)")
        lines.append("-" * 60)
        lines.append(f"Activities generated: {s['activities_generated']}")
        lines.append(f"Activities processed: {s['activities_processed']}")
        lines.append(f"Queue size: {s['queue_size']}")
        lines.append("")
        lines.append("Batch clustering:")
        lines.append(f"  Batch runs: {s['batch_runs']}")
        lines.append(f"  Total users (profiles): {s['total_users']}")
        lines.append(f"  Chosen k (last): {self.engine.last_chosen_k}")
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



def _looks_like_instacart_dir(path: str) -> bool:
    return (
        os.path.isdir(path)
        and os.path.exists(os.path.join(path, "orders.csv"))
        and os.path.exists(os.path.join(path, "order_products__prior.csv"))
    )


def _find_instacart_dir() -> Optional[str]:
    candidates = []

    env_dir = os.environ.get("INSTACART_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()

    candidates.extend([
        cwd,
        script_dir,
        os.path.join(cwd, "instacart"),
        os.path.join(cwd, "Instacart"),
        os.path.join(cwd, "data", "instacart"),
        os.path.join(cwd, "dataset", "instacart"),
        os.path.join(script_dir, "instacart"),
        os.path.join(script_dir, "Instacart"),
        os.path.join(script_dir, "data", "instacart"),
        os.path.join(script_dir, "dataset", "instacart"),
    ])

    seen = set()
    for d in candidates:
        if d and d not in seen:
            seen.add(d)
            if _looks_like_instacart_dir(d):
                return d

    # one-level recursive search from cwd and script dir
    roots = [cwd, script_dir]
    for root in roots:
        try:
            for entry in os.scandir(root):
                if entry.is_dir() and _looks_like_instacart_dir(entry.path):
                    return entry.path
        except Exception:
            pass

    return None


def _try_make_stream() -> Any:
    instacart_dir = _find_instacart_dir()

    if instacart_dir:
        log.info("[Instacart] Loading dataset from %s", instacart_dir)
        activities = load_instacart_user_activity(instacart_dir)
        log.info("[Instacart] Loaded %d activities. Ready.", len(activities))
        return InstacartStream(activities)

    log.warning(
        "[Instacart] No dataset found. Pass --instacart-dir /path/to/dataset "
        "or set INSTACART_DIR. Required files: orders.csv and order_products__prior.csv. "
        "Falling back to synthetic stream."
    )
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
    system = BatchOnlyRealTimeSystem(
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

    print("\nBatch-Only Instacart Segmentation Demo with Adaptive Event Detection")
    print("=" * 60)
    print(f"Clustering: fixed-k KMeans (k={k_clusters}), standardized RFM features, stable centroid matching")
    print("Added methods: adaptive confidence scoring, stability-aware event detection, drift-aware threshold, persistence filtering")
    print(f"Generation rate: {rate} activities/second")
    print(f"Monitoring every {interval_sec} seconds")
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
    print("Adaptive Batch-Only Real-Time Clustering System (Instacart)")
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
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--instacart-dir",
        dest="instacart_dir",
        default="",
        help="Path to directory containing orders.csv and order_products__prior.csv",
    )
    args, unknown = parser.parse_known_args()

    if args.instacart_dir:
        os.environ["INSTACART_DIR"] = args.instacart_dir

    main()
