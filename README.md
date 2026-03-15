# Monitoring Customer Segment Dynamics Using Clustering and Event-Based Alerts

This repository contains the implementation accompanying the research paper:

**"Monitoring of Customer Segment Dynamics Using Clustering and Event-Based Alerts"**

The project introduces a monitoring-oriented framework for **detecting the evolution of customer segments in streaming behavioral data** using clustering and event-based alerts.

Traditional customer segmentation methods typically produce **static snapshots** of customer behavior. In contrast, this framework continuously monitors customer activity streams, detects structural changes in behavioral segments, and generates **interpretable alerts about segment evolution**.

---

## Overview

The system transforms continuous customer activity data into **dynamic behavioral segments** and detects meaningful structural changes such as:

- Segment growth
- Segment shrinkage
- Segment birth
- Segment disappearance

The framework combines:

- Incremental **user profile updates**
- Periodic **clustering over RFM features**
- **Temporal segment matching**
- **Drift-aware detection**
- **Confidence-calibrated event alerts**

The goal is to bridge the gap between **academic clustering research** and **operational customer analytics systems**.

---

## Architecture

The monitoring pipeline consists of the following components:


Customer Activity Stream
│
▼
Stream Ingestion Layer
│
▼
User Profile Manager
(Incremental RFM updates)
│
▼
Monitoring Scheduler
(Periodic clustering)
│
▼
KMeans Clustering
│
▼
Evolution Detection Layer
(Birth / Death / Growth)
│
▼
Confidence Scoring
│
▼
Notification System
(Email / Slack / Webhooks)


---

## Key Features

### Real-Time Monitoring

Customer profiles are updated continuously from incoming activity events.

### Behavioral Segmentation

Customer segments are computed using clustering on **RFM features**:

- Recency
- Frequency
- Monetary value

### Evolution Detection

The system identifies structural events in customer segments:

- Segment birth
- Segment death
- Segment growth
- Segment shrinkage

### Stability-Aware Detection

To reduce noisy alerts, the framework includes:

- Temporal stability estimation
- Persistence filtering
- Drift-aware centroid matching

### Confidence Scoring

Detected events are assigned a **confidence score** based on:

- Segment size
- Temporal stability
- Persistence
- Cluster separation
- Silhouette quality

Only high-confidence events trigger alerts.

---

## Datasets Used

The experiments were conducted using the following public datasets:

### Online Retail II
A transactional dataset containing retail purchases from an online store.

### Instacart Online Grocery Dataset
A large-scale dataset of grocery shopping behavior.

Both datasets were replayed in **streaming simulation mode** to evaluate the monitoring system.

---

## Experimental Results

The framework demonstrates:

- Stable clustering structures over time
- Effective detection of segment size changes
- Reduced alert noise through persistence filtering
- Identification of economically meaningful customer groups

Example segmentation results include:

- Regular mid-value customers
- Dormant low-value customers
- Loyal active customers
- VIP customers
- High-value niche segments

---
