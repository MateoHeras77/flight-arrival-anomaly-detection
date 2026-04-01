# Anomaly Detection in Flight Arrival Patterns

## Overview

Detect atypical days in flight arrival patterns at YYZ using Isolation Forest and LSTM Autoencoder models. The goal is to automatically identify disruptions such as snowstorms, strikes, or other irregular events that cause significant deviations from normal arrival flows.

## Objective

Build an operations resilience tool that flags anomalous arrival days in near real-time, enabling rapid response and resource reallocation.

## Data

All data is **simulated**:

- **Flight arrivals**: Synthetic historical arrival records with timestamps, airlines, origin airports, and delay values following realistic distributions.
- **Disruption events**: Injected anomaly periods simulating snowstorms (clustered delays + cancellations), labor actions (reduced frequency), and ATC slowdowns.
- **Baseline patterns**: Normal daily/hourly arrival curves with weekday/weekend and seasonal variation.

## Approach

1. Generate a multi-year synthetic arrival dataset with embedded anomaly periods.
2. Engineer daily features: arrival counts, mean/std delay, cancellation rate, airline diversity index.
3. Train an Isolation Forest for unsupervised anomaly scoring.
4. Train an LSTM Autoencoder on normal periods and detect anomalies via reconstruction error.
5. Compare both methods and evaluate precision/recall against known injected anomalies.
6. Visualize anomaly timelines and correlate with simulated disruption causes.

## Impact

Strengthens operational resilience by providing early detection of atypical patterns, supporting faster decision-making during disruptions.
