# System Technical Reference
*Configurable Real-Time Anomaly Detection Service — ALS LLRF MVP*

---

## 1. System Overview

The system is a multi-stage pipeline with three phases: **training**, **context bootstrapping**, and **streaming inference**. All three phases are orchestrated by `anomaly_service.py`, which reads a `config.json` file to instantiate one or more independent detection instances. Each instance monitors a named set of EPICS PVs and runs as a parallel thread.

```
config.json
    │
    ├─► [Training Phase]     utils/training_service.py
    │       ├── Download PV data from EPICS Archiver Appliance
    │       ├── Align to uniform time grid
    │       ├── Normalize + build sliding-window sequences
    │       ├── Train GRUOneClass model (Deep SVDD)
    │       └── Calibrate thresholds → save checkpoint (.pt)
    │
    └─► [Streaming Phase]    anomaly_service.py :: AnomalyInstance
            ├── Load checkpoint
            ├── Bootstrap rolling context (jobs/bootstrap_context.py)
            └── Inference loop (tick every N seconds)
                    ├── Query archiver for latest data
                    ├── Merge into rolling context buffer
                    ├── Run GRU forward pass
                    ├── Apply operational masking
                    └── Log score + publish status
```

---

## 2. Configuration (`config.json`)

Each entry in `config.json` defines one detection instance. Key fields:

| Field | Description |
|---|---|
| `instance_name` | Human-readable label; used in log filenames and console output |
| `pvs` | List of EPICS PV names to monitor jointly |
| `training.start_date` / `end_date` | Training data window (interpreted as Berkeley local time / America/Los_Angeles) |
| `training.step_sec` | Time grid resolution in seconds (e.g. `60` = 1-minute bins) |
| `training.seq_len` | Sequence length in timesteps (e.g. `120` = 2-hour window at 1 min resolution) |
| `training.stride` | Stride for sliding-window sequence extraction during training |
| `training.min_value` | Values below this are treated as machine-off and excluded from training |
| `training.std_clamp` | Minimum allowed per-channel standard deviation during normalization (prevents division by near-zero std) |
| `training.model_params` | `latent_dim`, `hidden_size`, `num_layers`, `epochs`, `lr`, `batch_size` |
| `inference.collection_interval_sec` | How often the streaming loop polls the archiver (seconds) |
| `inference.context_hours` | Rolling context window to maintain (hours) |
| `inference.threshold_scale_warning` | Warning threshold = training max score × this factor |
| `inference.threshold_scale_anomaly` | Anomaly threshold = training max score × this factor |
| `checkpoint_path` | Path to save/load the trained model checkpoint |

---

## 3. Data Acquisition (`utils/daq.py`, `utils/training_service.py`)

### Source
All PV data is fetched from the **EPICS Archiver Appliance** via its HTTP `getData` API. The function `get_pv(pv_name, start, end)` wraps this query and returns raw JSON archiver response objects.

### Chunked fetching
Long time ranges are split into **24-hour chunks** for training downloads and **6-hour chunks** for context bootstrapping. This is an archiver-friendliness measure to avoid timeout or oversized responses.

### Response format
Archiver responses are lists of dicts with keys `secs` (Unix epoch integer), `nanos` (sub-second fractional part), and `val` (float). The parser computes `t_sec = secs + nanos * 1e-9` to get full-precision timestamps.

### Time grid alignment (`build_aligned_matrix`)
Raw PV data arrives at irregular intervals (archiver deadband-triggered storage). It is aligned to a **uniform time grid** of resolution `step_sec` using a nearest-neighbor lookup (`np.searchsorted`): each grid point takes the value of the most recent raw sample at or before that time. Rows where any PV value is `NaN` or below `min_value` are dropped before training.

---

## 4. Training Pipeline (`utils/training_service.py`, `models/oneclass_gru.py`)

### Step 1 — Download
Historical PV data for the configured training window is downloaded in daily chunks and cached to disk as JSON files under `data/training/<instance_name>/`.

### Step 2 — Alignment and normalization
The aligned matrix `X` (shape: `[n_steps, n_pvs]`) is **globally normalized** per channel:
- `mean` and `std` computed over the training set
- `std` is clamped to a minimum (`std_clamp`, default 0.5) to prevent instability on low-variance channels
- `X_norm = (X - mean) / std`

Normalization statistics (`norm_mean`, `norm_std`) are saved into the checkpoint and applied identically at inference time.

### Step 3 — Sequence extraction (`build_sequences`)
A sliding window of length `seq_len` is stepped over `X_norm` with stride `stride`, producing a 3D array of shape `[n_samples, seq_len, n_pvs]`.

Each sequence also undergoes **sequence-relative baseline subtraction**: the median of the first 10 timesteps of the sequence is subtracted from all timesteps. This removes the absolute voltage level from the representation, so the model learns *temporal deviation patterns* rather than absolute values. Using the median (rather than mean) of the first 10 steps makes the baseline robust to brief single-minute noise spikes at sequence onset.

### Step 4 — Model architecture (`GRUOneClass`)
```
Input: [batch, seq_len, n_pvs]
  └─► GRU (input_size=n_pvs, hidden_size=H, num_layers=L, bias=False)
        └─► last hidden state h_n[-1]: [batch, H]
              └─► Linear (H → latent_dim, bias=False)
                    └─► z: [batch, latent_dim]
```

The model is a GRU encoder followed by a single linear projection. No decoder is used. **Bias terms are disabled throughout** to support the one-class (Deep SVDD) objective, which requires the network not to trivially solve the loss by learning a constant offset.

### Step 5 — One-class training (Deep SVDD)
The loss function is:

```
L = mean_over_batch( ||z - c||^2 )
```

where `c` is a fixed center vector (registered as a non-trainable buffer). The network learns to map all normal sequences to a compact region around `c`.

**Center initialization**: Before training begins, a warm-up forward pass runs all training sequences through the randomly-initialized network. The center `c` is set to the mean of all resulting latent vectors. This is the standard Deep SVDD initialization; without it, a bias-free network with near-zero inputs will map all sequences to approximately zero, making `c = 0` trivially optimal and producing zero gradient signal (mode collapse). If the computed center norm is less than 0.01, a small random perturbation is added to ensure non-degenerate gradients.

Training uses **Adam optimizer** with gradient clipping (`max_norm=1.0`).

### Step 6 — Threshold calibration
After training, all training sequences are re-encoded and their anomaly scores (distances from `c`) are computed. The training score distribution characterizes "normal" behavior:

- `threshold_warning = score_stats["max"] * threshold_scale_warning`
- `threshold_anomaly = score_stats["max"] * threshold_scale_anomaly`

Using the training maximum (rather than a percentile) as the base ensures the warning/anomaly levels are strictly above anything seen in normal operation.

### Step 7 — Checkpoint
The checkpoint (`.pt` file) stores the model weights, architecture hyperparameters, normalization statistics, sequence parameters, PV names, training score statistics, and calibrated thresholds. Everything needed for inference is self-contained in the checkpoint.

---

## 5. Context Bootstrapping (`jobs/bootstrap_context.py`)

Before the streaming loop begins, the system fetches the most recent `context_hours` of PV data from the archiver, aligns it to the model's time grid, and holds it in memory as a rolling context buffer. This pre-warms the sliding window so inference can begin immediately rather than waiting for `seq_len` new live points to accumulate.

The bootstrap context is a dict:
```python
{
    "t_sec": np.ndarray,   # Unix epoch timestamps, shape [N]
    "X":     np.ndarray,   # Raw (unnormalized) PV values, shape [N, n_pvs]
    "pv_names": list[str],
    "last_update": float   # epoch of last archiver fetch
}
```

The context holds raw (not normalized) values; normalization is applied at inference time using the checkpoint statistics.

---

## 6. Streaming Inference Loop (`anomaly_service.py :: AnomalyInstance`)

The streaming loop runs on a fixed `collection_interval_sec` timer (default 10 seconds).

### 6a — Archiver poll (`tick`)
On each tick, the last 120 seconds of data are fetched from the archiver for each PV. The most recent raw value per PV is captured for display and logging.

### 6b — Context merge (`merge`)
New archiver data is merged into the rolling context buffer using a **grid-bucket alignment** strategy:

1. Determine the next expected grid point (`next_grid_point`) based on the last context timestamp and `step_sec`.
2. If the current wall time has crossed that grid point, a new row is appended to `X` using the nearest available raw sample to the grid boundary (within one `step_sec` tolerance).
3. If the window would exceed `seq_len`, the oldest row is dropped (sliding window).
4. If still within the same grid bucket, the last row of `X` is updated in-place with the most recent archiver value — keeping inference fresh within the bucket without adding a new step.

Only complete rows (all PVs finite at the new grid point) advance the window.

### 6c — Inference (`inference`)
1. **Machine-off masking**: values below 200V are set to `NaN`. `NaN` gaps are filled using forward-fill then backward-fill (`pd.DataFrame.ffill().bfill()`). This propagates the last known valid value across machine-off periods rather than feeding zeros or artificial values to the model.

2. **Normalization**: apply stored `norm_mean` and `norm_std` from checkpoint.

3. **Sequence preparation**: take the last `min(n_steps, seq_len)` rows, apply sequence-relative baseline subtraction (median of first 10 steps), and zero-pad on the left if shorter than `seq_len`.

4. **Forward pass**: the prepared sequence is passed through the loaded `GRUOneClass` model. The output latent vector `z` is compared to the stored center `c`; the anomaly score is `||z - c||_2`.

5. **Recovery masking**: if any raw value in the last `recovery_steps` (10) rows was below 200V, the score is suppressed regardless of its magnitude. This prevents false anomaly alerts in the minutes immediately following a machine-off → machine-on transition, when the context buffer still contains stale filled values.

6. **Thresholding**: score is compared to `threshold_warning` and `threshold_anomaly` from the checkpoint. Status is assigned as `NORMAL`, `WARNING`, `ANOMALY`, or `OFF` (suppressed).

### 6d — Output and logging
Each inference tick produces one record written to a **JSONL score log** (one file per run, line-buffered):

```json
{
  "ts": "2025-12-10T14:32:05-08:00",
  "epoch": 1733866325.0,
  "instance": "LLRF_Modulators",
  "pvs": {"LNRF:MOD1:CapVoltageDivider": 9821.4, "LNRF:MOD2:CapVoltageDivider": 9819.1},
  "score": 0.003241,
  "status": "NORMAL"
}
```

Score is `null` when status is `OFF`. A summary line is also printed to stdout.

---

## 7. Orchestration (`anomaly_service.py :: main`)

1. Load all instance configs from `config.json`.
2. For each instance: if the checkpoint file does not exist, run the full training pipeline (`run_training_for_instance`). If training fails, skip the instance.
3. For each successfully prepared instance, start an `AnomalyInstance` thread (daemon thread). Threads run independently and do not share state.
4. The main thread waits on `KeyboardInterrupt`; on Ctrl-C it signals all threads to stop via `threading.Event` and joins them cleanly.

---

## 8. Key Design Decisions (paper-relevant)

| Decision | Rationale |
|---|---|
| One-class (unsupervised) training | No labeled anomaly examples are available or required. The model learns only the structure of normal operation. |
| GRU encoder (no decoder) | Avoids the complexity of reconstruction-based autoencoders; distance-from-center is a simpler, more interpretable score. |
| Sequence-relative baseline subtraction | Decouples the model from absolute voltage levels; makes it sensitive to *temporal shape* of deviations rather than absolute magnitude. Median over mean for robustness to single-step noise. |
| Bias=False throughout | Required for the Deep SVDD objective to be well-defined; prevents trivial collapse where network learns a fixed offset equal to the center. |
| Machine-off masking + recovery suppression | Distinguishes genuine anomalies from machine state transitions, which is the primary failure mode of naive scalar threshold alarms. |
| Thresholds from training max (not percentile) | Guarantees no training-set point would have triggered a warning/anomaly; thresholds are strictly above all observed normal behavior. |
| Config-driven multi-instance orchestrator | Enables extension to new PV groups without code changes; training and inference parameters are fully externalized. |
