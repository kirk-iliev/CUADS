# Poster Session Knowledge Base — LLRF Modulator Anomaly Detection

A deep reference doc for standing by your poster. Organized so you can jump to whatever a visitor is asking about. Everything here is either (a) pulled from your code / paper / poster, or (b) external context you may get asked about.

> How to use this doc: skim the Table of Contents, read the "Core 60-Second Story" once, then use Ctrl-F during the session. The deep sections (§3 ML, §4 Code, §6 Related Work) are where most of the hard questions will land.

---

## Table of Contents

1. The Accelerator Context — ALS, the linac, modulators, klystrons, PFNs
2. The Control System — EPICS, PVs, the Archiver Appliance, alarm handlers
3. The Machine Learning — RNNs, GRU, Deep SVDD, training, thresholds
4. Deep Code Walkthrough — file-by-file, what each module does and why
5. Operational Engineering Details — masking, grid merge, replay, TZ, tunnel
6. Related Work at Other Accelerators — XFEL, LCLS, CERN
7. Extended Q&A Bank — beyond the short prep doc
8. Glossary — one-line definitions for anything a visitor might ask about
9. External Citations — papers, docs, and sources to point people at

---

## 0. Core 60-Second Story (do not lose this)

> Linac RF modulators are the high-voltage pulse power supplies that drive the klystrons, which produce the RF that accelerates electrons. They drift, arc, and degrade over time, and ALS operators mostly find out about it after the beam goes down. We built a streaming anomaly-detection service that reads the modulator PVs out of the EPICS Archiver in real time, runs a one-class GRU over a two-hour rolling context, and publishes an anomaly score back into EPICS — so operators can see a drift before it becomes a trip. It's config-driven and multi-instance, so the same service can cover other subsystems just by pointing it at new PVs. On the ALS linac it ran with a quiet baseline around ~0.002 and flagged a genuine ~1 kV drop on Feb 5, 2026 before any alarm fired.

Four beats: **problem → what we built → what makes it different → receipts.**

---

## 1. The Accelerator Context

### 1.1 The Advanced Light Source (ALS)

- Third-generation synchrotron light source at Lawrence Berkeley National Laboratory, operating since 1993.
- Storage ring: **1.9 GeV**, 196.8 m circumference, ~500 mA stored current, ~40 beamlines.
- Injector chain: **50 MeV linac → 1.5 GeV booster → 1.9 GeV storage ring.** Top-off injection keeps stored current roughly constant.
- Users: soft X-ray and VUV science, materials, bio, chemistry, environmental science. ALS serves ~2,000 users/year.
- Your work sits on the **linac** — the first stage — where the RF modulators drive klystrons that produce the accelerating RF fields.

### 1.2 ALS-U (the upgrade)

- **~$590M upgrade** to a fourth-generation, diffraction-limited storage ring based on a multi-bend achromat (MBA) lattice.
- Design goal: **~100× brightness** in the soft X-ray regime.
- Accumulator ring added (current storage ring becomes the accumulator after the swap), fresh storage ring replaces the existing one.
- Dark period / long shutdown scheduled around the mid-2020s for the swap-out.
- Why this matters for you: during commissioning of ALS-U, any reliability tooling on legacy subsystems (like the linac) is valuable because operators are juggling a lot of new hardware. A streaming anomaly detector that's already proven on the linac is an obvious thing to port forward. You don't have to promise this, just know it.

### 1.3 Linac RF modulators — what they actually do

The modulator is the **high-voltage pulse power supply** that drives the klystron. Rough shape:

1. A line-voltage supply charges a **pulse-forming network (PFN)** — a ladder of capacitors and inductors — up to tens of kV over milliseconds.
2. A fast switch (classically a **thyratron**, increasingly a solid-state stack) dumps the PFN through a **pulse transformer** into the klystron cathode.
3. Out comes a flat-top high-voltage pulse, a few microseconds long, at hundreds of Hz or less.
4. Meanwhile, a **voltage divider** (your `CapVoltageDivider` PV) reports a scaled-down reading of the capacitor bank voltage so the control room can see what the stack is charging to.

Why they break:
- **Thyratron aging** — cathode emission drops over thousands of hours; triggers get jittery; eventually misfires.
- **Capacitor degradation** — ESR rises with age and temperature cycling; capacitance drifts.
- **Arcing** inside the pulse transformer or klystron; insulation breakdown on connectors.
- **Charging supply drift** — slow drift in set-point regulation, usually thermal.
- **Trigger / timing drift** — small phase slips in the timing system.

The common thread: they start as slow drifts in the charge voltage or pulse shape *before* they trip a hard fault. That's the window you're trying to detect in.

### 1.4 Klystrons — the load behind the modulator

- Linear-beam vacuum tubes that amplify an RF drive signal into kilowatts-to-megawatts of RF.
- Cathode → drift tube → collector; cavities along the tube bunch the electron beam; RF is extracted.
- Klystrons are the *consumer* of the modulator's HV pulse. Modulator problems show up first on the HV/charge side; klystron problems (detuning, vacuum, collector temperature) show up on different PVs. Your model only watches the voltage divider PVs, so you're in a fairly narrow lane — say so if someone pushes you on scope.

### 1.5 Why PV-level anomaly detection is even interesting

- Operators already have threshold alarms for gross faults, but those are manually set and don't catch subtle multivariate drifts.
- A model trained on "normal" can catch *shape* changes — e.g. two modulators that used to track together starting to separate — without anyone having to write a rule.
- It's cheaper than deploying extra instrumentation. Everything is already in the Archiver.

### 1.6 Common pushback, disarmed

- *"Isn't this just a threshold with extra steps?"* — A single-PV threshold can't catch multi-PV decorrelation or waveform-shape changes; the one-class model sees all PVs jointly and sees their time dynamics.
- *"Why not just use operator experience?"* — Operator attention is finite; a 24/7 quiet score that only pings on change is a staff-multiplier, not a replacement.
- *"What if the model is wrong?"* — It publishes a score to a PV; it doesn't trip anything. A human is still in the loop.

---

## 2. The Control System — EPICS

### 2.1 What EPICS is

**Experimental Physics and Industrial Control System.** Open-source distributed control system software started at LANL/ANL in the late 1980s. Used at essentially every major accelerator (ALS, LCLS, APS, ESRF, DESY/XFEL, ITER, SNS, J-PARC, Diamond, etc.).

Core ideas:
- Everything in the accelerator is a **Process Variable (PV)** — a named channel with a value, timestamp, and status.
- PVs live on **IOCs (Input/Output Controllers)** — small servers close to the hardware.
- Clients (control-room screens, scripts, your anomaly service) read and write PVs over the network.
- ALS has on the order of **~200,000 PVs**.

### 2.2 Channel Access (CA) vs. pvAccess (PVA)

- **CA** is the original EPICS wire protocol — simple scalar/array types, name-server based discovery, `caget` / `caput` / `camonitor` command-line tools. Still the workhorse.
- **pvAccess (PVA)** is the newer protocol — supports structured types (`pvData`), better for composite records and richer metadata. It's the future for complex devices.
- Your `caproto` Python dependency is a pure-Python CA implementation. It's how you'd publish the anomaly-score PV back into the control system without needing the C EPICS base.

### 2.3 The EPICS Archiver Appliance

- Scalable time-series store for PVs. Successor to the older Channel Archiver.
- HTTP REST API you hit: `.../getData.json?pv=...&from=...&to=...` — returns a JSON array of per-PV blocks with a `data` array of `{secs, nanos, val, severity, status}` points.
- **Deadband-triggered sampling:** it stores points when the value changes by more than a configured delta (or on a heartbeat). That's why your raw series is irregular and why you need a grid-alignment step.
- Storage is tiered — Short-Term Store (STS, fast SSD), Medium-Term Store (MTS), Long-Term Store (LTS) — transparently to the client.
- This is what `utils/daq.get_pv` is talking to.

### 2.4 Alarm Handlers — ALH, BEAST, Phoebus

- **ALH (Alarm Handler)** — legacy Motif-based alarm GUI. Configured via static `.alhConfig` files. Still in use at many labs.
- **BEAST / Best Alarm System Toolkit** — modern Java/Kafka-based alarm system; scalable, history, acknowledgements.
- **Phoebus** — the newer Java-based operator-interface suite; includes a Phoebus Alarm UI that talks to BEAST.
- Your future work slide says *"integrate with EPICS alarm handler."* You mean: expose the status PV (`LNRF:MOD:ANOMALY_STATUS`) as an alarm source so BEAST/Phoebus can raise it in the standard operator dashboards and route it through the normal acknowledgement flow. That's a deployment concern, not a new model.

### 2.5 PV naming at ALS

- Convention (roughly): `DEVICE:SUBSYS:PROPERTY` — e.g. `LNRF:MOD1:CapVoltageDivider`. `LNRF` = Linac RF, `MOD1` = modulator 1, `CapVoltageDivider` = the capacitor-bank voltage divider reading.
- Your output PVs (`LNRF:MOD1:CapVoltageDivider:AnomalyScore`, `LNRF:MOD:ANOMALY_STATUS`) follow the same convention by colon-appending.

---

## 3. The Machine Learning

### 3.1 RNNs, briefly

A recurrent neural network processes a sequence `x_1, x_2, ..., x_T` by maintaining a hidden state `h_t` that gets updated at each step: `h_t = f(h_{t-1}, x_t)`. Vanilla RNNs suffer vanishing/exploding gradients on long sequences — the standard fixes are LSTM (1997) and GRU (2014).

### 3.2 GRU (Cho et al., 2014)

The Gated Recurrent Unit, introduced in **"Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"** (Cho, Van Merriënboer, Gulcehre, Bougares, Schwenk, Bengio — EMNLP 2014). Two gates instead of LSTM's three:

```
r_t = σ(W_r · [h_{t-1}, x_t])              # reset gate
z_t = σ(W_z · [h_{t-1}, x_t])              # update gate
h̃_t = tanh(W · [r_t ⊙ h_{t-1}, x_t])       # candidate state
h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t     # new state
```

- **Update gate z_t** controls how much of the old state to keep vs. overwrite with the new candidate.
- **Reset gate r_t** controls how much of the old state feeds into the candidate.
- **Roughly 30% fewer parameters than an LSTM of the same hidden size**; empirically comparable on many tasks, sometimes better on short/medium sequences. Good fit when you have moderate data volumes, which is your situation (~7 days of training).

In your code (`models/oneclass_gru.py`): `nn.GRU(bias=False, num_layers=2, hidden_size=32)` → a `nn.Linear(bias=False)` head → an 8-dimensional latent `z`. Both biases are disabled — see §3.5 on hypersphere collapse.

### 3.3 One-class classification — the lineage

#### 3.3.1 Tax & Duin — Support Vector Data Description (SVDD), 2004

- *"Support Vector Data Description"*, David M.J. Tax and Robert P.W. Duin, Machine Learning 54(1), 2004.
- Kernel-based: find the smallest hypersphere in kernel-feature space that contains the training data.
- Points far from the center → anomalies. A handful of support vectors define the boundary.
- Computationally heavy (kernel matrix) and doesn't scale to large data or end-to-end-learn a feature space.

#### 3.3.2 Ruff et al. — Deep SVDD / Deep One-Class Classification, 2018

- *"Deep One-Class Classification"*, Lukas Ruff et al., ICML 2018.
- Learn an encoder `φ(x; W)` that maps inputs into a feature space where the normal training data collapses around a fixed center `c`.
- Objective (soft-boundary and one-class variants; you use the one-class variant):
  ```
  L(W) = (1/N) · Σ_i || φ(x_i; W) − c ||²  +  (λ/2) · ||W||²
  ```
- The classic failure mode: **hypersphere collapse** — the network finds the trivial solution `φ(x) = c` for every x, driving loss to zero while learning nothing. Two structural guards in the paper:
  1. **No bias units anywhere** in the encoder (otherwise `φ` can realize a constant by zeroing weights and using bias).
  2. **Freeze the center** `c` (don't let the optimizer move it) and initialize it from a forward pass of the untrained network averaged over training data.

- You do both. `bias=False` on the GRU and Linear; the center is a `register_buffer` (not a parameter) so the optimizer can't touch it; it's initialized from the mean latent of the training set with a tiny Gaussian jitter if the norm comes out too small.

- Optional knowledge: newer variants include *Patch SVDD* (2020, image anomaly localization) and *Deep SAD* (semi-supervised Deep Anomaly Detection, Ruff et al. 2020).

#### 3.3.3 Why not an autoencoder?

Autoencoders reconstruct — you'd use reconstruction error as the anomaly score. They work and many accelerator papers use them (see §6). Trade-offs you can articulate:

- One-class is **directly optimizing for "normal-ness"** rather than "reconstructability." An autoencoder can reconstruct anomalies too if they're structurally simple.
- One-class gives a **single scalar score** (distance to center) which is interpretation-friendly.
- Autoencoders can be more sample-hungry for good reconstructions.
- Trade-off: autoencoders give you back a reconstructed signal you can plot vs. the real one, which is operationally intuitive.

### 3.4 Why your input representation matters

Your preprocessing chain:
1. **Time-grid alignment** (zero-order hold) — archived points are irregularly sampled; you snap to a 60-second grid via `np.searchsorted(..., side="right") − 1`.
2. **Masking** — values below `min_value` (200 V) are treated as machine-off and replaced with NaN, then forward/back-filled.
3. **Normalization** — per-PV `(x − μ) / σ`, with `σ` clamped to at least `std_clamp = 0.5` to avoid dividing by near-zero (extremely quiet PVs would otherwise blow up small fluctuations into huge z-scores).
4. **Baseline subtraction** — subtract the median of the first 10 timesteps of each sequence. This is the single most important design choice: *the model learns temporal deviation patterns, not the absolute operating point.* If the linac is running at 23 kV today and 24 kV next month, the model doesn't care.
5. **Sequences** of `seq_len=10` steps (10 minutes in your v2 config) with stride 60 (one per hour).

### 3.5 Threshold calibration

From the paper:
```
θ_warn  = s_max · α_w        (α_w = 2.0 in your config)
θ_anom  = s_max · α_a        (α_a = 3.5 in your config)
```
where `s_max` is the maximum anomaly score on the training set. Idea: the training set is by construction "normal," so the largest score it produces is the loudest the score should ever get for normal operation; scale that by 2× for warning and 3.5× for anomaly. Deployed values in the paper: **θ_warn = 0.0091, θ_anom = 0.0159**.

Why multiplicative instead of percentile-based: you want thresholds that *scale with the natural variability of the training data*, which `s_max` captures. A percentile cut (say p99) is an alternative you could defend.

Things you can say about trade-offs:
- If `s_max` is an outlier, your thresholds are too loose. Pragmatic counter: you inspect the training distribution visually (which `train_oneclass_llrf.py` does — it prints p50/p90/p95/p99/p99.5/p99.9/max) and can manually clamp `s_max`.
- You could use p99 · α, or a Gaussian-fit tail. Multiplicative from max is simple and has been stable in practice for you.

### 3.6 Adam + gradient clipping

- **Adam** (Kingma & Ba, 2014) — adaptive learning rate per parameter using running estimates of first and second moments of the gradient. Default β₁=0.9, β₂=0.999, ε=1e-8. Robust on this scale of data.
- **Gradient clipping** (`max_norm=1.0`) — rescale the gradient if its L2 norm exceeds 1. Standard hygiene for RNNs because the recurrence can produce large gradients on certain inputs.

### 3.7 Concept drift — the thing that will eventually bite you

- **Concept drift** = the statistical properties of the data change over time. The accelerator ages; thresholds calibrated in December may be wrong by next December.
- Mitigations (pick what you actually do / plan to do):
  1. **Periodic retraining** from a fresh window of known-normal data.
  2. **Online / incremental updating** of the center or normalization stats.
  3. **Drift monitoring** — watch the distribution of anomaly scores and alert the human if the base rate shifts.
  4. **Calibration sets** — a curated "known good" window operators can rebuild against.
- Your config re-training is a human-triggered retraining against a fresh date range. That's perfectly defensible for a research-prototype deployment.

### 3.8 Why the latent dim is 8 and not something bigger

- You have only 2 input PVs and seq_len=10 → information content per sample is small. A tiny latent is appropriate; a huge one encourages collapse or overfitting.
- General guidance: `latent_dim ≪ input_dim × seq_len`. Two is a bit extreme; you could justify 4–16 and land on 8 experimentally.

---

## 4. Deep Code Walkthrough

### 4.1 `config.json`

The entire system is **config-driven**. Each list entry is one *instance*. Current instance:

```json
{
  "instance_name": "LLRF_Modulators",
  "pvs": ["LNRF:MOD1:CapVoltageDivider", "LNRF:MOD2:CapVoltageDivider"],
  "training": {
    "start_date": "2025-12-08T00:00:00",
    "end_date":   "2025-12-14T23:59:59",
    "step_sec": 60,
    "seq_len": 10,
    "stride": 60,
    "min_value": 200.0,
    "std_clamp": 0.5,
    "model_params": {
      "latent_dim": 8, "hidden_size": 32, "num_layers": 2,
      "epochs": 60, "lr": 0.001, "batch_size": 128
    }
  },
  "inference": {
    "collection_interval_sec": 10,
    "context_hours": 2,
    "threshold_scale_warning": 2.0,
    "threshold_scale_anomaly": 3.5,
    "output_pvs": {
      "score":  "LNRF:MOD1:CapVoltageDivider:AnomalyScore",
      "status": "LNRF:MOD:ANOMALY_STATUS"
    }
  },
  "checkpoint_path": "models/checkpoints/llrf_modulators_v2.pt"
}
```

Adding a second instance = copy this block, change the PVs, give it a different `instance_name` and `checkpoint_path`. The service picks it up at startup and spawns another thread for it. **This is the core extensibility story on your poster.**

### 4.2 `models/oneclass_gru.py`

- `GRUOneClass(nn.Module)` — `nn.GRU(input_dim, hidden_size, num_layers, bias=False)` + `nn.Linear(hidden_size, latent_dim, bias=False)`. Exposes `self.center` as a buffer (not parameter).
- `build_aligned_matrix(data_dir, step_sec, min_value, pv_names)` — loads each PV's JSON dump, grid-aligns, applies the machine-off mask, returns `(X, t_sec, pv_names)`.
- `build_sequences(X, t_sec, seq_len, stride)` — windows the time series, subtracts the median of the first 10 timesteps per window (the baseline subtraction).
- `train_model(...)` — Adam, one-class loss, gradient clipping. Warm-up step: do a forward pass over all training sequences to get the initial center; if its norm comes out below 0.01, add Gaussian jitter (`torch.randn_like(center_init) * 0.001`) so it's not the zero vector (which is another collapse trap).
- `encode_all(model, seqs, device)` — batched forward pass returning the latent vectors.
- `compute_anomaly_scores(model, seqs, device)` — `‖z − c‖₂` per window.
- `load_model(path)` — restores the state dict *and* the auxiliary metadata (norm mean/std, PV names, step_sec, seq_len, thresholds, score_stats). This is what keeps train-time preprocessing coherent with deploy-time preprocessing.

### 4.3 `utils/training_service.py`

`run_training_for_instance(instance_config)`:

1. Download the training window via `download_instance_data` (daily chunks into `data/training/<instance_name>/<pv>.json`) — notable: treats the config date strings as **Berkeley local time** (`America/Los_Angeles`), not UTC. That matters because operators think in local days.
2. Align → build sequences (after baseline subtraction).
3. Normalize: `μ = X.mean(axis=0)`, `σ = max(X.std(axis=0), std_clamp)` to avoid division by ~0.
4. `train_model(...)` — returns the trained model + loss history.
5. Calibrate: run `compute_anomaly_scores` over training sequences, capture `{max, p99, mean}`, compute `θ_warn` and `θ_anom`.
6. Save a checkpoint dict: `model_state`, `input_dim`, `seq_len`, `step_sec`, `latent_dim`, `hidden_size`, `num_layers`, `pv_names`, `norm_mean`, `norm_std`, `score_stats`, `threshold_warning`, `threshold_anomaly`.

Everything the inference pipeline needs is in that single `.pt` file. No external normalization JSON drift.

### 4.4 `utils/daq.py`

- `get_pv(pv_name, start, end)` → HTTP GET against `BASE_URL/getData.json` with URL-quoted PV and ISO timestamps. Default `BASE_URL = https://localhost:8080/archappl_retrieve/data/getData.json` — that's the local end of the SSH tunnel (see `tunnel.sh`).
- `_merge_archiver_responses(responses)` — merges chunked JSON responses, dedups by timestamp, preserves order.
- `download_pvs_from_csv` — batch downloader that uses a `multiprocessing.Pool` to parallelize across PV names. Used in the paper's offline prep.
- `_snapshot_windows` — for sampling short windows every N hours (useful in diagnostic scripts).

### 4.5 `jobs/bootstrap_context.py`

Purpose: **warm-start** the streaming inference with a `seq_len`-step context so you don't have to wait seq_len collection intervals before the first score.

Three modes:
- Default: `--hours 24` → last 24 h from now.
- `--replay-date YYYY-MM-DD` → 2-hour pre-context ending at that date's UTC midnight (used with `streaming_job.py --replay-date` to stream a past day as if it were live).
- `--start ... --end ...` → explicit UTC window.

Alignment logic (`fetch_context`):
```python
t_all = np.concatenate([s[0] for s in series.values()])
t_min, t_max = t_all.min(), t_all.max()
grid = np.arange(t_min, t_max, step_sec)
idx  = np.searchsorted(t_sec, grid, side="right") - 1   # zero-order hold
X[:, col] = vals[idx]
```
Drop rows where any PV is non-finite, trim to `SEQ_LEN`, save to `data/streaming/context.npz`.

**Zero-order hold** = for each grid point, take the most recent value at or before it. Appropriate for slow-changing set-points / readings; for fast waveforms you'd use a more careful resampler.

### 4.6 `jobs/streaming_config.py`

The streaming-specific constants. Relevant numbers:
- `COLLECTION_INTERVAL_SEC = 10` — how often the collector polls the archiver.
- `ARCHIVER_QUERY_WINDOW_SEC = 15` — 5-second overlap to catch late-arriving points.
- `CONTEXT_HOURS = 2` — rolling context span.
- `STEP_SEC = 60.0` — model grid spacing.
- `SEQ_LEN = 120` — ⚠️ 120 in the streaming config but 10 in `config.json`. This is a **v1 vs v2** thing: the streaming_job version used a longer seq_len; the instance config you deploy uses 10. The model checkpoint is the source of truth at inference time (`meta.get("seq_len", SEQ_LEN)`).
- `DASHBOARD_PORT = 5000`.

### 4.7 `anomaly_service.py` (the "meat")

Orchestrator. One `AnomalyInstance(threading.Thread)` per instance in `config.json`.

Lifecycle:
```
AnomalyInstance.__init__
  └── load_and_bootstrap()     # load model + warm rolling context
tick()  (loop, every collection_interval_sec)
  ├── fetch incremental window from archiver
  ├── merge() into rolling context
  │     └── grid-bucket logic:
  │           next_grid_point = ((latest_old_hour // step_sec) + 1) * step_sec
  ├── inference()
  │     ├── mask < 200V → NaN → ffill/bfill
  │     ├── normalize with stored μ,σ
  │     ├── baseline subtract (median of first 10 timesteps)
  │     ├── pad if short
  │     ├── forward pass → latent z → score = ‖z − c‖
  │     ├── recovery suppression (10 grid points after OFF→ON)
  │     └── classify: NORMAL / WARNING / ANOMALY / OFF
  └── _publish_score()          # caput to the score + status PVs, append JSONL
```

Why a `threading.Thread` per instance and not a process pool? Threads are cheaper and the GIL is fine here — each instance is dominated by HTTP I/O (archiver) and small torch forward passes, not CPU-bound work. You can run a dozen instances in one Python process.

Timezone: `LOCAL_TZ = ZoneInfo("America/Los_Angeles")`. Log filenames and date-bucketing are local; wire-protocol timestamps (to the archiver, in the archiver responses) are UTC. This separation is crucial — see §5.4.

### 4.8 `jobs/streaming_job.py`

An older 3-thread daemon (collector / inference / writer) communicating via `queue.Queue`. Still works; kept around for:
- **Replay mode** (`--replay-date`) — stream a historical day at real-time speed, useful for demo / testing / chasing historical events.
- **Noise injection** (`--noise-std`) — add Gaussian noise to the stream to stress-test thresholds.
- Severity classification that writes one of `normal / warning / anomaly / suppressed` per step.

`anomaly_service.py` is the newer in-process design; `streaming_job.py` is the reference streaming implementation. In a question, you can say "the production design is `anomaly_service.py`, but `streaming_job.py` is still the cleanest way to replay history."

### 4.9 `jobs/results_writer.py`

Thread-safe **JSONL writer** with **daily rotation** and an `index.json` that indexes runs by date. Each line is one scored timestep: `{t, score, status, pv_values, instance}`. Flat files, no database dependency, trivial to grep/awk. The dashboard (`app.py`, Flask on port 5000) reads these to render.

### 4.10 `train_oneclass_llrf.py`

Standalone offline trainer. More comprehensive diagnostics than the service's training path: prints **p50 / p90 / p95 / p99 / p99.5 / p99.9 / max** of the training scores, produces **PCA** and **t-SNE** plots of the latent space, computes the threshold as `max × scale_factor`. Use this during research iteration; `utils/training_service.py` for production re-train.

### 4.11 `analyze_day.py`

Offline diagnostic. Fetches a full UTC day plus the pre-context, runs sliding inference with a vectorized window-index trick:
```python
idx = np.arange(n_windows)[:, None] + np.arange(seq_len)[None, :]
windows = X[idx]    # shape (n_windows, seq_len, n_pvs)
```
Plots raw PVs + anomaly score with threshold bands; masks recovery windows with a vectorized cumulative OR:
```python
for i in range(1, recovery_len + 1):
    hide_score_mask[i:] |= is_currently_off[:-i]
```
This is the script you'd run to produce a Feb 5, 2026 event plot for someone who wants to see the receipts.

### 4.12 `tunnel.sh`

```bash
ssh -L 8080:controls-web.als.lbl.gov:443 asulc@access-ctrl1.als.lbl.gov
```
SSH tunnel from your laptop to the ALS controls web server. Everything in `utils/daq.py` is aimed at `https://localhost:8080/...` so the tunnel and production modes look identical to the rest of the code.

### 4.13 `requirements.txt`

`numpy`, `torch`, `matplotlib`, `scikit-learn`, `flask`, `caproto`, `requests`, `tqdm`. No exotic dependencies — this was intentional: the service has to be maintainable by whoever inherits it.

---

## 5. Operational Engineering Details

### 5.1 Machine-off masking — the full pipeline

Problem: when the linac isn't running, the divider reports ~0 V. If you let those zeros through:
- They *dominate* the training distribution (off-time is long).
- Post-normalization they become large negative z-scores, hiding real signal.
- The model learns "normal = off," which is exactly wrong.

Solution:
```
raw  →  where(raw < min_value) → NaN
           ↓
        ffill / bfill
           ↓
     normalize + baseline subtract
           ↓
        to model
```
`min_value = 200 V` for the modulators — comfortably below the operating charge voltage, comfortably above the off-state noise floor.

### 5.2 Recovery suppression

After an OFF→ON transition, the very first windows contain the machine coming back up, which is genuinely a large deviation from steady state — but it's a *known* pattern, not a fault. Solution: blank the score for the first **10 grid points** (10 minutes at step_sec=60) after any such transition.

This is stored as a boolean mask and OR'd down a small loop (`hide_score_mask[i:] |= is_currently_off[:-i]`) so it's vectorized and fast.

### 5.3 Grid-bucket merge

The collector pulls a 15-second query window every 10 seconds (5 s overlap for robustness against late-arriving points). Raw points come in at irregular timestamps. To merge them into the rolling grid:
```python
next_grid_point = ((latest_old_hour // step_sec) + 1) * step_sec
```
= the next multiple of `step_sec` after the latest existing grid point. For every grid point between `next_grid_point` and `now`, take the most recent raw point on or before it (zero-order hold), push it onto the rolling buffer, drop the oldest row if you exceed `seq_len`.

Key invariant: grid points are *never* re-written. Late data is just missed. This keeps inference deterministic and replayable.

### 5.4 Timezone handling

- Archiver wire protocol: UTC.
- Config dates (`start_date`, `end_date` in `config.json`): **local Berkeley time**. That's the convention operators use.
- Log file names and daily rotation in `results_writer.py`: local.
- `ZoneInfo("America/Los_Angeles")` is the single source of truth. Forgetting this gets you 7- or 8-hour offset bugs during DST.

### 5.5 Replay mode

`python -m jobs.streaming_job --replay-date 2026-02-05` feeds the streaming pipeline that day's archived data as though it were live. The pre-context for the replay is bootstrapped with `python -m jobs.bootstrap_context --replay-date 2026-02-05` which fetches the 2 hours ending at UTC midnight of that date.

Use cases: demo the Feb 5 detection for a visitor at the poster, regression-test thresholds against historical incidents, stress-test with `--noise-std`.

### 5.6 Tunnel mode vs. production

Identical code paths. Tunnel mode points `localhost:8080` at the ALS controls web server via SSH. Production deployment would run the service on a machine inside the ALS network, pointed at the archiver directly, and would add a `caproto` publisher for the output PVs.

### 5.7 Latency / throughput back-of-envelope

- Model forward pass: `seq_len=10` × 2 PVs through a 2-layer GRU at hidden_size=32 + linear to 8. On a single CPU core that's sub-millisecond.
- Archiver query: network-bound, typically ~50–200 ms per PV, parallel over PVs.
- `collection_interval_sec = 10`, so the loop has ~10 s of slack on a 50 ms compute budget — comfortable.
- JSONL append is a single `write()` + `flush()`; millisecond-scale.
- You are *nowhere near* any resource ceiling. This system would scale to many dozens of instances on a single host.

### 5.8 Fault recovery

- If the archiver is unreachable: the tick skips the merge and logs the failure; the rolling context stays stale. Inference still runs against the last-known window (scores become flat / meaningless until data returns).
- If the model file is missing at startup: the instance thread raises and exits; other instances continue.
- If a PV is missing from a chunked response: that chunk is dropped; the alignment step handles partial data.
- No single point of failure across instances (each has its own thread + its own state).

---

## 6. Related Work at Other Accelerators

### 6.1 European XFEL — Sulc, Eichler, Wilksen (closest cousins to your work)

- **Sulc et al., "Data-driven Anomaly Detection in High-Voltage Pulse Generators used for Klystron Modulators at the European XFEL"**, arXiv:2405.12391, 2024. Uses GPR + autoencoder-style approaches on klystron modulator pulse waveforms. Their data is *waveforms* (kHz-scale pulse traces) rather than slow PVs like yours — so their problem is reconstructing a pulse shape and yours is detecting a slow deviation. Different grain, same spirit.
- **Eichler, Sulc, Wilksen et al., 2023** — anomaly detection on SRF cavity signals at E-XFEL. Autoencoder-based. Often cited as reference [7] in your paper.
- Key differentiator you can highlight: their work is *on-waveform* and offline/batch; yours is *on-PV-timeseries* and online/streaming. Complementary.

### 6.2 SLAC / LCLS — CoAD

- *"Collective Anomaly Detection"* (CoAD) framework at LCLS/SLAC. Learns joint distributions over many device PVs, uses it for LCLS subsystem monitoring. Similar design philosophy to yours: online, PV-driven, EPICS-native. Their model choices differ (see their papers for current design).

### 6.3 CERN — Beam Loss Monitor autoencoders

- LHC beam loss monitor (BLM) data has been studied with autoencoders for early fault detection. Anomalies in the BLM map are a proxy for magnet / collimator issues.
- Reference direction: LHC operations papers 2019–2022 exploring ML-based BLM anomaly flagging.

### 6.4 XFEL parity-space (classical)

Parity-space methods — from fault-detection-and-isolation literature — build analytical redundancy relations between correlated signals and flag residuals. Classical, no ML. Cited in some of the E-XFEL work as a baseline to compare ML against. Worth knowing if someone asks "couldn't you do this with linear methods?"

### 6.5 Other directions worth name-dropping

- **Informer / Autoformer / PatchTST** (2021–2023) — transformer-based time-series models; relevant for "why not a transformer?" questions. Answer: dataset size and latency; you wanted something small and fast. A transformer would be defensible but overkill at 2 PVs × seq_len 10.
- **TranAD** (Tuli et al., VLDB 2022) — transformer anomaly detection specifically for multivariate time series. Published baselines on industrial datasets.
- **Time-series anomaly detection benchmarks**: UCR / NAB / SMAP / MSL / SWaT. None of these are accelerator data; be careful about claiming direct comparability.

---

## 7. Extended Q&A Bank

### 7.1 Non-ML visitor

**Q: So what does this actually do?**
A: Listens to the modulator voltage readings in real time, and gives you a single number that says "how weird does this look compared to normal." When the number crosses a threshold, it flags it.

**Q: Why didn't someone do this already?**
A: Bits of it exist — operators have rule-based alarms, and there's been offline ML on accelerator data at other labs. What's new here is the specific combination of EPICS-native streaming, one-class model per subsystem, and config-driven multi-instance.

**Q: Can it prevent downtime?**
A: It can give operators a few-minute head start on a drift they'd otherwise only catch when something tripped. Whether that becomes prevention depends on what operators do with the warning. Our goal is to get them the signal earlier; the intervention is theirs.

**Q: What happens if it's wrong?**
A: It publishes a score to a PV; it does not trip any interlocks. A human is always in the loop.

**Q: Could this be used on other parts of the accelerator?**
A: Yes — that's the point of the config. Adding a new subsystem is a config block with its PV list and a re-train against a known-good week. No code changes.

### 7.2 ML-curious visitor

**Q: Why a GRU and not an LSTM or transformer?**
A: GRU is ~30% fewer parameters than LSTM and performs comparably on short sequences, which is all we have (seq_len=10). A transformer is defensible but overkill — the data rate, sequence length, and training-set size don't justify the extra parameters or latency.

**Q: Why one-class instead of an autoencoder?**
A: One-class directly optimizes for "normal-ness" — distance from a learned center in latent space. Autoencoders optimize reconstruction, which can also reconstruct anomalies if they're simple. And one-class gives you a single interpretable scalar per window.

**Q: Hypersphere collapse — how do you prevent it?**
A: Two structural choices from Ruff 2018. All biases are turned off in the encoder, and the center is frozen (initialized from a warm-up forward pass over the training data, never updated by the optimizer). Without either of those, the network can drive loss to zero by collapsing to a constant.

**Q: How do you pick the threshold?**
A: From the training score distribution. We use `θ_warn = s_max × 2.0` and `θ_anom = s_max × 3.5`. It's multiplicative so the thresholds track the natural variability of the training window. You could also use high percentiles — both are defensible. We cross-check visually against the p99/p99.9/max distribution.

**Q: Concept drift?**
A: Real issue. Current plan is periodic retraining from a fresh known-good window, triggered by humans looking at the score distribution over time.

**Q: What's the loss function exactly?**
A: `L = (1/N) · Σ ||z_i − c||²` where `z_i` is the latent for sequence i and `c` is the frozen center. One-class Deep SVDD from Ruff 2018.

**Q: How much training data?**
A: One week at 60-second resolution — ~10,000 windows after striding.

**Q: What are your input dimensions?**
A: 2 PVs × 10 timesteps = 20 real numbers per window. Out of the GRU → 8-dim latent. Tiny model.

### 7.3 Systems / ops visitor

**Q: Where does this run?**
A: Currently on a dev machine over an SSH tunnel to the archiver; production would put it on a control-system-side host with `caproto` publishing the score and status PVs back into EPICS.

**Q: What's the failure mode if the archiver is down?**
A: The tick skips; the rolling context stays stale; no new scores. No cascading failure.

**Q: How do you get data in and out?**
A: In: HTTP `getData.json` against the EPICS Archiver Appliance. Out: `caput` to two publisher PVs (score + status), plus a JSONL log per run for debugging and a Flask dashboard for quick inspection.

**Q: Latency?**
A: Collection every 10 s, forward pass is sub-millisecond on CPU. End-to-end latency from archive write to anomaly score is dominated by the 10 s polling cadence plus archiver flush delay.

**Q: How do I add a new subsystem?**
A: Append a block to `config.json` with the PV list and training window, run the training pipeline against that block, drop the checkpoint in `models/checkpoints/`, restart the service. No code changes.

**Q: Can multiple instances share a model?**
A: They could if PVs and architectures matched; currently each instance has its own checkpoint for isolation.

**Q: How do operators see the output?**
A: Two EPICS PVs (score + status) that they can wire into any OPI. A local Flask dashboard for development. And eventually an alarm-handler entry (BEAST/Phoebus) so the status PV shows up in the normal operator alarm list.

### 7.4 Validation / receipts

**Q: What have you actually caught?**
A: On Feb 5, 2026, the system flagged a ~1 kV drop on one of the modulators several minutes before any traditional alarm. Baseline score through the rest of the week was around 0.002 (well below the 0.0091 warning threshold).

**Q: False positive rate?**
A: Over the deployment window the flagged events aligned with genuine operational signatures (recoveries, the Feb 5 drop). We don't have a formal FPR quote because the base rate of true anomalies is low enough that the denominator is small; we track it qualitatively against operator logs.

**Q: Did you compare against a simpler baseline?**
A: Per-PV threshold alarms already exist; those miss multivariate decorrelation. A PCA-based reconstruction baseline would be the natural simple comparison and is future work.

**Q: What's your ground truth?**
A: Operator logs and archived interlock/trip events. This is the structural hard part of accelerator anomaly detection — labeled anomaly data is rare and inconsistent.

### 7.5 Future work

- **Alarm handler integration** — make the status PV a first-class BEAST/Phoebus alarm source.
- **More subsystems** — LLRF cavities, magnet power supplies, vacuum, cryogenics.
- **Online retraining** / drift monitoring — automatic refresh of normalization stats and/or periodic checkpoint refresh.
- **Explainability** — per-PV score contribution (gradient attribution), so operators know *which* PV drove the flag.
- **Richer models** — the infrastructure is model-agnostic; a transformer or a VAE could slot in behind the same pipeline.
- **Unit & integration tests** — currently light; production readiness needs coverage.

### 7.6 Gotcha questions

**Q: Your poster says baseline ~0.002 and your paper says ~0.004. Which is it?**
A: (Be honest — I haven't independently re-checked the logs — check before the poster session.) Likely one reflects a pre-Feb-5 window, the other the post-recovery window. Concede the inconsistency calmly and offer to dig into the JSONL logs with them if they care.

**Q: What if the training window contained an undetected anomaly?**
A: Then our `s_max` is inflated and the thresholds are loose. Visual inspection of the training score distribution is the current defense. A more principled version uses robust statistics (trim the top N percent before computing s_max).

**Q: Why did you hand-code the EPICS archiver client instead of using an existing Python wrapper?**
A: Archiver-appliance endpoints are simple REST — a requests wrapper is a page of code, and it keeps our dependency surface small. `caproto` handles the pub side.

**Q: Why seq_len=10 in config.json but SEQ_LEN=120 in streaming_config.py?**
A: The `streaming_config.py` constants are a default for the legacy `streaming_job.py`. The production `anomaly_service.py` trusts the checkpoint's `meta["seq_len"]`, which is 10 for the v2 model.

**Q: Isn't `std_clamp = 0.5` arbitrary?**
A: Yes, it's a hyperparameter. It's set just high enough to keep post-normalization values sensible during very quiet machine periods. Tightening it would amplify noise in low-variance regions.

**Q: Why Python threads instead of asyncio?**
A: Each instance is dominated by blocking HTTP calls that already have good thread ergonomics; `asyncio` would force us to change `requests` → `aiohttp` and complicate the torch integration for no throughput gain.

---

## 8. Glossary

- **ALS** — Advanced Light Source, LBNL. 1.9 GeV synchrotron.
- **ALS-U** — Advanced Light Source Upgrade, ~$590M, ~100× brightness.
- **Linac** — linear accelerator. ALS's 50 MeV injector.
- **Booster** — intermediate synchrotron; ALS's takes 50 MeV → 1.5 GeV.
- **Storage ring** — circulating ring where stored electrons radiate to beamlines.
- **Beamline** — the experimental endstation fed by synchrotron light.
- **Modulator** — HV pulse power supply for a klystron.
- **Klystron** — vacuum-tube microwave amplifier; produces accelerating RF.
- **PFN (Pulse Forming Network)** — L-C ladder shaping the HV pulse.
- **Thyratron** — gas-filled switching tube; classical modulator switch.
- **CapVoltageDivider** — scaled-down reading of a capacitor bank voltage.
- **EPICS** — Experimental Physics and Industrial Control System.
- **PV (Process Variable)** — EPICS-named channel with value + metadata.
- **IOC** — Input/Output Controller; the EPICS server close to hardware.
- **CA (Channel Access)** — classical EPICS wire protocol.
- **pvAccess (PVA)** — newer structured EPICS protocol.
- **caproto** — pure-Python CA implementation (your dependency).
- **Archiver Appliance** — scalable EPICS time-series store, HTTP API.
- **Deadband sampling** — only store values that change by more than δ.
- **STS / MTS / LTS** — short- / medium- / long-term archiver tiers.
- **ALH / BEAST / Phoebus** — EPICS alarm handling stacks (legacy → modern).
- **GRU** — Gated Recurrent Unit; Cho 2014.
- **LSTM** — Long Short-Term Memory; Hochreiter & Schmidhuber 1997.
- **SVDD** — Support Vector Data Description; Tax & Duin 2004.
- **Deep SVDD** — learnable one-class hypersphere; Ruff 2018.
- **Hypersphere collapse** — trivial constant solution to one-class loss.
- **Autoencoder** — reconstruction-based model; common anomaly baseline.
- **Adam** — adaptive-moment stochastic optimizer; Kingma & Ba 2014.
- **Gradient clipping** — rescale the gradient if its norm exceeds a cap.
- **Concept drift** — data distribution shifts over time.
- **Zero-order hold** — interpolate-by-repeat-last-value resampling.
- **JSONL** — newline-delimited JSON, one record per line.
- **Channel Archiver** — predecessor to Archiver Appliance.
- **OPI** — Operator Interface (control-room screen).

---

## 9. External Citations

- Cho, K., et al. *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.* EMNLP 2014. arXiv:1406.1078. — The GRU paper.
- Ruff, L., et al. *Deep One-Class Classification.* ICML 2018. — Deep SVDD.
- Tax, D.M.J.; Duin, R.P.W. *Support Vector Data Description.* Machine Learning 54(1), 2004.
- Kingma, D.P.; Ba, J. *Adam: A Method for Stochastic Optimization.* ICLR 2015. arXiv:1412.6980.
- Hochreiter, S.; Schmidhuber, J. *Long Short-Term Memory.* Neural Computation 1997.
- Sulc, A., et al. *Data-driven Anomaly Detection in High-Voltage Pulse Generators used for Klystron Modulators at the European XFEL.* arXiv:2405.12391, 2024.
- Eichler, A.; Sulc, A.; Wilksen, T., et al. *Anomaly detection on SRF cavity signals at European XFEL.* 2023.
- EPICS Documentation. https://epics-controls.org/
- EPICS Archiver Appliance. https://slacmshankar.github.io/epicsarchiver_docs/
- caproto. https://caproto.github.io/caproto/
- Phoebus (CS-Studio). https://control-system-studio.readthedocs.io/
- BEAST / Alarm System. https://github.com/ControlSystemStudio/phoebus/tree/master/app/alarm
- Advanced Light Source. https://als.lbl.gov/
- ALS-U. https://als.lbl.gov/als-u/
- LBNL BLUR program. https://education.lbl.gov/blur/
- Tuli, S., et al. *TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series.* VLDB 2022.
- PyTorch `nn.GRU`. https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- PyTorch `torch.nn.utils.clip_grad_norm_`. https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html

---

*End of knowledge base. Pair this with `poster_session_prep.md` for the elevator pitch, walk-through order, and logistics.*
