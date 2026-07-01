# Poster Session Prep — A Configurable Unsupervised Anomaly Detection Service at ALS

Audience: mostly ALS people, plus other Berkeley Lab facilities. Assume no anomaly-detection background; assume some know ML at a surface level; assume all know what EPICS and a PV are.

Session: ~60s elevator pitch + 1.5h standing Q&A.

---

## 1. The 60-second elevator pitch

Memorize the arc, not the exact words. Four beats: **problem → what we built → why it's different → result**.

> "The ALS control system exposes over 200,000 EPICS process variables, and today most of those are monitored by a scalar threshold that an operator sets by hand. That approach doesn't scale, it's blind to slow drifts or patterns across multiple correlated channels, and every beam dump or injection pause fires off spurious alarms until operators stop trusting them.
>
> We built a configurable unsupervised service that learns the normal temporal behavior of a group of PVs from unlabeled historical data and produces a single interpretable anomaly score in real time. The model is a small GRU encoder trained with a one-class loss — no labeled fault data needed. On top of the model we layered operational masking: when the machine goes off, the score is suppressed; when it comes back on, we hold alerts for a few minutes while stale data flushes out of the context.
>
> It's deployed right now on two linac modulator capacitor voltage divider channels. During normal operation the score sits quietly around 0.002. On February 5th a known switch-unit fault caused a 1 kV drop on one channel, and our score crossed the anomaly threshold within minutes. Adding a new PV group takes one JSON block — no code changes. Next step is forwarding scores into the ALS alarm handler."

**Timing cue:** roughly 15s per beat. If you need to trim, drop the second sentence of the first paragraph.

**Opening variants if you've already met the person:**
- To an ALS operator: *"You know how every alarm handler has five pages of channels you've muted? This is a crack at the other direction."*
- To an ML person: *"It's a GRU one-class classifier, Deep SVDD objective, wrapped in a streaming service with physics-motivated masking."*
- To a non-technical visitor: *"We built a system that watches the accelerator's health signals and learns what normal looks like, so it can flag when something's off without us having to program every failure mode by hand."*

---

## 2. What to point at while you talk

Your poster is dense. Don't read it — use it. Rough order for a 2-minute walk-through if someone asks for one:

1. **Abstract + Motivation (top left).** Set up the scale problem. "200,000 channels, one threshold each, manually tuned."
2. **Figure 1 (architecture).** One JSON config drives training → bootstrap → inference. Emphasize *configuration-driven* and *multi-instance*.
3. **Model & Training box.** "GRU encoder, one-class loss, single scalar score = distance from a fixed center in latent space." If they nod, go deeper.
4. **Figures 3 and 4 side-by-side (middle).** Normal day vs. fault day. This is your punchline — spend real time here.
5. **Streaming Inference + masking.** "This was 80% of the deployment work. The ML is the easy part; making it shut up during legitimate machine-state transitions is where it earned its keep."
6. **Deployment box + Figure 5.** Actually running, actually producing scores, actually caught something.
7. **Conclusion / Next Steps.** Alarm-handler integration, more subsystems.

---

## 3. Anticipated questions and answers

Grouped roughly by who's likely to ask.

### 3a. "What is this actually?" — non-ML audience

**Q: What's an anomaly detector? Isn't that just a threshold?**
A threshold compares one number to a fixed limit. This model looks at a time window across several channels at once and asks "does this pattern match what I've seen during normal running?" It outputs a single score. A threshold on the score is still there, but the score is richer than any raw signal.

**Q: Why not just use the regular alarm handler?**
We aren't replacing it. The alarm handler is great for hard limits — tripped interlocks, out-of-range voltage, etc. This fills the gap above that: slow drifts, subtle correlations between channels, faults that look fine on any one PV. Long term, the plan is to feed our scores into the alarm handler as just another PV.

**Q: What are these PVs monitoring?**
The capacitor voltage divider on each of the two linac modulators. The modulators pulse high voltage into the klystrons that provide RF to the linac. The capacitor voltage is a clean proxy for stored energy in the modulator — if it drifts or drops, something's wrong with the charging circuit or the switch.

**Q: Why these two PVs and not others?**
Three reasons: (1) a known recent fault that gave us a real test case, (2) these channels have interesting temporal structure and cross-correlation between modulator 1 and 2, and (3) there's a clean window of stable operations to train on. Future work is about expanding to more PV groups that meet those criteria.

**Q: How much training data?**
About a week of stable user operations (Dec 8–14, 2025), sampled on a 1-minute grid.

**Q: Is it running right now?**
Yes, deployed on a service machine polling the archiver every 10 seconds. It has been running since deployment; the score log is append-only.

### 3b. "How does the model actually work?" — ML-curious audience

**Q: Why a GRU? Why not LSTM or Transformer?**
GRU is simpler than LSTM (fewer parameters, one less gate), trains faster, and is plenty for a 10–120-step window. Transformer would be overkill — more data-hungry, larger compute footprint for a streaming service, and we don't have long-range dependencies to exploit here. Attention for longer context is in the paper as future work.

**Q: Why one-class instead of a supervised classifier?**
We don't have labeled faults. Even if we did, we'd be biasing the detector toward known failure modes. One-class learning says "here's what normal looks like; flag anything far from that." It generalizes to fault types we've never seen.

**Q: Why Deep SVDD specifically, over an autoencoder?**
Autoencoders give you reconstruction error as a score, which works but adds a decoder you don't really need. Deep SVDD gives you a single scalar — the distance from latent vectors to a fixed center — directly interpretable, no decoder to tune. Ruff et al.'s 2018 paper is the canonical reference.

**Q: What's the loss function?**
Mean squared distance of the encoder's latent output from a fixed center: `L = (1/N) Σ ||z_i − c||²`. We push all normal sequences toward `c`; anomalies end up far from it.

**Q: Where does the center come from?**
Before training starts, we run all training sequences through the randomly-initialized network once and take the mean of the latent outputs. That becomes `c`, and it's frozen from then on. This is the standard Deep SVDD initialization.

**Q: Why not just let the center be a learned parameter?**
Trivial collapse. If the center is learnable and the model has no biases, the loss is minimized by sending both the latents and the center to zero. You get perfect loss and a useless model. Freezing the center and disabling biases both prevent that.

**Q: Why are all biases disabled?**
Same reason. With bias terms, the network can trivially learn the constant function equal to the center. Ruff et al. require bias-free networks for this exact reason.

**Q: What's the latent dimension?**
8. The input is 2 PVs × 120 timesteps (or 10, depending on the configured sequence length); the GRU hidden state is 32; we project down to an 8-dim latent for distance computation.

**Q: What's this baseline-subtraction thing?**
Each sequence, at training and inference time, has the median of its first 10 timesteps subtracted from every timestep. That removes the absolute operating point. The model learns *how the signal changes over time*, not *what its DC level is*. Median instead of mean because it's robust to brief noise spikes at the sequence onset.

**Q: How are the thresholds set?**
After training we re-encode every training sequence and compute its distance from `c`. The maximum observed training score is the reference. Warning threshold = max × 2.0, anomaly threshold = max × 3.5. By construction, no training point would have triggered an alert. The config also supports using a high percentile (99.5th or 99.9th) instead of the max, which is more robust to a single weird training sequence.

**Q: What if the training data has a fault in it that you didn't know about?**
Real risk. We'd learn it as normal and miss it forever. Mitigations: (1) pick a clean window with operator input, (2) use a percentile-based threshold instead of the max so a single outlier doesn't inflate the reference, (3) retrain periodically as we accumulate more known-clean data.

**Q: Isn't this basically Mahalanobis distance in learned-feature space?**
Conceptually yes — you're computing a Euclidean distance in a learned representation. The difference is the representation is shaped by a recurrent network that has access to temporal structure, so two signals with identical histograms but different time dynamics can land at different distances.

### 3c. "How does it actually run?" — systems / operations audience

**Q: What's the latency? Can I trust it in the loop?**
The inference loop ticks every 10 seconds by default. The GRU forward pass on a single sequence is well under a millisecond on CPU — it's dominated by archiver HTTP round-trip, not compute. It's not in any fast control loop; it runs alongside the alarm infrastructure.

**Q: Where does the score go?**
Two places: a JSONL log on the service host (one file per run, line-buffered), and optionally a `caput` to an EPICS PV. Right now the PV publishing is gated on whether we're running on-site vs. through an SSH tunnel.

**Q: What's "operational masking" and why did you bother?**
Two mechanisms. *Machine-off masking*: when a PV drops below a physics-motivated floor (200 V for the modulator), that sample is treated as machine-off. Off-state rows are forward/backward-filled with the last valid reading so the model doesn't see artificial zeros, and the score is reported as `OFF` instead of numerically. *Recovery suppression*: after any off-state observation, we hold alerts for 10 grid points (10 minutes) while the context buffer flushes. Without these, every injection pause or beam dump would fire a false anomaly, and operators would mute the system within a week.

**Q: Why 200 V as the off threshold?**
It's a physics-motivated floor, not a statistical one. Normal operation is in the 228–233 V range (these are divider outputs, not the raw capacitor voltage). 200 V is far enough below normal that nothing legitimate crosses it. It's configurable per instance.

**Q: Why a 2-hour context window?**
Long enough to capture the slow dynamics we care about (thermal drift, injection cycles), short enough that a real fault doesn't get diluted by hours of normal data before it. It's a knob in the config.

**Q: What happens on service restart?**
Clean boot. The orchestrator reads `config.json`, each instance thread calls `load_and_bootstrap()`, which re-pulls the last 2 hours from the archiver to pre-warm the context buffer. Inference starts immediately; we don't wait for 2 hours of live data to accumulate.

**Q: Multi-instance — what does that mean in practice?**
Each entry in the JSON config becomes its own `AnomalyInstance` thread. They share a process but no state. Adding a new PV group that has its own training data means writing a new JSON block and letting the orchestrator auto-train the model on first boot.

**Q: What happens if the archiver is down?**
The fetch call returns non-200, the tick logs a warning and moves on. Context doesn't advance, but the service doesn't crash.

**Q: How much CPU / memory does this take?**
Negligible. Model is ~10k parameters; one inference is a GRU pass over a 120×2 tensor. The full service runs comfortably on a spare VM.

### 3d. Validation / trust — the hardest bucket

**Q: How do you know it's actually working?**
Two pieces of evidence on the poster. Figure 3: normal-operation day, Nov 13 2025, score sits at ~0.002–0.004 all day, well below the 0.0091 warning threshold. Figure 4: Feb 5 2026 fault day, score climbs to ~0.03 (roughly 2× anomaly threshold) within minutes of a known 1 kV drop and returns to baseline once the fault leaves the context window. Those are one good day and one known fault — not a full ROC curve.

**Q: What's your false-positive rate?**
Honest answer: we don't have a rigorously measured rate yet. In the continuous operation period we've logged, the masking mechanisms have kept daily false positives at zero on the modulator channels. Longer-term quantification — with a ground-truth log of machine states and operator-labeled events — is explicit future work.

**Q: What's your false-negative rate / what kinds of faults would you miss?**
Also not rigorously measured yet. A fault whose signature looks locally normal — say, a slow drift that stays within the training envelope — would likely slip through. So would a fault that only manifests in PVs we aren't watching. These are real limitations; the system is a complement to existing monitoring, not a replacement.

**Q: Only one fault in the test window? That's not much to go on.**
Agreed. This is an MVP demonstrating that the architecture works end-to-end, produces operationally-sane outputs, and caught a known event. A statistically robust evaluation needs more ground-truth fault examples and a longer deployment history, both of which come with more operating time.

**Q: How do you know it isn't just memorizing the training week?**
The sequences are baseline-subtracted and normalized per channel, so the model never sees absolute voltages. It's fitting *temporal deviation patterns*. The Feb 5 fault is outside the training window (training ended Dec 14) and the model never saw a drop of that magnitude, yet it scored it high.

**Q: Have you had false positives during development?**
Yes — early on, before the masking logic existed, every beam dump and injection transient produced an alert. That's exactly what motivated building the masking. Today's masking is the scar tissue from those early failures.

**Q: Are the thresholds tuned to make this look good?**
They're set by rule, not by hand: warning = 2× max-training-score, anomaly = 3.5× max-training-score. We picked the scale factors before we saw the Feb 5 event. That said, they're still *tunable* — different PV groups will want different scales based on how noisy their normal operation is.

### 3e. Future / extension

**Q: What subsystems next?**
Candidates are groups where multi-channel temporal correlations actually matter: other RF systems, vacuum groups, power supplies, BPM sets. The bar is (1) a clean operational window for training and (2) channels that move together in normal operation so the multivariate signal is informative.

**Q: How does alarm-handler integration work?**
Publish the score as a PV via `caput`, put a threshold on it in the alarm handler, and let the existing alarm infrastructure route it. The service already supports CA output; integration is a matter of provisioning the alarm-handler config.

**Q: Automated retraining?**
Not yet. The training pipeline is one function call (`run_training_for_instance`), so plumbing it into a scheduled job is straightforward. The harder problem is selecting clean training windows automatically — currently that's a human call.

**Q: Attention / Transformer architectures?**
Mentioned in the paper as a direction. The motivation would be longer context — say, a day or a week of history. For 2-hour windows GRU is sufficient and cheaper.

**Q: Online learning?**
Not in this version. Retraining is so cheap (minutes) that periodic full retrains are the path of least resistance.

### 3f. "Gotcha" or comparative questions

**Q: How is this different from the XFEL SRF cavity work (your reference [7])?**
Similar philosophy — unsupervised anomaly detection on accelerator control data — but different architecture and different subsystem. They used autoencoders on SRF cavity signals at EuXFEL. We use Deep SVDD on linac modulator channels at ALS. Both illustrate that unsupervised ML is a viable path for accelerator fault detection.

**Q: Why not just have an operator watch it?**
They do, and this helps them. An operator can absolutely notice a 1 kV drop in real time. They can't watch 200,000 channels continuously, and they can't easily notice a slow drift correlated across three PVs. This is leverage, not replacement.

**Q: Is two PVs really enough to justify all this machinery?**
Fair. Two PVs is where we started to prove the pipeline end-to-end. The value proposition grows with the number of channels and PV groups: the service is *designed* for N instances × M PVs each, and adding a group is one JSON block.

**Q: Couldn't a simple statistical model (rolling mean + k·sigma) do the same thing?**
For a single PV, yes, often. The case for this approach is (1) multi-channel temporal structure — e.g. "mod 1 and mod 2 usually track; they stopped tracking" — and (2) operational masking that's hard to bolt onto a simple statistical detector cleanly. Where a rolling-sigma detector suffices, we should just use that.

**Q: What did you personally build vs. what was off-the-shelf?**
PyTorch, GRU layer, Deep SVDD loss — those are library / textbook. The service architecture, JSON-driven multi-instance orchestration, archiver integration, context-buffer grid-bucket merge, operational masking, threshold calibration, deployment on the ALS service machine — that's the work.

---

## 4. Things to avoid saying

- **"It's just a neural net."** Undersells the pipeline. The ML is the easy part; the deployment engineering is the contribution.
- **"The model catches faults."** Singular: it caught *one* known fault. Stay precise.
- **"It replaces the alarm handler."** It doesn't. It complements.
- **"The thresholds are tuned to..."** They're rule-based, not hand-tuned — say so explicitly.
- **Over-promising on future work.** Alarm-handler integration and more PV groups are on the roadmap; don't commit to timelines unless you have one.

## 5. Things worth saying out loud

- "The masking logic was 80% of the deployment work." Most people will nod hard at this; it matches everyone's real-world experience.
- "One JSON block per instance — no code changes to add a group." That's the system-design pitch and it lands.
- "Honest answer: we don't have a rigorously measured false-positive rate yet." Admitting what you don't know builds more trust than hedging.

---

## 6. Logistics for the 1.5-hour standing session

- Water within reach; your voice will thank you.
- Stand slightly to the side of the poster so people can read while you talk.
- When a group approaches, a simple "*happy to walk you through it*" invites engagement without cornering them.
- Read audience cues early. If they glaze at "Deep SVDD," jump straight to Figures 3 and 4. If they lean in, go deeper.
- If you don't know something, say so — *"great question, I don't have a number on that; I can follow up"* — and ask for their email if it's substantive.
- Have the paper PDF ready on your phone or laptop for anyone who wants more depth.
- Take a 5-minute bathroom break around the 45-minute mark if the flow allows.
- Jot down good questions after people walk away — they're the seeds of the next iteration.

---

## 7. One-line summary to leave with people

> *"A small GRU, a one-class loss, a JSON config, and a lot of masking — a multivariate anomaly detector that actually survives a real accelerator environment."*
