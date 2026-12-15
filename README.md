<p align="center">
  <img src="docs/images/banner.svg" alt="Capping-head anomaly detection: shared masked autoencoder with bounded common-shift compensation" width="100%">
</p>

# Capping-head anomaly detection

Unsupervised anomaly detection on the production data of rotary capping machines, scored **per head and per 60-second window**. The repository ships a frozen model and a local application that applies it to new daily files.

The model is a **shared masked autoencoder with bounded common-shift compensation**. It reconstructs four standardised signals per window. The three-seed mean squared reconstruction error is compared with a machine-specific threshold. The project comes from a master's thesis in Computer Engineering at Politecnico di Torino, carried out with an industrial partner.

> [!IMPORTANT]
> An alert marks a window to inspect. It is not a fault diagnosis. The model was evaluated retrospectively, without verified fault labels, and has no production validation yet.

**Contents:** [Problem setting](#problem-setting) · [Data and signals](#data-and-signals) · [Pipeline](#pipeline) · [Input representation](#input-representation) · [Network and training](#network-and-training) · [Scoring and threshold](#scoring-and-threshold) · [Delivered model](#delivered-model) · [Quick start](#quick-start) · [Scoring new data](#scoring-new-data) · [Synthetic data](#trying-it-without-company-data) · [New runs](#building-a-new-run-from-raw-files) · [Layout](#repository-layout) · [License](#license-and-credits)

---

## Problem setting

<p align="center">
  <img src="docs/images/capper-overview.png" alt="Top view of a rotary capper and side view of one capping head with the four recorded signals" width="90%">
  <br><sub>Generic rotary capper and capping head, from the thesis. It does not depict any specific manufacturer's machine.</sub>
</p>

- **The unit of analysis is one head in one window.** A capper runs many heads on one carousel. A single head that drifts can be hidden in machine-level aggregates.
- **Context shifts are shared.** A change of recipe, cap or setting moves the signals of every head at once. The input representation must separate those common movements from behaviour specific to one head.
- **No fault labels exist.** The controller outcome `FLAG0` means the controller reported no error; it does not certify a healthy head. The model is therefore fitted on clean production as a reference of normal behaviour. It scores how poorly a window fits the relationships learned from that reference.

## Data and signals

Each machine provides two daily Parquet sources: one measurement file per head and one controller-status file. Measurements and status are aligned per head and timestamp. Production is then split into segments at stops, gaps and incompatible operating conditions, so that no window spans two production situations.

| Column | Alias | Reference used to standardise it |
| --- | --- | --- |
| `Hxx Signal1` | S1 | the head's own history, with bounded common-shift compensation |
| `Hxx Signal2` | S2 | median of the other eligible heads at the same endpoint (peer residual) |
| `Hxx Signal3` | S3 | peer residual |
| `Hxx Signal4` | S4 | peer residual |

> [!NOTE]
> Signals, controller codes and machine states are published under neutral aliases: `Signal1`–`Signal4` (plus `Signal5`/`Signal6`, read only by historical diagnostic scripts), `FLAG0`/`FLAG1` for the controller outcome, `Standby` for the all-head idle state. The correspondence with the original export labels stays with the data owner. [`scripts/relabel_raw.py`](scripts/relabel_raw.py) converts an original export into the aliased schema using a local, untracked `labels.local.json` built from [`scripts/labels.template.json`](scripts/labels.template.json).

```text
<machine>/
├── Daily data/
│   └── YYYYMMDD/
│       ├── H01_YYYYMMDD.parquet      # one file per head: timestamped readings of the four signals
│       ├── H02_YYYYMMDD.parquet
│       └── …
└── Daily status/
    └── YYYYMMDD_status.parquet       # controller outcome per head (FLAG0 = no reported error) and Standby state
```

`Signal1` is a measured signal. *Standby* is a controller state: an interval in which all heads are in Standby is excluded and closes a segment.

<p align="center">
  <img src="docs/images/segmentation.png" alt="Segmentation of a signal at a gap, a restart and an all-head Standby interval; windows never cross a segment boundary" width="80%">
  <br><sub>Illustrative, synthetic data. Gaps, restarts and all-head Standby intervals close a segment; windows never cross a boundary.</sub>
</p>

## Pipeline

```mermaid
flowchart LR
    subgraph ING["Ingestion"]
        A1[("Hxx_YYYYMMDD.parquet<br/>per-head readings")] --> A3["Align readings and status<br/>per head and timestamp"]
        A2[("YYYYMMDD_status.parquet<br/>controller outcome")] --> A3
        A3 --> A4["Segment at stops, gaps,<br/>all-head Standby"]
    end
    subgraph WIN["Windowing"]
        A4 --> B1["60 s window per head<br/>new endpoint every 10 s"]
        B1 --> B2["Median of valid readings<br/>per signal"]
    end
    subgraph REP["Representation"]
        B2 --> C1["Signal2 · Signal3 · Signal4<br/>x − median(peers) → robust z"]
        B2 --> C2["Signal1<br/>individual history<br/>+ bounded compensation"]
    end
    subgraph SCO["Scoring"]
        C1 --> D["z ∈ ℝ⁴"]
        C2 --> D
        D --> E1["AE seed 42"] & E2["AE seed 2026"] & E3["AE seed 7"]
        E1 & E2 & E3 --> F["S = mean of the three<br/>per-window MSEs"]
    end
    F --> G{"S > τₘ ?"}
    G -- yes --> H["Alert"]
    G -- no --> I["Below threshold"]
    B2 -. "missing input,<br/>peer or reference" .-> N["Unevaluable<br/>reason recorded"]
```

| Stage | Operation | Module (`backend/app/anomaly_detection/`) |
| --- | --- | --- |
| Ingestion | read measurement and status files; align them per head and timestamp; build segments | `data/raw_day.py`, `data/status.py`, `data/segments.py` |
| Windowing | 60 s windows per head with a 10 s stride; median of the valid readings per signal | `preprocessing/windows.py` |
| Representation | peer residual and robust standardisation; S1 history reference and compensation | `statistics/references.py`, `shift/history.py`, `shift/common.py` |
| Scoring | three seed networks; per-window reconstruction MSE averaged across seeds | `autoencoder/ensemble.py` |
| Decision | comparison with the stored machine threshold, plus the unevaluable bookkeeping | `evaluation/decisions.py`, `evaluation/calibration.py` |

[`inference/pipeline.py`](backend/app/anomaly_detection/inference/pipeline.py) wires these stages together for one production day.

## Input representation

### Windows and eligibility

A window covers 60 s of one head, and a new endpoint is produced every 10 s, so consecutive windows overlap by 50 s. Each signal is summarised by the median of its valid readings. The minimum count of readings for a head is $\max(3, \lfloor \tfrac{1}{2}\,\tilde n_h \rfloor)$, where $\tilde n_h$ is that head's median positive count on the fitting data. A window is scored only when all four inputs and their reference scales are valid. Every other window keeps an explicit reason:

```mermaid
flowchart TD
    W["Window endpoint<br/>head h, machine m"] --> Q1{"Enough valid readings<br/>since the segment start?"}
    Q1 -- no --> R1["window startup"]
    Q1 -- yes --> Q2{"Raw context complete and<br/>a single segment at the endpoint?"}
    Q2 -- no --> R2["incomplete raw context ·<br/>different segments at the endpoint ·<br/>data ended before the endpoint"]
    Q2 -- yes --> Q3{"≥ 3 eligible peers and ≥ half<br/>of the other expected heads?"}
    Q3 -- no --> R3["insufficient peers"]
    Q3 -- yes --> Q4{"Reference centre and scale<br/>finite and non-degenerate?"}
    Q4 -- no --> R4["reference not scoreable"]
    Q4 -- yes --> OK["Four inputs → scored"]
```

An unevaluable window is reported separately. It is never counted as a normal window.

### Peer residual and robust scaling

For signal 2, signal 3 and signal 4, the window median $x_h$ first becomes a residual against the median of the other eligible heads at the same endpoint. This residual is then standardised with a robust centre and scale. Both are estimated per head on clean `FLAG0` fitting windows and frozen afterwards:

$$
r_h = x_h - \operatorname{median}_{j \neq h}(x_j), \qquad
z_h = \frac{r_h - \operatorname{median}(r_h^{\text{fit}})}{1.4826 \cdot \operatorname{MAD}(r_h^{\text{fit}})}
$$

Subtracting the peer median removes movements shared by all heads, such as many recipe changes. The median and MAD limit the influence of the episodes contained in the reference. A zero, non-finite or too-small scale makes the input unevaluable rather than large.

<p align="center">
  <img src="docs/images/robust-scaling.png" alt="Classical versus robust z-score of the same value when 10% of the reference comes from a shifted episode" width="72%">
  <br><sub>Illustrative, synthetic data. A shifted episode inflates the standard deviation (z = 1.1). The MAD-based scale is barely affected (z = 3.3).</sub>
</p>

### Signal 1: individual history with bounded compensation

Peer residuals fail for S1 when one head stays still while the others move: the still head then looks as if it drifted. S1 is therefore compared with the head's **own** history. The centre $\mu_h$ and scale $s_h$ are fitted on the central part of its clean training windows, with a 3.5 robust-scale cutoff and at least 200 retained windows. A movement shared by the group is then removed, but only when the group supports it:

$$
d_h = x_h - \mu_h, \qquad
r_h = \operatorname{sgn}(d_h)\,\min\!\big(|d_h|,\ \max(0,\ \operatorname{sgn}(d_h)\,g_h)\big), \qquad
z_h = \frac{d_h - r_h}{s_h}
$$

Here $g_h$ is the median of the eligible peers' departures from their own references at the same endpoint; the target head is excluded. $g_h$ is set to 0 whenever the support checks fail. The inner `max` removes only a shift in the head's own direction. The outer `min` caps the removal at the head's actual departure, so any excess beyond the group's movement stays visible.

```mermaid
flowchart TD
    A["dₕ = xₕ − μₕ<br/>departure from own history"] --> B{"Peers with a valid reference:<br/>≥ 3 available and ≥ 60 % of them?"}
    B -- no --> K["gₕ = 0 · keep dₕ in full"]
    B -- yes --> C{"≥ 70 % of the available peers agree in sign<br/>and lie within 2.5 of their own scales<br/>of the proposed shift?"}
    C -- no --> K
    C -- yes --> D{"gₕ in the same direction as dₕ?"}
    D -- no --> K
    D -- yes --> E["remove min(|dₕ|, |gₕ|)"]
    E --> F["zₕ = (dₕ − rₕ) / sₕ<br/>observed value, shift and removed amount are saved"]
    K --> F
```

<p align="center">
  <img src="docs/images/shift-compensation.png" alt="Four cases of the compensation rule: head moves further than the group, less than the group, against the group, or peers do not agree" width="90%">
  <br><sub>Illustrative, standardised units. (a) The excess beyond the group stays visible. (b) Removal is capped at the head's own movement. (c) Opposite direction: kept in full. (d) No agreement: kept in full.</sub>
</p>

## Network and training

One network is shared by all machines. The references stay local to each head, so the inputs from every machine are already expressed relative to the head that produced them.

```mermaid
flowchart TB
    subgraph ENC["Encoder"]
        direction LR
        Z["z ∈ ℝ⁴<br/>S1 · S2 ·<br/>S3 · S4"] --> L1["Linear 4→8"]
        M["mask indicator ∈ {0,1}⁴<br/>(training only)"] --> P["Linear 4→8, no bias<br/>zero-initialised"]
        L1 --> ADD(("+"))
        P --> ADD
        ADD --> N1["LayerNorm(8)"] --> G1["GELU"] --> L2["Linear 8→2"]
    end
    L2 --> LAT["latent ℓ ∈ ℝ² · bottleneck"]
    LAT --> L3
    subgraph DEC["Decoder"]
        direction LR
        L3["Linear 2→8"] --> N2["LayerNorm(8)"] --> G2["GELU"] --> L4["Linear 8→4<br/>linear output"] --> ZH["ẑ ∈ ℝ⁴"]
    end
```

**Masked training.** About 25% of the training windows stay intact. In the remaining 75%, one of the four inputs is replaced by a learned per-signal value, and an explicit mask indicator is projected (bias-free linear layer) and added to the first hidden layer before LayerNorm. The target is always the four original values. This forces the network to estimate each signal from the other three, instead of learning a near-identity map through the bottleneck. With $e_j = \hat z_j - z_j$ and hidden input $a$:

$$
\mathcal{L}_{\text{masked}} = e_a^2 + \frac{0.1}{3}\sum_{j \neq a} e_j^2,
\qquad
\mathcal{L}_{\text{intact}} = \frac{1}{4}\sum_{j=1}^{4} e_j^2
$$

<p align="center">
  <img src="docs/images/masked-training.png" alt="Intact and masked training examples through the 4-8-2-8-4 network" width="90%">
</p>

**Sample weighting.** Each window from head $h$ on machine $m$ is weighted by $w_{mh} = 1/(M\,H_m\,n_{mh})$. Here $M$ is the number of machines, $H_m$ the number of heads on machine $m$ and $n_{mh}$ the window count of the head. Every machine therefore receives equal total weight, split equally among its heads, however much production each one recorded. The weights are rescaled to mean 1 and multiply the per-window loss before the batch mean.

| Setting | Value |
| --- | --- |
| Optimiser | Adam, learning rate $10^{-3}$, batch 512, windows shuffled, masks resampled every epoch |
| Model selection | weighted MSE on **intact** validation windows; improvement threshold $10^{-6}$ |
| Stopping | patience 8 epochs, at most 60 epochs; the best weights are restored |
| Ensemble | three independent initialisations (seeds 42, 2026, 7); no noise augmentation |
| Fit data | clean `FLAG0` windows from M0, M1, M2, M5; M4 held out from weight training |

The training loop is in `autoencoder/masking.py` and `autoencoder/training.py`; `autoencoder/backbone.py` defines the architecture.

## Scoring and threshold

At inference the mask is zero and all four inputs are visible. Each seed network $k$ reconstructs the window, and the score is the mean of the three reconstruction errors:

$$
S = \frac{1}{3}\sum_{k=1}^{3}\ \frac{1}{4}\sum_{f=1}^{4}\big(z_f - \hat z_{k,f}\big)^2
$$

The threshold $\tau_m$ is the **weighted 99th percentile** of the scores on separate clean `FLAG0` calibration windows of machine $m$. Each calibration window of head $h$ has weight $1/n_h$, so every head carries the same total mass and the heads with the most windows cannot set the cutoff. Sorted scores sit at the midpoints of their cumulative weight:

$$
p_i = \frac{\sum_{j \le i} w_{(j)} - \tfrac{1}{2} w_{(i)}}{\sum_j w_{(j)}}
$$

$\tau_m$ is read by linear interpolation at $p = 0.99$. A window is an alert when $S > \tau_m$ (strictly); a score equal to the threshold is not an alert. Thresholds are stored before any evaluation, and a new machine never inherits another machine's threshold.

```mermaid
flowchart LR
    subgraph T["Fit (offline)"]
        F1["FLAG0 fit windows<br/>M0 M1 M2 M5"] --> F2["robust references<br/>per head"]
        F2 --> F3["masked training<br/>× 3 seeds"]
    end
    subgraph V["Validation"]
        F3 --> V1["intact validation windows<br/>→ early stopping"]
    end
    subgraph C["Calibration (per machine)"]
        V1 --> C1["FLAG0 calibration windows<br/>→ S per window"]
        C1 --> C2["head-weighted q99<br/>→ τₘ"]
    end
    subgraph I["Inference (frozen)"]
        C2 --> I1["new day → z → S"]
        I1 --> I2{"S > τₘ"}
    end
```

## Delivered model

| Item | Value |
| --- | --- |
| Covered machines | M0, M1, M2, M4, M5. M3 and M6 need their own qualification, references and calibration |
| Unit | one head, one 60 s window, 10 s stride |
| Backbone | 4 → 8 → 2 → 8 → 4, LayerNorm and GELU after both hidden layers |
| Ensemble | seeds 42, 2026, 7; the score is the mean reconstruction MSE |
| Threshold | per machine, head-weighted q99 on `FLAG0` calibration; alert if $S > \tau_m$ |
| Package | `models/final/`: 156 files, each verified by SHA-256 before loading. Internal identifier `AD_PLANT_HISTORY_SIG1_GUARD_20261016_V1:G` |
| Status | selected for diagnostic use; industrial validation is still open |

`scripts/check_final_model.py` recomputes every hash and rejects a changed file. It also checks the frozen profile and loads the three networks, without reading raw measurements and without training.

In this public release the provenance metadata (`FREEZE.json`, `COMPLETE.json`, daily receipts and some historical scripts) was cleaned of local development paths, and the integrity hashes were recomputed accordingly. Signal and state labels were also replaced by neutral aliases. The network weights are byte-identical to the originals; the ensemble fingerprint (`10529686…`) differs from the internal archive only because it also hashes the signal labels.

## Quick start

You need **Python 3.11+** and **Node.js 20+**. The first install downloads dependencies, so it needs network access.

```bash
git clone https://github.com/antoniopotenza19/capping-head-anomaly-detection.git
cd capping-head-anomaly-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
cd backend
python -m pip install -e ".[dev,ml]"
cd ..
python scripts/check_final_model.py   # must print "status": "PASS"
npm start
```

| Output | Meaning |
| --- | --- |
| `PASS` | the 156 model files match their hashes and the three networks load. Without PASS, stop |
| the browser opens `http://127.0.0.1:5195/#execution` | the application is running; `Ctrl+C` stops everything |
| no raw files found | expected on a fresh clone |

Everything runs locally:

```mermaid
flowchart LR
    U(["Browser<br/>127.0.0.1:5195"]) <--> GW["Node.js gateway<br/>scripts/portal-server.mjs<br/>allow-listed routes only"]
    GW <--> BE["FastAPI backend<br/>127.0.0.1:8028<br/>hash checks · inference · receipts"]
    BE --> M[("models/final<br/>weights · references · thresholds")]
    BE --> R[("raw files<br/>measurements · status")]
    BE --> O[("results folder<br/>separate from the inputs")]
```

## Scoring new data

The model stays frozen. Weights, references and thresholds never change, and nothing is trained from the interface. The UI is in Italian, so its labels are quoted below as they appear on screen.

```mermaid
flowchart TD
    S1["1 · Folders (Cartelle)<br/>measurements, status, model archive, results destination"] --> S2["2 · New files (Nuovi file)<br/>names, sizes and dates of the files that arrived"]
    S2 --> S3["3 · Central configuration<br/>period, machines, compatibility confirmation<br/>«Salva configurazione»"]
    S3 --> S4["4 · Preflight («Verifica dati»)<br/>dates ready and rejected, no computation"]
    S4 --> S5["5 · Inference-only confirmation<br/>«Avvia analisi» · progress under local jobs"]
    S5 --> S6["6 · Saved analyses (Analisi salvate)<br/>«Apri risultati» → «Vedi grafici»"]
    S5 -. "stop at end of date / resume<br/>verified dates are not recomputed" .-> S5
```

<p align="center">
  <img src="docs/images/app-saved-analysis.png" alt="Saved analysis in the application: per-head tiles, score, threshold and windows above threshold" width="90%">
  <br><sub>A synthetic example saved in the repository. Blue line: score. Dashed line: stored threshold. Pink points: windows above threshold. On synthetic data almost every window is above threshold, which is expected.</sub>
</p>

For each alert, check three things: whether the window was evaluable, which threshold was in force, and which of the four inputs carries the reconstruction error. Every daily output stores the window identity, the original-unit summaries, the four inputs, the score, the threshold and the decision. A flag can therefore be traced back to its readings.

The same flow is available from the command line:

```bash
npm run model:infer:plan                       # build a plan and print its ID
npm run model:infer -- --plan <ID> --execute   # execute the plan
```

If the raw files are on another disk, set `PLANT_WORKSPACE_ROOTS` and include the clone folder too: the variable replaces the default roots.

The application reads the aliased schema only. An original export is first converted into a separate folder; the source archive is only read:

```bash
cp scripts/labels.template.json labels.local.json   # fill in the original labels; the file is git-ignored
python scripts/relabel_raw.py --map labels.local.json \
    --input "<raw>/Macchina 0" --output "<converted>/Macchina 0"
```

Measurement columns `Hxx <original>` become `Hxx SignalN`, and the controller values in `Machine flag` become `FLAG0`/`FLAG1`; status files are copied unchanged.

## Trying it without company data

The repository contains no industrial raw data. Two synthetic paths exercise the whole chain:

| | What | How |
| --- | --- | --- |
| **A** | two saved synthetic analyses in [`docs/examples/final-model-run/`](docs/examples/final-model-run/) | «Analisi salvate» → example of 22/11/2026 → «Apri risultati» → «Vedi grafici» → head H05: 91 evaluable windows, 5 without score, 82 above threshold |
| **B** | a fake-raw generator (M0, 4 heads, 8 days, seed 42) with a ready recipe | the commands below |

```bash
python scripts/generate_synthetic_raw.py --output .runtime/synthetic
python scripts/reproduce_from_raw.py --config .runtime/synthetic/recipe.json \
    --output .runtime/reproduced              # preflight: checks, computes nothing
python scripts/reproduce_from_raw.py --config .runtime/synthetic/recipe.json \
    --output .runtime/reproduced --execute    # full run
```

The synthetic run uses a single epoch. It shows that the chain executes end to end; it does not reproduce the delivered model. A successful run ends with `COMPLETE.json` and a failed one with `FAILED.json`. Synthetic numbers say nothing about detection performance.

## Building a new run from raw files

A new run repeats the whole chain (references, preparation, three networks, thresholds and evaluation) in a **new folder**. It never overwrites `models/final`. A JSON recipe describes it and splits time into four disjoint, ordered periods:

```mermaid
flowchart LR
    F["<b>fit</b><br/>robust references<br/>and network weights"] --> V["<b>validation</b><br/>early stopping on<br/>intact windows"] --> C["<b>calibration</b><br/>head-weighted q99<br/>per machine"] --> E["<b>evaluation</b><br/>scores and alerts<br/>with frozen τ"]
```

```text
runs/trial_01/
├── FREEZE.json        # recipe plus SHA-256 of code and raw inputs, written before any result
├── window_cache/      # 60 s window summaries and eligibility audit
├── references/        # per-head centres and scales fitted on the fit period
├── prepared/          # standardised four-input windows per period
├── models/E_R1/       # the three seed networks
├── POLICIES.json      # per-machine thresholds τ_m
├── *_scores.parquet   # score, threshold and decision per window
├── summary.csv        # evaluable windows and alerts per head
└── COMPLETE.json      # output manifest with hashes, or FAILED.json
```

The recipe's `training` block accepts only six keys: `batch_size`, `max_epochs`, `patience`, `learning_rate`, `min_delta` and `augmentation_std`. The synthetic generator writes a complete example recipe (`.runtime/synthetic/recipe.json`) that can be used as a template.

## Repository layout

```text
.
├── backend/
│   ├── app/
│   │   ├── anomaly_detection/    # the model, one package per stage
│   │   │   ├── data/             #   raw-day reader, status alignment, segmentation
│   │   │   ├── preprocessing/    #   60 s windows, peer eligibility, production inputs
│   │   │   ├── statistics/       #   robust centres and scales (median / MAD)
│   │   │   ├── shift/            #   S1 history reference and bounded common-shift compensation
│   │   │   ├── autoencoder/      #   backbone, masking objective, training loop, ensemble
│   │   │   ├── evaluation/       #   weighted quantiles, calibration, decisions
│   │   │   └── inference/        #   pipeline.py: from raw day to per-window decision
│   │   ├── workspace/            # job planning, hash-pinned profile, receipts, resume and locks
│   │   ├── analytics/  ml/  experiments/   # frozen helpers imported by the model profile
│   │   └── main.py               # FastAPI application
│   ├── scripts/                  # window extractors used by reproduction runs
│   └── tests_final/              # model and reproduction tests
├── frontend/                     # static UI: folders, new files, jobs and model, saved analyses
├── models/final/                 # delivered package: 3 networks, references, thresholds (read-only)
├── scripts/                      # launcher, model check, synthetic data, reproduction from raw
└── docs/
    ├── examples/                 # saved synthetic analyses
    └── images/                   # figures used in this README
```

```mermaid
mindmap
  root((capping-head<br/>anomaly detection))
    Representation
      60 s windows · 10 s stride
      peer residual + median/MAD
      S1 history + bounded compensation
      unevaluable reasons
    Model
      4→8→2→8→4 · LayerNorm · GELU
      masked objective · visible weight 0.1
      machine/head-balanced weights
      3 seeds · mean MSE
    Decision
      head-weighted q99 per machine
      alert if S > τ
    Operation
      hash-pinned package
      plan → preflight → execute
      resume per verified day
    Reproduction
      recipe: fit · validation · calibration · evaluation
      FREEZE.json before results
      COMPLETE.json manifest
```

## Where to start in the code

| Entry point | Role |
| --- | --- |
| [`backend/app/anomaly_detection/inference/pipeline.py`](backend/app/anomaly_detection/inference/pipeline.py) | one production day, from raw files to per-window decisions |
| [`backend/app/workspace/inference_profile.py`](backend/app/workspace/inference_profile.py) | the only adapter that loads the frozen package, after verifying its hashes |
| [`scripts/check_final_model.py`](scripts/check_final_model.py) | integrity check of `models/final` |
| [`scripts/reproduce_from_raw.py`](scripts/reproduce_from_raw.py) | new run from raw files and a JSON recipe |
| [`scripts/generate_synthetic_raw.py`](scripts/generate_synthetic_raw.py) | fake raw files and example recipe |
| [`frontend/`](frontend/) | static UI served by the local gateway |

## Limitations

- The model is **diagnostic**. It flags windows to inspect; it does not establish faults or physical causes.
- The thesis evaluations are retrospective and have no verified fault labels.
- Only M0, M1, M2, M4 and M5 are covered. A new machine needs its own qualification, references and calibration.
- Consecutive windows share 50 s: many windows above threshold do not mean many faults.
- The compensation rule can also remove a genuine response of one head that moves with the group in the same direction. For this reason the observed S1 value, the shared shift and the removed amount are always saved.

## License and credits

Master's thesis in Computer Engineering by **Antonio Potenza**, Politecnico di Torino, carried out with an industrial partner. Supervisor: Prof. Stefano Quer.

Code, documentation and model are released under the [MIT license](LICENSE).

The figures come from the thesis. The interface icons are Phosphor Icons (MIT license); see [frontend/THIRD_PARTY_NOTICES.txt](frontend/THIRD_PARTY_NOTICES.txt).
