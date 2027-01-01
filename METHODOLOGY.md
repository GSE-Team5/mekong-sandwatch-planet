# Technical Methodology — Mekong Sand Watch

**Where boats keep gathering on the Mekong around Tan Chau, and where sand-mining checks could start.**

A plain-language technical guide to the data, preprocessing, rule-based vessel detection, hotspot clustering, ML activity forecast, validation, and scenario page behind **Mekong Sand Watch** (Tan Chau, Vietnam) across **8 image dates (Nov 2025 – Apr 2026)**.

> **Important caveat:** Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining.

---

## Overview

**Vessel detection is rule-based** — we deliberately do not use a black-box deep learning detector to find boats in imagery. In 3-meter multispectral satellite imagery over a wide river, vessels are physically distinct spectral anomalies on top of a locally smooth water surface, so detection and hotspot clustering are interpretable, physics- and statistics-driven remote sensing algorithms.

A **separate ML model** ([`pipeline/p10_ml_forecast.py`](pipeline/p10_ml_forecast.py)) then forecasts expected mid-river boat sightings per 150 m river cell on unseen dates using only derived outputs (no raw imagery and no hotspot labels as inputs).

```mermaid
flowchart LR
    A["OpenStreetMap<br/>River Polygon + 75 m<br/>(p02)"] --> B["PlanetScope 3 m SR<br/>+ UDM2 Cloud Mask<br/>(p03–p04)"]
    B --> C["Preprocess:<br/>3 m UTM Grid, Alignment,<br/>Per-Scene Water Mask,<br/>Channel Consensus (p05)"]
    C --> D["Rule-Based Detection:<br/>Extra Cloud/Shadow Mask,<br/>2-Pass Local Background,<br/>Robust Z-Score (p06)"]
    D --> E["Hotspot Zones:<br/>150 m Grid, Persistence<br/>& 3x Density, Watershed<br/>Split & Ranking (p07)"]
    E --> F["Visual Audit:<br/>120 Chips & Precision<br/>(p08–p09)"]
    D --> G["AI/ML Activity Forecast:<br/>Poisson GBDT, LODO &<br/>Past-to-Future (p10)"]
    E --> G
    G --> H["Web App & Scenario:<br/>Map, Forecast, SDGs<br/>(webapp/)"]
```

---

## 1. Data & Study Area

* **Study area** ([`pipeline/p02_river_area.py`](pipeline/p02_river_area.py)): A ~22 × 22 km bounding box around Tan Chau, An Giang / Dong Thap, Vietnam (`105.08–105.28°E`, `10.72–10.92°N`), covering the Tien River down to Tan Chau town and the Hau River north of Chau Doc.
  * River water polygons are fetched from **OpenStreetMap** via the Overpass API (`natural=water` + `water=river`, `waterway=riverbank`).
  * Small ponds and canals (`< 0.5 km²`) are dropped, leaving **36.1 km²** of water.
  * The river polygon is buffered outward by **+75 m** (simplified at 25 m) to capture riverbanks and moored barges → **49.24 km²** order footprint ([`outputs/river_area.geojson`](outputs/river_area.geojson)). Clipping orders strictly to the river avoids wasting satellite quota on farmland.
* **Satellite imagery** ([`pipeline/p03_search_scenes.py`](pipeline/p03_search_scenes.py), [`pipeline/p04_order_scenes.py`](pipeline/p04_order_scenes.py)):
  * **Sensor:** PlanetScope `PSScene` (SuperDove `PSB.SD`), **3 m/pixel** spatial resolution.
  * **Product:** `analytic_sr_udm2` — 4-band **Surface Reflectance** (Blue, Green, Red, Near-Infrared, scaled ×10,000) + **UDM2** pixel-level Usable Data Mask (clear / cloud / haze / shadow).
  * **Server-side Planet Orders API v2 tools:**
    * `clip` to the 49.24 km² river AOI.
    * `harmonize` to **Sentinel-2** radiometry so scenes from different Dove/SuperDove satellites are comparable.
  * **Temporal sampling:** Searching the Nov 2025 – Apr 2026 dry season yielded **55 candidate dates** with ≥90% river coverage and ≤30% scene cloud. Within the remaining monthly Education & Research quota (~530 km²), we divided the dry season into equal time bins and selected the clearest, lowest-cost date per bin → **8 image dates (Nov 2025 – Apr 2026)** (19 scenes total, **435.6 km²** charged).
* **Auxiliary context:** Named river polygons (`Sông Tiền`, `Sông Hậu`) and known non-mining congregation landmarks (Vinh Xuong river border checkpoint and Vinh Xuong – Thuong Phuoc car ferry) from OpenStreetMap.

### Ordered Dataset Summary (v1)

| Date | Scenes (`PSB.SD`) | Charged Area (km²) | Clear Channel (after cloud check) | Total Detections | Mid-River Sightings (≥30 m from bank) |
|---|---:|---:|---:|---:|---:|
| 2025-11-15 *(ref)* | 2 | 53.8 | 99.6% | 1,082 | 389 |
| 2025-12-06 | 2 | 54.1 | 91.0% | 1,177 | 435 |
| 2025-12-28 | 4 | 56.4 | 99.0% | 1,054 | 421 |
| 2026-01-22 | 2 | 52.4 | 92.1% | 1,080 | 411 |
| 2026-02-03 | 2 | 54.8 | 97.9% | 1,039 | 361 |
| 2026-02-20 *(3 days post-Tết)* | 2 | 53.6 | 97.8% | 898 | **168** |
| 2026-03-23 | 3 | 56.0 | 77.6% | 1,091 | 499 |
| 2026-04-06 | 2 | 54.5 | 97.5% | 1,376 | 643 |
| **Total** | **19** | **435.6** | — | **8,797** | **3,327** |

---

## 2. Preprocessing: Building an Aligned River Channel Cube

Implemented in [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) (stats in [`outputs/preprocess_report.json`](outputs/preprocess_report.json)).

### 2.1 Shared Metric Grid & UDM2 Masking
* Every scene is reprojected onto one shared **3 m UTM Zone 48N (`EPSG:32648`)** raster grid (`7,293 × 7,376` pixels).
* Surface reflectance bands use **bilinear resampling**; the UDM2 clear band uses **nearest-neighbor resampling** so mask labels stay exact.
* Pixels are kept only where `UDM2 band 1 == 1` (clear), inside the river AOI, and all 4 reflectance bands are positive.

### 2.2 Sub-Pixel Co-Registration (Aligning Dates)
* **Why:** Small geolocation jitter between satellite passes shifts stationary objects by a few meters across dates.
* **Algorithm:** Select the clearest date (`2025-11-15`, 100% clear) as the geometric reference. Pick up to **6 non-overlapping `768 × 768` pixel tiles** (each ≥35% valid pixels, rich in riverbank edges) and run **masked Phase Cross-Correlation** (`skimage.registration.phase_cross_correlation`) on the **NIR band**, where land–water contrast is sharpest.
* Take the **median `(dy, dx)` shift** across tiles (rejecting anomalous estimates `> 6 px = 18 m`). Observed shifts across all dates were **0 to 1 pixel (0–3 m)**.
* Apply the shift with bilinear interpolation (`order=1`) for reflectance and nearest-neighbor (`order=0`) for masks.

### 2.3 Per-Scene Water Masking (NDWI + NIR Otsu)
Compute the **Normalized Difference Water Index**:

$$\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$$

Water absorbs NIR strongly and reflects Green, giving high NDWI and low NIR. For **each individual scene**, we compute **Otsu’s automatic bimodal threshold** (`skimage.filters.threshold_otsu`) on both NDWI and NIR, and classify a pixel as water iff:

$$\text{NDWI} > t_{\text{NDWI}}(\text{scene}) \quad \text{AND} \quad \text{NIR} < t_{\text{NIR}}(\text{scene})$$

* **Why per-scene Otsu instead of per-date?** On multi-satellite dates (such as `2025-12-28`, 4 scenes from 2 satellites), subtle radiometric offsets between sensors split the date’s NDWI histogram into two water modes; a single global Otsu threshold split *between* those two modes and discarded ~75% of the river. Running Otsu per scene completely eliminates cross-satellite seam artifacts.
* **Why require `NIR < t_NIR` as well?** Bright metal and concrete rooftops inside the 75 m riverbank buffer can share NDWI values with sediment-heavy river water, but they reflect strongly in NIR. The NIR upper bound filters them out.

### 2.4 Consensus River Channel (Mathematical Morphology)
* Compute each pixel’s water frequency across the 8 dates (`water_count / clear_count`).
* Keep pixels that are water on **≥50% of clear dates** and observed clear on **≥2 dates**.
* Apply three morphological cleanup operations:
  1. `binary_opening(disk(2))` (~6 m radius) — removes thin irrigation canals and narrow bank slivers.
  2. `remove_small_objects(min_size=20,000 px)` (~0.18 km²) — keeps only the main river branches.
  3. `remove_small_holes(area_threshold=4,000 px)` (~36,000 m²) — fills holes *inside* the channel so persistent barges or rafts do not carve permanent holes out of the river mask.
* **Result:** A clean **33.66 km²** open-river channel mask (`channel.tif`).

---

## 3. Rule-Based Vessel Detection

Implemented in [`pipeline/p06_detect.py`](pipeline/p06_detect.py) (outputs [`outputs/detections.geojson`](outputs/detections.geojson) and [`outputs/detections_per_date.json`](outputs/detections_per_date.json)).

**Physical intuition:** Open river water is spectrally smooth at a local scale, whereas a vessel (steel hull, wood deck, sand cargo, tarpaulin) disrupts the water signature: its **NDWI drops** and/or its **NIR or Red reflectance spikes** relative to surrounding water.

### 3.1 Extra Cloud & Sun-Direction Shadow Masking
Planet’s UDM2 mask misses small cumulus clouds over water. Before detecting boats, we run an extra physics-based cloud/shadow filter:
1. Compute river-wide **robust z-scores** (median/MAD) for **Blue** and **NIR** relative to mid-river water (≥30 m from bank).
2. **Cloud core:** Connected patches where **both** $z_{\text{Blue}} > 5$ and $z_{\text{NIR}} > 5$ (bright white), with area **≥600 px (`5,400 m²`)** and minor-axis width **≥15 px (`45 m`)** — large and wide enough that single boats and narrow bank strips never qualify.
3. **Haze growth:** On a 4× downsampled (12 m) grid for speed, grow the core into adjacent fainter haze ($z_{\text{Blue}} > 2.5$) within **90 m**.
4. **Shadow projection:** Read `sun_azimuth` from the Planet scene metadata and sweep the cloud footprint away from the sun (`azimuth + 180°`) from **30 m out to 1,200 m** in 30 m steps, then dilate by **60 m**. Mask out the entire cloud + shadow corridor.
   * *Impact:* On `2026-03-23`, UDM2 reported 100% clear, while this check caught clouds and shadows covering **22.4%** of the river channel.

### 3.2 Bank Distance Transform
Using an exact **Euclidean Distance Transform** (`scipy.ndimage.distance_transform_edt`) from the channel edge:
* **0–12 m (`< 4 px`):** Discarded completely (mixed land/water shoreline pixels).
* **12–30 m (`< 10 px`):** Objects are detected and saved, but tagged `at_bank = True` and excluded from v1 hotspots, because at 3 m resolution moored boats, docks, and overhanging riverbank structures look too similar. Across the 8 dates, **`5,470` of `8,797` raw detections** were excluded near the bank.
* **≥30 m:** **`3,327` mid-river sightings** used for hotspot analysis. Note that **`1,022` of these `3,327` sightings exceed `75 m` in length**, which may represent closely rafted or merged boats rather than single hulls.

### 3.3 Two-Pass Local Background Subtraction & Robust Z-Scores
* **Why local?** Sediment plumes and branch-to-branch turbidity differences mean a single river-wide water average produces false alarms. Instead, for every pixel we compute a **`51 × 51 px` (~150 m × 150 m) masked moving average** (`scipy.ndimage.uniform_filter`) for **NDWI**, **NIR**, and **Red**.
* Compute the local residual $r = \text{band} - \text{local\_mean}$ and standardize it using a **robust z-score** calibrated on clean mid-channel pixels (≥30 m from bank, up to 400k sampled):

$$z = \frac{r - \text{median}(r)}{1.4826 \cdot \text{MAD}(r)}$$

where $\text{MAD}(r) = \text{median}(|r - \text{median}(r)|)$ and `1.4826` scales MAD to match Gaussian standard deviation while remaining immune to outliers.

* **Why two passes?** In dense anchorages, dozens of bright barges sit close together and pull the 150 m moving average *up*. On a single pass, normal open water sitting between bright barges looks abnormally dark/different, creating halos of false detections.
  * **Pass 1:** Flag any unusual pixels ($z_{\text{NDWI}} < -3$ or $|z_{\text{NIR}}| > 3$ or $|z_{\text{Red}}| > 3$), dilate by `disk(2)` (6 m), and exclude them to construct a `water_only` background mask.
  * **Pass 2:** Recompute the 150 m masked moving average using *only* `water_only` pixels, then recompute the robust z-scores.
  * *Impact:* Raised visual detection precision from **~65% to 86–88%**.

### 3.4 One-Sided Thresholding, Morphology & Shape Filters
* **Anomaly criterion (one-sided on brightness):**

$$z_{\text{NDWI}} < -6.0 \quad \text{OR} \quad z_{\text{NIR}} > +6.0 \quad \text{OR} \quad z_{\text{Red}} > +6.0$$

  Dark-only anomalies are deliberately ignored because at 3 m resolution they are predominantly residual cloud shadows and river current lines.
* Apply a **`2 × 2` `binary_closing`** to bridge 1-pixel splits across boat hulls.
* Extract 8-connected components (`skimage.measure.label(connectivity=2)`) and measure shape properties (`regionprops`), keeping objects satisfying:
  * **Area:** `10` to `2,500 px` (**90 m² to 22,500 m²**) — removes sub-boat glint/haze specks while keeping large rafted barge/dredger groups.
  * **Width (minor axis):** `≤ 80 m` — rejects wide sandbars and islets.
  * **Centroid:** must fall on a valid clear pixel.
* Each detection stores its UTM and WGS84 coordinates, area, length (major axis), width (minor axis), elongation, median NIR z-score, and `at_bank` flag.

---

## 4. Hotspot Detection & Ranking

Implemented in [`pipeline/p07_hotspots.py`](pipeline/p07_hotspots.py) (outputs [`outputs/hotspots.geojson`](outputs/hotspots.geojson), [`outputs/hotspots.csv`](outputs/hotspots.csv), and [`webapp/data/data.js`](webapp/data/data.js)).

**Why a grid + density rule instead of point clustering (e.g., DBSCAN)?**
1. In busy anchorages boats sit every 30–50 m, so distance-based point clustering chains an entire 2 km stretch into a single blob.
2. Busy shipping lanes have continuous passing traffic and appear "persistent" even though vessels are not congregating there.

### 4.1 Cloud-Aware 150 m Spatial Grid
* Divide the river channel into **`150 m × 150 m` (`50 × 50 px`) grid cells**.
* A cell is eligible (`cell_ok`) if **≥30%** of its area is river channel.
* On a given date, an eligible cell counts as **clear** only if **≥50%** of its channel pixels survived the extra cloud check — ensuring cloudy days never unfairly reduce a cell’s persistence score.
* Count mid-river detections (`at_bank == False`) per cell per clear date.

### 4.2 Cell-Level Hotspot Criteria
Compute the river-wide **background sighting density** $\bar{b}_{\text{bg}}$ (mean mid-river sightings per eligible cell per clear date across the whole channel; **0.254 sightings/cell/date** in v1). A cell qualifies as a **hotspot cell** iff **all three** hold:

1. **Minimum visits:** detections seen on **≥ 3 dates** (`n_seen >= 3`)
2. **Persistence:** detections seen on **≥ 60%** of clear dates (`n_seen / n_clear >= 0.60`)
3. **Excess density:** average sightings per clear date **≥ 3× background** (`mean_per_clear >= 3.0 * 0.254 ≈ 0.762 sightings/cell/date`) — filters out normal transit lanes.

### 4.3 Marker-Controlled Watershed Segmentation
To split long chains of contiguous hotspot cells into distinct clusters:
1. Label 8-connected hotspot cell blobs (`scipy.ndimage.label` with a `3 × 3` neighborhood).
2. Smooth the cell density field inside hotspot cells with a **Gaussian filter (`σ = 1.0` cell = 150 m)**.
3. Find local density peaks separated by at least **3 cells (~450 m)** (`skimage.feature.peak_local_max`), guaranteeing at least one peak per blob.
4. Run **marker-controlled Watershed segmentation** (`skimage.segmentation.watershed`) on the inverted smoothed density (`-sm`) using those peaks as markers. Each watershed basin becomes one hotspot zone.

### 4.4 Ranking Score & Contextual Confounder Flags
Each zone is ranked by:

$$\text{score} = \text{persistence} \times \Bigl(1 + \ln\bigl(\max(\bar{b}_{\text{zone}}, 1)\bigr)\Bigr)$$

where $\bar{b}_{\text{zone}}$ is the zone’s mean mid-river sightings per clear date (logarithmic scaling rewards busy zones without letting sheer area swamp persistence).

Two diagnostic flags are automatically attached:
* **Possible fixed structure** (pontoons, piers, fish cages): flagged when `cells ≤ 2`, `persistence ≥ 0.99`, `n_seen ≥ 4`, `max_boats ≤ 2`, mean position spread **`< 9 m`** (`2 × pixel_m + 3 m`), and area coefficient of variation **`CV < 0.25`**.
* **Nearby landmarks** (Haversine distance): notes added if within **3.5 km** of the **Vinh Xuong border checkpoint** or **800 m** of the **Vinh Xuong – Thuong Phuoc car ferry**.

**v1 Result:** **13 ranked hotspot zones** (12 on the Tien River, 1 in a side channel). The top 3 zones (**`H01`–`H03`**) span `0.787–1.147 km²` each with **39.1–57.4 sightings/date** on **100% of clear dates** (~4.4–4.6× river background) and hold **84% of all hotspot sightings** (`1,096` of `1,309` clear-date hotspot cell counts; `1,315` total hotspot-tagged detections including 6 in cells zeroed out for cloud cover in `p07_hotspots.py`) near the Vinh Xuong border checkpoint.

---

## 5. AI/ML Activity Forecast (`p10_ml_forecast.py`)

Implemented in [`pipeline/p10_ml_forecast.py`](pipeline/p10_ml_forecast.py) (outputs [`outputs/ml_forecast.json`](outputs/ml_forecast.json) and patches [`webapp/data/data.js`](webapp/data/data.js)). It operates exclusively on published derived files in `outputs/` — no Planet imagery is needed. Because `p07_hotspots.py` rewrites `webapp/data/data.js`, **`p10_ml_forecast.py` must be run after any `p07_hotspots.py` run** (and after `p09_accuracy.py`).

### 5.1 Problem, Model & Spatial Scope
* **Target:** `mid-river detections per 150 m cell per date` (non-negative count data).
* **Model:** Regularized Poisson gradient-boosted trees:
  ```python
  HistGradientBoostingRegressor(
      loss="poisson",
      max_iter=120,
      learning_rate=0.05,
      max_leaf_nodes=8,
      min_samples_leaf=60,
      l2_regularization=5,
      random_state=0,
  )
  ```
  Predictions are floored at `0.02` before Poisson deviance scoring so deviance stays finite. A final model fit on all 7 dates produces the typical expected count per cell, and the **262 cells** with expected count **≥ 0.5** are exported to the web map's AI forecast layer.
* **Eligible grid cells:** **1,817** river cells on the same 150 m UTM grid as `p07_hotspots.py` (keeping cells with **≥ 30%** river share).
* **Dates used (7):** `2025-11-15`, `2025-12-06`, `2025-12-28`, `2026-01-22`, `2026-02-03`, `2026-02-20`, `2026-04-06`.
* **Date excluded (1):** `2026-03-23` — *"77.6% clear due to cloud cover; per-cell cloud mask is not published in the repo"*. Including it without a per-cell cloud mask would treat clouded river cells as false zeros.

### 5.2 Features (10 Total, Verbatim)
Every cell is described by 8 historical detection features computed strictly from allowed dates, plus 2 static river-geometry features (verbatim from [`outputs/ml_forecast.json`](outputs/ml_forecast.json)):

1. `Mean mid-river detections per date (other dates)`
2. `Share of other dates with at least one mid-river detection`
3. `Mean mid-river detections, smoothed over about 150 m`
4. `Mean mid-river detections, smoothed over about 375 m`
5. `Share of other dates with a detection, smoothed over about 150 m`
6. `Mean at-bank detections per date (other dates)`
7. `Mean at-bank detections, smoothed over about 225 m`
8. `Mean mid-river detections longer than 40 m (other dates)`
9. `Share of the cell that is river`
10. `Distance from the cell centre to the riverbank`

### 5.3 Anti-Circularity & Zero-Leakage Protocol
* **No hotspot or landmark inputs:** Hotspot IDs, zone polygons, ranks, scores, and border-checkpoint distances are **never used as inputs**.
* **Inner leave-one-out training rows:** When learning from a set of `known` dates, each training row for date $s \in \text{known}$ computes its history features strictly from `known \ {s}` — never from date $s$ itself and never from the held-out test date.
* **Two held-out temporal evaluations:**
  1. **Leave-One-Date-Out (`lodo`, 7 dates):** Hold out each date in turn, train on the other 6 dates, and score on the held-out date.
  2. **Strict Past→Future (`forward`, last 4 dates):** Forecast each of the last 4 dates (`2026-01-22`, `2026-02-03`, `2026-02-20`, `2026-04-06`) using only strictly earlier dates.
* **Spatial block bootstrap (95% CIs):** Because nearby 150 m river cells are spatially correlated, 95% confidence intervals on Poisson deviance gains are computed by resampling **10×10-cell (`1.5 km × 1.5 km`) river blocks** across **2,000 bootstrap replicates** (`random_state = 0`).
* **Simple baselines:** Every split compares the model against the cell's own historical mean (`own_mean`), the ~150 m Gaussian-smoothed neighbourhood mean (`neighbour_mean`), and a constant river-wide mean (`river_mean`).
* **Scope of zero-leakage:** Strict date isolation holds across all forecast features, training rows, and baselines; however, the upstream consensus river channel mask that determines `at_bank` was built across all 8 dates (Section 2.4), so the input sightings themselves share that cross-date preprocessing.

### 5.4 Held-Out Metrics (Exact, from `outputs/ml_forecast.json`)

| Metric | Leave-One-Date-Out (7 dates) | Past→Future (last 4 dates) |
|---|---:|---:|
| **Poisson deviance — Model** | **0.560** | **0.594** |
| Poisson deviance — Neighbourhood mean | 0.581 | 0.619 |
| Poisson deviance — Own-cell mean | 0.641 | 0.713 |
| Poisson deviance — River mean | 0.812 | 0.809 |
| **Deviance gain vs own-cell mean (95% CI)** | **12.6%** (9.8% to 15.2%) | **16.6%** (14.6% to 18.4%) |
| **Deviance gain vs neighbourhood mean (95% CI)** | **3.5%** (1.8% to 5.4%) | **4.0%** (2.6% to 5.5%) |
| **Dates beating neighbourhood mean** | **7 / 7** | **4 / 4** |
| **Average precision — Model** *(presence > 0)* | **0.542** | **0.495** |
| Average precision — Neighbourhood mean | 0.535 | 0.482 |
| Average precision — Own-cell mean | 0.484 | 0.416 |
| Average precision — Base rate | 0.172 | 0.167 |
| **Top-100 cell capture — Model** | **25.0%** (`0.250`) | **23.1%** (`0.231`) |
| Top-100 cell capture — Own-cell mean | 25.6% (`0.256`) | 22.7% (`0.227`) |
| Top-100 cell capture — Neighbourhood mean | 24.5% (`0.245`) | 22.4% (`0.224`) |

### 5.5 Held-Out Seen vs Expected & Flagged Hotspot-Dates

Whole-river held-out counts across the 1,817 eligible cells (`per_date` in [`outputs/ml_forecast.json`](outputs/ml_forecast.json); totals are slightly below Section 1's full-channel totals because sightings in marginal cells with `< 30%` river share fall outside the 1,817-cell grid):

| Date | Observed (1,817 cells) | Expected (LODO model) | Note |
|---|---:|---:|---|
| 2025-11-15 | 383 | 409.7 | |
| 2025-12-06 | 431 | 403.1 | |
| 2025-12-28 | 416 | 403.1 | |
| 2026-01-22 | 406 | 401.5 | |
| 2026-02-03 | 354 | 414.9 | |
| 2026-02-20 | **163** | **433.3** | 3 days post-Tết whole-river drop |
| 2026-04-06 | **634** | **364.8** | Late-dry-season surge |

Summing cell-level LODO predictions inside each hotspot polygon gives a held-out **seen vs expected** check per hotspot date. A hotspot-date receives a **rule-of-thumb flag** (not a statistical test) only when `expected ≥ 5` and the date was clear: `quiet` if `observed < 0.5 × expected`, or `busy` if `observed > 2 × expected`. Exactly **5 hotspot-dates** are flagged across all 13 zones × 7 dates:

| Hotspot | Date | Seen | Expected (LODO) | Flag | Context |
|---|---|---:|---:|---|---|
| **H01** | 2026-02-20 | **9** | **56.0** | `quiet` | 3 days after Tết |
| **H02** | 2026-02-20 | **4** | **39.0** | `quiet` | 3 days after Tết |
| **H03** | 2026-02-20 | **15** | **38.2** | `quiet` | 3 days after Tết |
| **H05** | 2025-12-06 | **13** | **5.1** | `busy` | Unusually active date |
| **H05** | 2026-02-03 | **3** | **6.1** | `quiet` | Lower than typical |

Across all 13 hotspots over the 7 clear test dates, `1,142` sightings were seen against `988` expected (see limitation 4 below).

### 5.6 Honest Weaknesses of the Forecast (from `outputs/ml_forecast.json`)
1. **Small gain over a simple neighbourhood average:** `3.5%` (95% interval `1.8` to `5.4%`). Most of the skill comes from boats returning to the same places, which a simple average already captures.
2. **No better at picking the busiest places:** its top 100 cells held `25.0%` of detections, against `25.6%` for the cell's own average.
3. **Cannot foresee whole-river swings:** around Tết on `2026-02-20`, `163` seen against `433.3` expected; on `2026-04-06`, `634` seen against `364.8` expected.
4. **Tends to run low at the hotspots:** `1,142` sightings seen there over the test dates against `988` expected, because hotspots were picked for being busy on these same dates.
5. **Predicts detector output, not mining:** it predicts what the rule-based detector reports, not verified boats and not sand mining.
6. **Rule-of-thumb flags:** quiet and busy flags (`< 0.5×` or `> 2×` expected, only when at least `5` are expected) are a screening rule of thumb, not a statistical test.
7. **Single dry season:** only 7 dates from one dry season were used; the bootstrap intervals cover differences between parts of the river, not between dates or years.
8. **Unmasked clouds on included dates:** clouded cells on the 7 dates used count as zero detections because the per-cell cloud mask is not published in the repo.
9. **Sensitivity to the `0.02` prediction floor:** Because the baselines frequently predict exactly `0` in quiet cells, the percentage Poisson deviance gain depends on the prediction floor (`0.02` published). Across sensitivity floors from `0.005` to `0.1`, the model still beats both baselines at every floor, but the LODO gain shifts from `22.7%` vs own-cell / `4.9%` vs neighbourhood (at `0.005`) to `12.6%` / `3.5%` (at `0.02`), `7.3%` / `2.0%` (at `0.05`), and `5.6%` / `1.2%` (at `0.1`).

### 5.7 Rejected Approaches (Documented Transparently)
* **Supervised boat / not-boat classifier on the 120 reviewed chips (rejected):** We tested training a classifier on the reviewed chips to filter detector false positives, but only **10 consensus "not boat" chips** existed across both AI reviewers. With so few negative examples, cross-validated **AUC was only `0.59–0.69`** and the **Brier score was no better than predicting the base rate**, so we rejected it rather than shipping a noisy filter.
* **Scraping Esri World Imagery tiles (rejected):** Rejected on **licensing** grounds. Esri World Imagery is used strictly as a visual map background in the browser, never scraped or processed as analysis or training data.

---

## 6. Validation & Limitations

Implemented in [`pipeline/p08_review_chips.py`](pipeline/p08_review_chips.py), [`pipeline/p08b_agy_review.py`](pipeline/p08b_agy_review.py), and [`pipeline/p09_accuracy.py`](pipeline/p09_accuracy.py) (results in [`outputs/review_results.json`](outputs/review_results.json)).

### Visual Precision Audit (120 Random Mid-River Chips)

> Two AI reviewers checked 120 detections. Leaving out unclear ones, 86–88% were boats. No person has checked them yet, and missed boats were not measured.

| Reviewer | Overall Precision | Inside Hotspots | Outside Hotspots | Unclear Chips |
|---|---:|---:|---:|---:|
| Claude | **88.0%** (88 / 100) | **96.2%** (50 / 52) | **79.2%** (38 / 48) | 20 / 120 |
| Gemini | **86.0%** (92 / 107) | **92.7%** (51 / 55) | **78.8%** (41 / 52) | 13 / 120 |

* **Inter-reviewer agreement:** **99.0%** (agreed on 96 of 97 chips both models could decide).
* **Sampling share note:** The 120 chips were sampled **50/50** (60 inside hotspots, 60 outside), whereas hotspots contain **~40%** (`39.5%`, `1,315 / 3,327`) of all mid-river sightings. Because precision is higher inside hotspots than outside, the unstratified overall precision across all 3,327 sightings would be slightly lower than the 50/50 sample average.
* **Behavioral sanity check:** On `2026-02-20` (three days after Tết / Lunar New Year), mid-river sightings drop sharply to **168** compared to **361–643** on every other date.

### Key Limitations
1. **Precision only, no recall measured:** Visual chip review measures how often a detection is truly a boat; missed boats (small, dark, or low-contrast vessels) were not measured.
2. **Human verification pending:** Both chip reviewers so far are AI vision models; a check by a team member is still planned (see [`TASK_TRACKER.md`](TASK_TRACKER.md), step `P14b`).
3. **Boat gatherings ≠ proof of sand mining:** Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining. Optical 3 m imagery cannot see underwater dredging pipes or confirm cargo type. **`H01–H03` hold 84% of all hotspot sightings**, and **8 of the 13 hotspots** (including the top 7) lie within 3.5 km of the **Vinh Xuong river border checkpoint**, where cargo barges may queue for border clearance.
4. **Merged detections & bank exclusions:** `1,022` of `3,327` mid-river sightings exceed `75 m` in length (possibly merged or rafted boats rather than single vessels), and `5,470` of `8,797` raw detections fell within 30 m of the riverbank (`at_bank = True`) and were excluded from hotspots to avoid shoreline false positives.
5. **Coverage & latency:** v1 covers **8 image dates (Nov 2025 – Apr 2026)** (quota-limited from 55 clear archive dates), and Planet imagery lags by ~30 days (not a real-time alert system).

---

## 7. Scenario Page & UN SDG Framing (`webapp/scenario.html`)

The companion page [`webapp/scenario.html`](webapp/scenario.html) lets users explore an explicitly **assumed** sand-extraction scenario for any detected mid-river sighting without leaving the derived dataset (`webapp/data/data.js`, no Planet imagery):

* **Deep-linking & hotspot context:** Users can jump directly from a hotspot's detail panel (`Try a what-if scenario here`) into `scenario.html` with hotspot outlines displayed for orientation, and click `Back to hotspot map` to return directly to `#Hxx`.
* **Realistic presets & geometry:** Three presets (**`1 boat, 1 day`**, **`5 boats, 1 month`**, **`3 boats, 3 months`**) keep simulated pit depth under 10 m for typical barge lengths. Per-boat loads scale from Hackney et al. (2021) (`2,100 m³` hold for a `60 m` boat, loose/wet sand factor `0.5` [range `0.35–0.65`], `1.6 t/m³`, cubic length scaling assumption) and spread into a paraboloid riverbed bowl capped at a `30°` angle of repose.
* **Neutral comparison index:** Outputs a neutral, uncalibrated **`Comparison index`** (`deepest point ÷ distance from pit edge to bank`, floored at 25 m: **Lower** `< 0.02`, **Middle** `0.02–0.10`, **Higher** `≥ 0.10`). These thresholds are uncalibrated and are strictly for comparing scenarios against one another, not a bank-collapse forecast.
* **Shared UN SDG framing** (consistent across the main map's **SDGs** tab in [`webapp/index.html`](webapp/index.html) and [`webapp/scenario.html`](webapp/scenario.html)):
  * **12.2 (Natural resources):** Sand is a finite resource; the map suggests where to check its use.
  * **6.6 (Water ecosystems):** Repeated activity marks riverbed areas worth surveying.
  * **11.5 (Disaster losses):** Bank collapse threatens homes; the map can help prioritise bank inspections.
  * **Caveat:** *We support these targets with screening information. We do not measure SDG indicators.*

---

## Algorithm Quick Reference

| Stage | Core Algorithms / Math | Implementation |
|---|---|---|
| Study Area (`P02`) | Overpass OSM query, polygonization, +75 m UTM buffer | [`pipeline/p02_river_area.py`](pipeline/p02_river_area.py) |
| Co-Registration (`P07`) | Masked Phase Cross-Correlation on 6 `768×768` NIR tiles (median shift) | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| Water Mask (`P08`) | Per-scene Otsu thresholding on NDWI and NIR | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| River Channel | Temporal consensus (≥50% clear dates) + opening, small-object & hole fill | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| Cloud & Shadow Check | Dual-band (Blue & NIR) robust z-score seed + anti-solar azimuth sweep (1.2 km) | [`pipeline/p06_detect.py`](pipeline/p06_detect.py) |
| Rule-Based Detection (`P09–10`) | Euclidean bank distance transform + two-pass `51×51` masked moving average + MAD robust z-score + 8-connected `regionprops` | [`pipeline/p06_detect.py`](pipeline/p06_detect.py) |
| Hotspot Zones (`P11–12`) | Cloud-aware 150 m grid (≥3 dates, ≥60% persistence, ≥3× density) + Gaussian smoothing (`σ=1`) + local-max marker-controlled Watershed | [`pipeline/p07_hotspots.py`](pipeline/p07_hotspots.py) |
| Accuracy Audit (`P13–14`) | Stratified 50/50 chip export (120 chips) + dual independent AI labelling + precision & agreement | [`pipeline/p08_review_chips.py`](pipeline/p08_review_chips.py), [`pipeline/p09_accuracy.py`](pipeline/p09_accuracy.py) |
| AI/ML Activity Forecast (`P19`) | `HistGradientBoostingRegressor(loss="poisson")` on 10 spatial-history & geometry features (1,817 cells, 7 clear dates) + leak-free LODO & past→future evaluation + 10×10-cell (×2,000) spatial block bootstrap | [`pipeline/p10_ml_forecast.py`](pipeline/p10_ml_forecast.py) |
