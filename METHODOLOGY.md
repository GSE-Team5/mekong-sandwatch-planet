# Technical Methodology — Mekong Sand Watch

A plain-language technical guide to the data, preprocessing, vessel detection, hotspot clustering, and validation pipeline behind **Mekong Sand Watch** (Tan Chau, Vietnam).

---

## Overview

We deliberately **do not use a black-box deep learning detector**. In 3-meter multispectral satellite imagery over a wide river, vessels are physically distinct spectral anomalies on top of a locally smooth water surface. Every step in [`pipeline/`](pipeline/) is an interpretable, physics- and statistics-driven remote sensing algorithm:

```mermaid
flowchart LR
    A["OpenStreetMap<br/>River Polygon + 75 m<br/>(p02)"] --> B["PlanetScope 3 m SR<br/>+ UDM2 Cloud Mask<br/>(p03–p04)"]
    B --> C["Preprocess:<br/>3 m UTM Grid, Alignment,<br/>Per-Scene Water Mask,<br/>Channel Consensus (p05)"]
    C --> D["Vessel Detection:<br/>Extra Cloud/Shadow Mask,<br/>2-Pass Local Background,<br/>Robust Z-Score (p06)"]
    D --> E["Hotspot Zones:<br/>150 m Grid, Persistence<br/>& 3x Density, Watershed<br/>Split & Ranking (p07)"]
    E --> F["Visual Audit<br/>120 Chips & Precision<br/>(p08–p09)"]
```

---

## 1. Data & Study Area

* **Study area** ([`pipeline/p02_river_area.py`](pipeline/p02_river_area.py)): A ~22 × 22 km bounding box around Tan Chau, An Giang / Dong Thap, Vietnam (`105.08–105.28°E`, `10.72–10.92°N`), covering the Tien River down to Tan Chau town and the Hau River north of Chau Doc.
  * River water polygons are fetched from **OpenStreetMap** via the Overpass API (`natural=water` + `water=river`, `waterway=riverbank`).
  * Small ponds and canals (`< 0.5 km²`) are dropped, leaving **36.1 km²** of water.
  * The river polygon is buffered outward by **+75 m** (simplified at 25 m) to capture riverbanks and moored barges → **49.24 km²** order footprint (`outputs/river_area.geojson`). Clipping orders strictly to the river avoids wasting satellite quota on farmland.
* **Satellite imagery** ([`pipeline/p03_search_scenes.py`](pipeline/p03_search_scenes.py), [`pipeline/p04_order_scenes.py`](pipeline/p04_order_scenes.py)):
  * **Sensor:** PlanetScope `PSScene` (SuperDove `PSB.SD`), **3 m/pixel** spatial resolution.
  * **Product:** `analytic_sr_udm2` — 4-band **Surface Reflectance** (Blue, Green, Red, Near-Infrared, scaled ×10,000) + **UDM2** pixel-level Usable Data Mask (clear / cloud / haze / shadow).
  * **Server-side Planet Orders API v2 tools:**
    * `clip` to the 49.24 km² river AOI.
    * `harmonize` to **Sentinel-2** radiometry so scenes from different Dove/SuperDove satellites are comparable.
  * **Temporal sampling:** Searching the Nov 2025 – Apr 2026 dry season yielded **55 candidate dates** with ≥90% river coverage and ≤30% scene cloud. Within the remaining monthly Education & Research quota (~530 km²), we divided the dry season into equal time bins and selected the clearest, lowest-cost date per bin → **8 dates** (19 scenes total, **435.6 km²** charged).
* **Auxiliary context:** Named river polygons (`Sông Tiền`, `Sông Hậu`) and known non-mining congregation landmarks (Vinh Xuong river border checkpoint and Vinh Xuong – Thuong Phuoc car ferry) from OpenStreetMap.

### Ordered Dataset Summary (v1)

| Date | Scenes (`PSB.SD`) | Charged Area (km²) | Clear Channel (after cloud check) | Total Objects | Mid-River Boats (≥30 m from bank) |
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

## 3. Vessel Detection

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
* **12–30 m (`< 10 px`):** Objects are detected and saved, but tagged `at_bank = True` and excluded from v1 hotspots, because at 3 m resolution moored boats, docks, and overhanging riverbank structures look too similar.
* **≥30 m:** Mid-river detections used for hotspot analysis.

### 3.3 Two-Pass Local Background Subtraction & Robust Z-Scores
* **Why local?** Sediment plumes and branch-to-branch turbidity differences mean a single river-wide water average produces false alarms. Instead, for every pixel we compute a **`51 × 51 px` (~150 m × 150 m) masked moving average** (`scipy.ndimage.uniform_filter`) for **NDWI**, **NIR**, and **Red**.
* Compute the local residual $r = \text{band} - \text{local\_mean}$ and standardize it using a **robust z-score** calibrated on clean mid-channel pixels (≥30 m from bank, up to 400k sampled):

$$z = \frac{r - \text{median}(r)}{1.4826 \cdot \text{MAD}(r)}$$

where $\text{MAD}(r) = \text{median}(|r - \text{median}(r)|)$ and `1.4826` scales MAD to match Gaussian standard deviation while remaining immune to outliers.

* **Why two passes?** In dense anchorages, dozens of bright barges sit close together and pull the 150 m moving average *up*. On a single pass, normal open water sitting between bright barges looks abnormally dark/different, creating halos of false detections.
  * **Pass 1:** Flag any unusual pixels ($z_{\text{NDWI}} < -3$ or $|z_{\text{NIR}}| > 3$ or $|z_{\text{Red}}| > 3$), dilate by `disk(2)` (6 m), and exclude them to construct a `water_only` background mask.
  * **Pass 2:** Recompute the 150 m masked moving average using *only* `water_only` pixels, then recompute the robust z-scores.
  * *Impact:* Raised visual detection precision from **~65% to ~88%**.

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
Compute the river-wide **background boat density** $\bar{b}_{\text{bg}}$ (mean mid-river boats per eligible cell per clear date across the whole channel; **0.254 boats/cell/date** in v1). A cell qualifies as a **hotspot cell** iff **all three** hold:

1. **Minimum visits:** boats detected on **≥ 3 dates** (`n_seen >= 3`)
2. **Persistence:** boats detected on **≥ 60%** of clear dates (`n_seen / n_clear >= 0.60`)
3. **Excess density:** average boats per clear date **≥ 3× background** (`mean_per_clear >= 3.0 * 0.254 ≈ 0.762 boats/cell/date`) — filters out normal transit lanes.

### 4.3 Marker-Controlled Watershed Segmentation
To split long chains of contiguous hotspot cells into distinct clusters:
1. Label 8-connected hotspot cell blobs (`scipy.ndimage.label` with a `3 × 3` neighborhood).
2. Smooth the cell density field inside hotspot cells with a **Gaussian filter (`σ = 1.0` cell = 150 m)**.
3. Find local density peaks separated by at least **3 cells (~450 m)** (`skimage.feature.peak_local_max`), guaranteeing at least one peak per blob.
4. Run **marker-controlled Watershed segmentation** (`skimage.segmentation.watershed`) on the inverted smoothed density (`-sm`) using those peaks as markers. Each watershed basin becomes one hotspot zone.

### 4.4 Ranking Score & Contextual Confounder Flags
Each zone is ranked by:

$$\text{score} = \text{persistence} \times \Bigl(1 + \ln\bigl(\max(\bar{b}_{\text{zone}}, 1)\bigr)\Bigr)$$

where $\bar{b}_{\text{zone}}$ is the zone’s mean mid-river boats per clear date (logarithmic scaling rewards busy zones without letting sheer area swamp persistence).

Two diagnostic flags are automatically attached:
* **Possible fixed structure** (pontoons, piers, fish cages): flagged when `cells ≤ 2`, `persistence ≥ 0.99`, `n_seen ≥ 4`, `max_boats ≤ 2`, mean position spread **`< 9 m`** (`2 × pixel_m + 3 m`), and area coefficient of variation **`CV < 0.25`**.
* **Nearby landmarks** (Haversine distance): notes added if within **3.5 km** of the **Vinh Xuong border checkpoint** or **800 m** of the **Vinh Xuong – Thuong Phuoc car ferry**.

**v1 Result:** **13 ranked hotspot zones** (12 on the Tien River, 1 in a side channel). The top 3 zones (`H01`–`H03`) span `0.79–1.15 km²` each with **39–57 boats/date** on **100% of clear dates** (~4.4–4.6× river background).

---

## 5. Validation & Limitations

Implemented in [`pipeline/p08_review_chips.py`](pipeline/p08_review_chips.py), [`pipeline/p08b_agy_review.py`](pipeline/p08b_agy_review.py), and [`pipeline/p09_accuracy.py`](pipeline/p09_accuracy.py) (results in [`outputs/review_results.json`](outputs/review_results.json)).

### Visual Precision Audit (120 Random Mid-River Chips)

| Reviewer | Overall Precision | Inside Hotspots | Outside Hotspots | Unclear Chips |
|---|---:|---:|---:|---:|
| Claude | **88.0%** (88 / 100) | **96.2%** (50 / 52) | **79.2%** (38 / 48) | 20 / 120 |
| Gemini | **86.0%** (92 / 107) | **92.7%** (51 / 55) | **78.8%** (41 / 52) | 13 / 120 |

* **Inter-reviewer agreement:** **99.0%** (agreed on 96 of 97 chips both models could decide).
* **Behavioral sanity check:** On `2026-02-20` (three days after Tết / Lunar New Year), mid-river detections drop sharply to **168 boats** compared to **361–643** on every other date.

### Key Limitations
1. **Precision only, not recall:** Visual chip review measures how often a detection is truly a boat, not how many small or low-contrast boats were missed.
2. **Human verification pending:** Both chip reviewers so far are AI vision models; a team member check is still planned (see [`TASK_TRACKER.md`](TASK_TRACKER.md), step `P14b`).
3. **Boat gatherings ≠ proof of sand mining:** Optical 3 m imagery cannot see underwater dredging pipes or confirm cargo type. **8 of the 13 hotspots** (including the top 7) lie within 3.5 km of the Vinh Xuong river border checkpoint, where cargo barges may queue for border clearance.
4. **Coverage, latency, and bank exclusion:** v1 uses 8 dry-season dates (quota-limited from 55 clear archive dates), Planet imagery lags by ~30 days (not a live alert system), and objects within 30 m of the riverbank are excluded from hotspots to avoid shoreline false positives.

---

## Algorithm Quick Reference

| Stage | Core Algorithms / Math | Implementation |
|---|---|---|
| Study Area (`P02`) | Overpass OSM query, polygonization, +75 m UTM buffer | [`pipeline/p02_river_area.py`](pipeline/p02_river_area.py) |
| Co-Registration (`P07`) | Masked Phase Cross-Correlation on 6 `768×768` NIR tiles (median shift) | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| Water Mask (`P08`) | Per-scene Otsu thresholding on NDWI and NIR | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| River Channel | Temporal consensus (≥50% clear dates) + opening, small-object & hole fill | [`pipeline/p05_preprocess.py`](pipeline/p05_preprocess.py) |
| Cloud & Shadow Check | Dual-band (Blue & NIR) robust z-score seed + anti-solar azimuth sweep (1.2 km) | [`pipeline/p06_detect.py`](pipeline/p06_detect.py) |
| Vessel Detection (`P09–10`) | Euclidean bank distance transform + two-pass `51×51` masked moving average + MAD robust z-score + 8-connected `regionprops` | [`pipeline/p06_detect.py`](pipeline/p06_detect.py) |
| Hotspot Zones (`P11–12`) | Cloud-aware 150 m grid (≥3 dates, ≥60% persistence, ≥3× density) + Gaussian smoothing (`σ=1`) + local-max marker-controlled Watershed | [`pipeline/p07_hotspots.py`](pipeline/p07_hotspots.py) |
| Accuracy Audit (`P13–14`) | Stratified chip export + dual independent AI labelling + precision & agreement | [`pipeline/p08_review_chips.py`](pipeline/p08_review_chips.py), [`pipeline/p09_accuracy.py`](pipeline/p09_accuracy.py) |
