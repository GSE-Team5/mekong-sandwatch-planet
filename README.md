# Mekong Sand Watch – PlanetScope boat hotspots (Tan Chau)

**Where boats keep gathering on the Mekong around Tan Chau, and where sand-mining checks could start.**

A public web map of places on the Mekong around Tan Chau, Vietnam (Tien River down to Tan Chau town, and the Hau River north of Chau Doc) built from 3 m PlanetScope satellite imagery across **8 image dates (Nov 2025 – Apr 2026)**.

> **Important caveat:** Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining.

**What it is:** a screening map showing where mid-river boat sightings keep returning, ranked with supporting evidence, plus a leak-free ML activity forecast and a hypothetical what-if scenario explorer.
**What it is not:** proof of sand mining, a measured sand-volume estimate, a count of individual boats, or a real-time alert system (Planet images reach us about 30 days after capture).

Global Software Engineering 2026, Team B. This is a clean rebuild (2026/12/10). The earlier Sentinel-1 prototype is not used.

## Course requirements

| Requirement | How this project addresses it | Evidence in this repo |
|---|---|---|
| **Topic** | Screens persistent mid-river boat congregations on the Mekong around Tan Chau across 8 dry-season image dates (Nov 2025 – Apr 2026), with border-checkpoint/ferry caveats and a hypothetical what-if extraction scenario tool. | [webapp/index.html](webapp/index.html), [webapp/scenario.html](webapp/scenario.html), [METHODOLOGY.md](METHODOLOGY.md) |
| **AI / ML** | Pairs an interpretable rule-based detector (`p06_detect.py`) with a separate, leak-free Poisson gradient-boosted tree model (`HistGradientBoostingRegressor`) that forecasts expected mid-river detections per 150 m cell on unseen dates (12.6% lower Poisson deviance than own-cell mean and 3.5% lower than neighbourhood mean across 7-date LODO at the 0.02 prediction floor; 16.6% and 4.0% on 4-date past-to-future; beats the neighbourhood mean on 7/7 and 4/4 dates and across all tested floors 0.005–0.1). | [pipeline/p10_ml_forecast.py](pipeline/p10_ml_forecast.py), [outputs/ml_forecast.json](outputs/ml_forecast.json), [METHODOLOGY.md](METHODOLOGY.md) |
| **UN SDGs** | Aligns screening outputs to three specific targets — **12.2** (Natural resources), **6.6** (Water ecosystems), and **11.5** (Disaster losses) — in both the main map's SDGs tab and the scenario page, with an explicit non-measurement caveat. | [webapp/index.html](webapp/index.html), [webapp/scenario.html](webapp/scenario.html), [METHODOLOGY.md](METHODOLOGY.md) |

## UN SDGs

- **12.2 (Natural resources):** Sand is a finite resource; the map suggests where to check its use.
- **6.6 (Water ecosystems):** Repeated activity marks riverbed areas worth surveying.
- **11.5 (Disaster losses):** Bank collapse threatens homes; the map can help prioritise bank inspections.

We support these targets with screening information. We do not measure SDG indicators.

## Open the web app

Published site (rebuilt from `webapp/` by [`.github/workflows/pages.yml`](.github/workflows/pages.yml) on every push to `main`):

- **Hotspot map:** https://gse-team5.github.io/mekong-sandwatch-planet/
  - **Map, Data, Method & limits, and SDGs tabs**, monitoring-period and river-branch filters, per-date sighting chart, evidence-strength grouping (`strong`, `moderate`, `weak`), ranked hotspot list, detail panel, and GeoJSON/CSV downloads.
  - **AI forecast layer & per-hotspot Seen vs AI forecast table:** overlays the 262 river cells with typical expected count ≥ 0.5 mid-river detections/date and shows held-out observed vs expected counts per hotspot date (with rule-of-thumb quiet/busy flags).
  - **Map ↔ scenario links:** open the scenario tool from **`What-if scenario`** in the header, or jump straight to a specific zone via **`Try a what-if scenario here`** inside any hotspot's detail panel.
- **What-if sand mining scenario:** https://gse-team5.github.io/mekong-sandwatch-planet/scenario.html
  - Click any detected mid-river sighting (or arrive directly from a hotspot) to explore an *assumed* sand-extraction scenario, with hotspot zone outlines shown for context and **`Back to hotspot map`** returning directly to the originating `#Hxx` hotspot.
  - Includes realistic presets (**`1 boat, 1 day`**, **`5 boats, 1 month`**, **`3 boats, 3 months`**), load estimates scaled from Hackney et al. (2021), simulated riverbed pit map & animated cross-section, a neutral uncalibrated **`Comparison index (lower / middle / higher)`** (for comparing scenarios only, not a collapse forecast), and the shared SDG 12.2 / 6.6 / 11.5 framing.

To run it locally:

```bash
# macOS / Linux
python3 -m http.server 8765 --directory webapp

# Windows (PowerShell)
.\.venv\Scripts\python.exe -m http.server 8765 --directory webapp
```

Then go to http://localhost:8765 (or `/scenario.html`). You can also open [webapp/index.html](webapp/index.html) or [webapp/scenario.html](webapp/scenario.html) directly in a browser, since the data is a plain script file.

## Pipeline

Each step is one script in [`pipeline/`](pipeline/). Run them in order with the project's Python (`.venv`). The step IDs match [TASK_TRACKER.md](TASK_TRACKER.md). For a full plain-language technical walkthrough of the data, preprocessing, rule-based vessel detection, watershed hotspot clustering, ML activity forecast, validation, and scenario page, see [METHODOLOGY.md](METHODOLOGY.md).

| Step | Script | What it does |
|---|---|---|
| P02 | [`p02_river_area.py`](pipeline/p02_river_area.py) | River outline from OpenStreetMap, plus a 75 m margin. Images are clipped to this area to save quota. |
| P03 | [`p03_search_scenes.py`](pipeline/p03_search_scenes.py) | Searches Planet's archive for dry-season dates that cover the river and are mostly cloud-free. |
| P04 | [`p04_order_scenes.py`](pipeline/p04_order_scenes.py) | Picks the clearest dates within the quota budget, spread over the season. Orders 4-band surface reflectance + UDM2 cloud mask (clipped, harmonized to Sentinel-2) and downloads them. |
| P05–P08 | [`p05_preprocess.py`](pipeline/p05_preprocess.py) | Cloud/haze/shadow masking (UDM2), one shared 3 m UTM 48N grid, aligning the dates (phase correlation), per-scene water mask (NDWI + NIR Otsu), river channel. |
| P05, P09–P10 | [`p06_detect.py`](pipeline/p06_detect.py) | Extra cloud and sun-direction shadow check (UDM2 misses small clouds over water). Finds boats on each date using rule-based spectral anomalies: patches of at least 90 m² that are brighter or less water-like than the open water around them (two-pass local average, so boats don't distort it). |
| P11–P12 | [`p07_hotspots.py`](pipeline/p07_hotspots.py) | 150 m cells, persistence and density rules, zones split at their busiest points, ranking, notes for zones near the Vinh Xuong border checkpoint and ferry. Exports `webapp/data/data.js`. |
| P13 | [`p08_review_chips.py`](pipeline/p08_review_chips.py) | Cuts numbered image chips around a random sample of mid-river detections for a visual check. |
| P13 | [`p08b_agy_review.py`](pipeline/p08b_agy_review.py) | Second, independent labelling of the same chips by a Gemini model through the `agy` CLI. |
| P14 | [`p09_accuracy.py`](pipeline/p09_accuracy.py) | Turns the labels into precision numbers and reviewer agreement. |
| P19 | [`p10_ml_forecast.py`](pipeline/p10_ml_forecast.py) | Leak-free Poisson gradient-boosted tree model (`HistGradientBoostingRegressor`) that forecasts expected mid-river detections per 150 m cell on unseen dates from published `outputs/` only (no imagery required). Writes [`outputs/ml_forecast.json`](outputs/ml_forecast.json) and patches `webapp/data/data.js` (`ml`, `river`, `evidence`, `per_km2`). Supports `--check`. |

> **Important run-order note:** `p10_ml_forecast.py` **must be run after any `p07_hotspots.py` run** (and after `p09_accuracy.py`), because `p07_hotspots.py` rewrites `webapp/data/data.js` from scratch.

Setup:

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy rasterio scikit-image scikit-learn shapely pyproj pillow requests

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy rasterio scikit-image scikit-learn shapely pyproj pillow requests

# Planet key: put PL_API_KEY=... in .env (never committed)
```

## Hotspot definition

The river channel is split into **150 m × 150 m cells**. A cell is a hotspot cell when all of these hold:
- detections are seen in it on at least **3 dates**
- detections are seen on at least **60% of the dates it was cloud-free**
- on average it has at least **3× the sighting density of a typical cell** of the river (so busy shipping lanes, where boats only pass through, don't count)

Touching hotspot cells form a zone; large zones are split at density peaks at least ~450 m apart. The ranking score is `persistence × (1 + ln(average sightings per clear date))`.

Only mid-river detections are used: objects within 30 m of the bank are left out, because at 3 m moored boats and bank edges look alike.

Places with the same size and position on every date are flagged as **possible fixed structures** (pontoons, piers, fish cages), because they persist but may not be mining.

## Results (v1, 8 image dates, Nov 2025 – Apr 2026)

- **River coverage & sightings:** `33.66 km²` of river channel watched; **`3,327` mid-river sightings** across 8 image dates (Nov 2025 – Apr 2026). These are per-date detections, not distinct vessels.
- **Bank exclusion:** `5,470` of `8,797` raw detections fell within 30 m of the riverbank (`at_bank = True`) and were excluded from hotspot counts.
- **Possible merged boats:** `1,022` of `3,327` mid-river sightings exceed `75 m` in length, which may represent closely rafted or merged boats rather than single hulls.
- **Hotspots & border checkpoint caveat:** **13 hotspot zones** (12 on the Tien River, 1 in a side channel). **`H01–H03` hold 84% of all hotspot sightings** (1,096 of 1,309) and lie in the wide reach near the **Vinh Xuong border checkpoint**; 8 of the 13 zones (including the top 7) are within 3.5 km of the checkpoint and ferry (positions from OpenStreetMap). Some of these boats may be cargo boats waiting for border clearance rather than sand barges.
- **Tết dip:** `2026-02-20` (three days after Tết) has far fewer mid-river sightings (`168` total; `163` inside the 1,817 eligible 150 m cells vs `433.3` expected by the ML forecast) than any other date.
- **Visual check:** Two AI reviewers checked 120 detections. Leaving out unclear ones, 86–88% were boats. No person has checked them yet, and missed boats were not measured.
  - Breakdown: Claude `88.0%` (`96.2%` inside hotspots, `79.2%` outside; `20` unclear); Gemini `86.0%` (`92.7%` inside, `78.8%` outside; `13` unclear); `99.0%` agreement on the `97` chips both could decide.
  - The 120-chip sample was split 50/50 inside vs outside hotspots (`60` / `60`), whereas hotspots contain ~40% (`39.5%`) of all mid-river sightings, and recall (missed boats) was not measured.
- **AI/ML activity forecast (`p10_ml_forecast.py`):** Trained on `1,817` eligible 150 m cells across `7` clear dates (`2026-03-23` excluded: `77.6%` clear due to cloud cover; per-cell cloud mask is not published in the repo), without using hotspot IDs, ranks, or checkpoint distance as inputs.
  - **Leave-One-Date-Out (7 dates):** Poisson deviance `0.560` vs `0.641` own-cell mean (`12.6%` lower, 95% CI `9.8–15.2%`) and `0.581` neighbourhood mean (`3.5%` lower, 95% CI `1.8–5.4%`); beats the neighbourhood mean on `7/7` dates; average precision `0.542` (base rate `0.172`); top-100 cell capture `25.0%` (vs `25.6%` own-cell mean).
  - **Past→Future (last 4 dates):** Poisson deviance `0.594` vs `0.713` own-cell mean (`16.6%` lower, 95% CI `14.6–18.4%`) and `0.619` neighbourhood mean (`4.0%` lower, 95% CI `2.6–5.5%`); beats the neighbourhood mean on `4/4` dates; average precision `0.495` (base rate `0.167`); top-100 capture `23.1%`.
  - Most of the predictive skill comes from boats returning to the same places (already captured by a simple neighbourhood average), percentage deviance gains depend on the `0.02` prediction floor (the model still wins across tested floors `0.005`–`0.1`, with LODO gain vs neighbourhood shifting from `4.9%` to `1.2%`), and the model predicts detector sightings rather than verified boats or sand mining.

## Data and licence

- **PlanetScope imagery:** © Planet Labs PBC, used under the Education and Research programme. Raw images and image chips stay local (`data/`, `review/chips/` are gitignored). Only derived positions, counts and sizes are published.
- **River outline:** © OpenStreetMap contributors (ODbL).
- **Basemaps in the web app:** Esri Light Gray Canvas and Esri World Imagery. These are only map backgrounds, not our data.

## Repository layout

```
pipeline/        step scripts (P02–P14, P19), including p10_ml_forecast.py
outputs/         derived results, no imagery (river area, scene list, detections, hotspots, accuracy, ml_forecast.json)
webapp/          the public web app (index.html, scenario.html, app.js, style.css, data/data.js)
review/          visual-check sample list and labels (chips themselves are local only)
METHODOLOGY.md   full technical walkthrough of data, preprocessing, detection, hotspots, ML forecast and validation
TASK_TRACKER.md  every step, in plain words, with status
```
