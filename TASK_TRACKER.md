# Task Tracker – Mekong Sand Watch (PlanetScope rebuild)

Fresh start on 2026/12/10. Old Sentinel-1 pipeline and results are set aside.
**Goal:** Where boats keep gathering on the Mekong around Tan Chau, and where sand-mining checks could start — a public screening map built from 3 m PlanetScope images across **8 image dates (Nov 2025 – Apr 2026)**, paired with a leak-free ML activity forecast and a what-if scenario explorer.
**Caveat:** Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining.
**UN SDGs:** 12.2 (Natural resources: Sand is a finite resource; the map suggests where to check its use), 6.6 (Water ecosystems: Repeated activity marks riverbed areas worth surveying), 11.5 (Disaster losses: Bank collapse threatens homes; the map can help prioritise bank inspections). We support these targets with screening information. We do not measure SDG indicators.

**Status key:** Done · In progress · Not started

## M0 – Setup

| ID | Task | What it means (simple words) | Status | Output |
|---|---|---|---|---|
| P01 | Fresh repo and tracker | Start a clean project so old results don't mix in. | Done | This repo, `TASK_TRACKER.md` |

## M1 – Data

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P02 | Define the river area | Draw the river outline from OpenStreetMap, plus a 75 m margin for boats at the bank. We only download this area, to save Planet quota. | Done | `outputs/river_area.geojson` (36.1 km² water, 49.24 km² with margin) |
| P03 | Find clear scenes | Search Planet's archive for dry-season days (Nov 2025 – Apr 2026) where the river is covered and mostly cloud-free. | Done | `outputs/scene_catalog.json` (55 dates with ≥90% cover) |
| P04 | Order and download scenes | Order 4-band surface reflectance (red, green, blue, near-infrared) plus the cloud mask, clipped to the river. Quota left was only ~530 km², so we took 8 clear dates spread over the season (435.6 km²). | Done | `outputs/orders.json`, `data/raw/` (local only) |

## M2 – Preprocessing (team task T17)

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P05 | Remove cloud, haze and shadow | Use Planet's cloud mask (UDM2) to blank out pixels we can't trust. UDM2 missed small clouds over water, so an extra check removes white cloud patches and the strip where their shadows fall (from the sun's direction). | Done | `pipeline/p05_preprocess.py`, `pipeline/p06_detect.py` (river 77.6–99.6% clear per date) |
| P06 | One shared grid | Put every date on the same 3 m map grid (UTM 48N) so pixels line up. | Done | `data/work/*_sr.tif` (local only) |
| P07 | Line up the dates | Correct small position shifts between dates so a parked barge stays on the same spot. | Done | Shifts were 0–1 pixel (0–3 m) |
| P08 | Water mask | Use the water index (green vs near-infrared) and near-infrared brightness per scene to find open water on each date; water on at least half the dates = river channel. | Done | `data/work/channel.tif` (33.66 km²) |

## M3 – Detection and hotspots

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P09 | Find boats on each date | Rule-based detector: boats show up as small objects brighter or less water-like than the water around them (~150 m). The water average is worked out without the boats in it, otherwise busy anchorages create fake "dark" boats in between. | Done | `outputs/detections.geojson` (8,797 raw detections: 3,327 mid-river sightings, 5,470 excluded near the bank; 1,022 mid-river sightings >75 m) |
| P10 | Filter out junk | Keep objects of at least 90 m². Skip the outer 12 m of the river; objects within 30 m of the bank are kept aside (bank edges and moored boats look alike at 3 m). Dark-only patches are ignored (cloud shadows, current lines). | Done | |
| P11 | Group into hotspots | Split the river into 150 m cells. A hotspot cell has sightings on at least 60% of its clear dates and at least 3 times the river's average sighting density (so busy shipping lanes don't count). Touching cells form zones; big zones are split at their busiest points. | Done | `outputs/hotspots.geojson`, `outputs/hotspots.csv` (13 zones; H01–H03 hold 84% of hotspot sightings) |
| P12 | Rank hotspots | Rank by how often and how many sightings are there. Hotspots near the Vinh Xuong border checkpoint and ferry get a note (boats may be waiting for clearance). | Done | 8 of 13 hotspots are within 3.5 km of the checkpoint |

## M4 – Checking

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P13 | Visual check | Look at 120 image chips of detections (60 inside hotspots, 60 outside) and mark boat / not boat / unclear. Done twice, independently: by Claude and by Gemini (through the `agy` CLI). | Done | `review/labels_claude.json`, `review/labels_gemini.json` (chips stay local) |
| P14 | Measure accuracy | Two AI reviewers checked 120 detections. Leaving out unclear ones, 86–88% were boats. No person has checked them yet, and missed boats were not measured. (Note: 50/50 hotspot sampling vs ~40% hotspot share.) | Done | Claude 88.0% (96.2% in / 79.2% out), Gemini 86.0% (92.7% in / 78.8% out); 99.0% agreement on 97 shared chips (`outputs/review_results.json`) |
| P14b | Team check | A team member checks the same chips, because both reviewers so far are AI models. | Not started | |

## M5 – Web app

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P15 | Build the map | Map with ranked hotspot list, zone outlines, month and river filters, per-date chart, detail panel, and downloads. No Planet images are shown. | Done | `webapp/` |
| P16 | Test the app | Check that data loads, filters work, and no Planet imagery is included. | Done | Tested in the browser: no console errors, filters and detail panel work, only derived data in `webapp/` |

## M6 – Documentation

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P17 | Docs and data description | README, method, data description and limits, so the team and teacher can follow and rerun it. | Done | `README.md`, Method & limits tab |
| P18 | Polish and publish | Design and wording pass on the web app, repo made public without local AI-tool files, web app put on GitHub Pages. | Done | https://gse-team5.github.io/mekong-sandwatch-planet/ |

## M7 – ML Forecast, Web App Fixes & SDGs

| ID | Task | What it means | Status | Output |
|---|---|---|---|---|
| P19 | Leak-free Poisson gradient-boosted boat-activity forecast | Forecast expected mid-river detections per 150 m cell on unseen dates using `HistGradientBoostingRegressor(loss="poisson")` across 1,817 cells and 7 clear dates (`2026-03-23` excluded at 77.6% clear), evaluated with LODO and strict past→future splits plus 10×10-cell spatial block bootstrap CIs. Patches `webapp/data/data.js` (must run after `p07_hotspots.py`). | Done | `pipeline/p10_ml_forecast.py`, `outputs/ml_forecast.json`, `webapp/data/data.js` |
| P20 | Main map fixes, AI forecast layer, seen-vs-expected table, evidence grouping & SDGs tab | Fix main-map issues, add the 262-cell AI forecast overlay, per-hotspot seen-vs-expected table with rule-of-thumb flags, strong/moderate/weak evidence grouping, map↔scenario links, and the SDGs tab (12.2, 6.6, 11.5). | Done | `webapp/index.html`, `webapp/app.js`, `webapp/style.css` |
| P21 | Scenario page deep-linking, hotspot outlines, presets, neutral comparison index & SDGs | Support deep-linking from hotspots (`#Hxx` return link), render hotspot outlines for context, update presets (`1 boat, 1 day`; `5 boats, 1 month`; `3 boats, 3 months`), switch to a neutral uncalibrated `Comparison index (lower / middle / higher)`, and align SDG 12.2 / 6.6 / 11.5 text. | Done | `webapp/scenario.html` |
| P22 | Documentation & methodology update | Align framing, caveats, exact ML forecast metrics, rejected-approach notes, course-requirements table, and SDG wording across all docs. | Done | `README.md`, `METHODOLOGY.md`, `TASK_TRACKER.md` |

## Next

- Team check of the review chips (`P14b`) so human ground truth supplements the two AI reviewers.
- Future next-season test (once local Planet rasters and API key are available): add the Tien reach east of Tan Chau (towards Hong Ngu) and test the ML forecast on a new dry season.

## Log

- 2026/12/10 – Started fresh repo. River area built from OpenStreetMap (P02). Archive search found 55 usable dates (P03). Planet quota: 2,468.63 of 3,000 km² already used this month, so 8 dates were ordered (P04). Weekly report No. 6 written. Private GitHub repo created (Lord-Haji/mekong-sandwatch-planet).
- 2026/12/10 – Found that the study box (taken from the old project) covers the Tien River from the north down to Tan Chau town plus the Hau River north of Chau Doc, but cuts off the wide Tien reach east of Tan Chau (towards Hong Ngu). Kept for v1 because orders were already placed and quota is nearly used up; hotspots are now labelled by river. Add the eastern reach after the quota resets.
- 2026/12/10 – Tested detection on 22 Jan. First version caught lots of riverbank noise; fixed by skipping the bank strip and comparing pixels with nearby water instead of one river-wide value.
- 2026/12/10 – All 8 dates downloaded and preprocessed. Found clouds that Planet's mask missed on 23 Mar; added a cloud and sun-direction shadow check. A first rule also masked bright side channels and boat clusters, so it was made stricter (white in blue and near-infrared, at least 45 m wide).
- 2026/12/10 – First visual check gave only ~65% precision: most false detections were "dark" water between bright boats, caused by the boats raising the local water average. Fixed with a two-pass water average and by ignoring dark-only patches. Second check: 88% precision.
- 2026/12/10 – First hotspot method (linking nearby points) chained a 2 km busy reach into one blob, so switched to 150 m cells with a density rule. 20 Feb (3 days after Tết) has far fewer boats, which fits the holiday.
- 2026/12/10 – OpenStreetMap shows the Vinh Xuong river border checkpoint and ferry 1.5–3 km north of the top hotspots, so those may partly be boats waiting for border clearance. Marked on the map. Weekly report No. 7 written (replaces No. 6 in Downloads).
- 2026/12/10 – Design pass on the web app: one summary sentence instead of four number boxes, self-hosted Public Sans font, rank labels that no longer overlap, hotspot details replace the list on phones, plain-language edit of all texts. Repo made public (local `.claude/` and tool files ignored) and the web app published on GitHub Pages (P18).
- 2026/12/10 – Moved the repo from a personal account to the team organization: https://github.com/GSE-Team5/mekong-sandwatch-planet. Web map now at https://gse-team5.github.io/mekong-sandwatch-planet/. Architecture draft added to the team Drive (TeamDocs).
- 2026/12/14 – Fixed a water-mask bug on 28 Dec 2025: mosaicking 4 scenes from 2 satellites with different NDWI offsets before running one global Otsu threshold split between the two satellites' water modes (leaving only 7.93 km² of water). Switched `pipeline/p05_preprocess.py` to per-scene Otsu thresholding on both NDWI and NIR (keeping bright riverbank roofs out of the channel mask). 28 Dec water recovered to 33.81 km² and the river channel grew from 33.31 to 33.66 km². Re-ran detection and hotspots: 8,797 total / 3,327 mid-river sightings, same 13 hotspot zones (top 8 unchanged; 8 of 13 near the Vinh Xuong border checkpoint), and no seam artifacts along the 28 Dec satellite boundary.
- 2027/01/01 – **PlanetScope quota-reset NO-GO:** Decided not to order new scenes now because this checkout has no local rasters or Planet API key, extra dates alone would not add human ground-truth labels, and quota is better saved for a future next-season test.
- 2027/01/01 – **Rejected supervised boat/not-boat classifier & Esri scraping:** Tested a supervised classifier on the 120 reviewed chips and rejected it — only 10 consensus "not boat" chips exist, giving cross-validated AUC 0.59–0.69 and a Brier score no better than the base rate. Also rejected Esri basemap scraping on licensing grounds.
- 2027/01/01 – **ML forecast, web app & SDG updates (P19–P22):** Added leak-free Poisson gradient-boosted activity forecast (`pipeline/p10_ml_forecast.py`, `outputs/ml_forecast.json`) over 1,817 eligible 150 m cells and 7 clear dates (`2026-03-23` excluded at 77.6% clear). LODO (7 dates): Poisson deviance `0.560`, `12.6%` lower than own-cell mean (95% CI `9.8–15.2%`) and `3.5%` lower than neighbourhood mean (95% CI `1.8–5.4%`), winning `7/7` dates (AP `0.542`, top-100 capture `25.0%`). Strict past→future (last 4 dates): deviance `0.594`, `16.6%` lower than own-cell mean (95% CI `14.6–18.4%`) and `4.0%` lower than neighbourhood mean (95% CI `2.6–5.5%`), winning `4/4` dates (AP `0.495`, top-100 capture `23.1%`). Updated the main map (AI forecast layer, seen-vs-expected table, evidence grouping, map↔scenario links, SDGs tab), scenario page (hotspot deep-linking, outlines, realistic presets, neutral uncalibrated comparison index, shared SDGs 12.2 / 6.6 / 11.5), and documentation (`README.md`, `METHODOLOGY.md`, `TASK_TRACKER.md`). `P14b` (Team check) remains Not started.
