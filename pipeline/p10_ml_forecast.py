"""Forecast where mid-river boats will be seen, and add the results to the web app.

A small gradient-boosted model predicts how many mid-river detections each
150 m river cell should have on a date, from what the OTHER dates showed there
and nearby. It needs only the published files in outputs/ (no Planet imagery).

Method:
  1. Same 150 m cells as p07. A cell counts if >= 30% of it is river.
  2. Ten features per cell: detection history of the cell and its surroundings
     on the dates allowed, plus two fixed geography features.
  3. Two tests, both scored on dates the model never saw:
       - lodo:    leave one date out, learn from the other six
       - forward: predict each of the last four dates from earlier dates only
     A training row for date s never uses s itself, nor the test date.
  4. Gains are compared with simple averages; 95% intervals come from a
     bootstrap over 1.5 km x 1.5 km blocks of river.
  5. A final model on all seven dates gives the typical count per cell.

Hotspot ids, zones, ranks, scores and checkpoint distance are never inputs.
Run after p07 and p09 (p07 rewrites data.js). Running it again changes nothing.

Outputs:
  outputs/ml_forecast.json, webapp/data/data.js (ml, river, evidence, per_km2)

Usage:
  python pipeline/p10_ml_forecast.py           # build
  python pipeline/p10_ml_forecast.py --check   # validate what was built
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import numpy as np
from pyproj import Transformer
from scipy import ndimage as ndi
from shapely.geometry import Point, box, shape
from shapely.ops import transform as shp_transform, unary_union
from shapely.prepared import prep
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_poisson_deviance

from common import OUT, PIXEL_M, RIVER_AREA, TARGET_CRS, WEB_DATA, read_json, write_json

GRID_W, GRID_H = 7293, 7376   # p05 raster size in pixels
K = 50                        # pixels per cell side
CELL_M = K * PIXEL_M          # 150 m, as in p07
BANK_MARGIN_M = 75            # river_area.geojson carries this margin (p02)
MIN_WATER_SHARE = 0.3
LARGE_M = 40                  # "large" detection
MIN_PRED = 0.02               # floor before scoring, Poisson deviance needs > 0
TOP_K = 100
BLOCK_CELLS = 10
N_BOOT = 2000
FORWARD_FROM = 3              # first date index tested in the forward test
MIN_CELL_EXPECTED = 0.5       # cells exported to the map
FLAG_MIN_EXPECTED = 5
EXCLUDED = {"2026-03-23": "77.6% clear due to cloud cover; per-cell cloud mask is not published in the repo"}
REACHES = ["Tien River", "Hau River", "Side channel"]

FEATURES = [
    "Mean mid-river detections per date (other dates)",
    "Share of other dates with at least one mid-river detection",
    "Mean mid-river detections, smoothed over about 150 m",
    "Mean mid-river detections, smoothed over about 375 m",
    "Share of other dates with a detection, smoothed over about 150 m",
    "Mean at-bank detections per date (other dates)",
    "Mean at-bank detections, smoothed over about 225 m",
    "Mean mid-river detections longer than 40 m (other dates)",
    "Share of the cell that is river",
    "Distance from the cell centre to the riverbank",
]
BASELINES = {"own_mean": 0, "neighbour_mean": 2}   # feature columns used as simple forecasts

ML_JSON = OUT / "ml_forecast.json"
DATA_JS = WEB_DATA / "data.js"
JS_HEAD, JS_TAIL = "window.SW_DATA = ", ";\n"

to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True).transform
to_ll = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True).transform


# ---------- grid ----------

class Grid:
    """150 m cells on the p05 raster origin, with the river share of each."""

    def __init__(self):
        area = unary_union([shp_transform(to_utm, shape(f["geometry"]))
                            for f in read_json(RIVER_AREA)["features"]])
        minx, _, _, maxy = area.bounds
        self.x0 = math.floor(minx / PIXEL_M) * PIXEL_M
        self.y1 = math.ceil(maxy / PIXEL_M) * PIXEL_M
        self.gw, self.gh = math.ceil(GRID_W / K), math.ceil(GRID_H / K)
        water = area.buffer(-BANK_MARGIN_M)
        bank, pwater = water.boundary, prep(water)
        self.share = np.zeros((self.gh, self.gw))
        self.bank_dist = np.zeros((self.gh, self.gw))   # positive inside the river
        for i in range(self.gh):
            for j in range(self.gw):
                b = self.cell(i, j)
                if pwater.intersects(b):
                    self.share[i, j] = b.intersection(water).area / CELL_M ** 2
                    d = b.centroid.distance(bank)
                    self.bank_dist[i, j] = d if pwater.contains(b.centroid) else -d
        self.ok = self.share >= MIN_WATER_SHARE
        self.rows, self.cols = np.nonzero(self.ok)      # order of all per-cell vectors

    def cell(self, i, j):
        return box(self.x0 + j * CELL_M, self.y1 - (i + 1) * CELL_M,
                   self.x0 + (j + 1) * CELL_M, self.y1 - i * CELL_M)

    def count(self, props, dates):
        di = {d: n for n, d in enumerate(dates)}
        c = np.zeros((len(dates), self.gh, self.gw))
        for p in props:
            if p["date"] in di:
                c[di[p["date"]], int((self.y1 - p["y"]) // CELL_M), int((p["x"] - self.x0) // CELL_M)] += 1
        return c


def match_hotspots(grid, hotspots) -> dict:
    """Hotspot id -> positions of its cells in the eligible-cell vectors."""
    centres = [grid.cell(i, j).centroid for i, j in zip(grid.rows, grid.cols)]
    out = {}
    for f in hotspots:
        h = f["properties"]
        zone = prep(shp_transform(to_utm, shape(h["zone"])))
        idx = [n for n, c in enumerate(centres) if zone.contains(c)]
        assert len(idx) == h["cells"], f"{h['id']}: matched {len(idx)} cells, hotspots.geojson says {h['cells']}"
        out[h["id"]] = idx
    return out


# ---------- model ----------

class History:
    """Per-date counts, and the features they give for any allowed set of dates."""

    def __init__(self, grid, props, dates):
        self.grid, self.n = grid, len(dates)
        self.mid = grid.count([p for p in props if not p["at_bank"]], dates)
        self.bank = grid.count([p for p in props if p["at_bank"]], dates)
        self.large = grid.count([p for p in props if not p["at_bank"] and p["length_m"] > LARGE_M], dates)
        self.y = self.mid[:, grid.ok]
        self._okf = grid.ok.astype(float)

    def _smooth(self, a, sigma):
        """Gaussian mean over river cells only."""
        return (ndi.gaussian_filter(a * self._okf, sigma)
                / np.maximum(ndi.gaussian_filter(self._okf, sigma), 1e-6))

    def features(self, use):
        mean = self.mid[use].mean(0)
        seen = (self.mid[use] > 0).mean(0)
        bank = self.bank[use].mean(0)
        return np.stack([mean, seen, self._smooth(mean, 1), self._smooth(mean, 2.5), self._smooth(seen, 1),
                         bank, self._smooth(bank, 1.5), self.large[use].mean(0),
                         self.grid.share, self.grid.bank_dist], -1)[self.grid.ok]

    def fit_predict(self, known):
        """Learn from the `known` dates only; forecast a date outside them.

        Each training date s is described by the known dates other than s.
        """
        X = np.concatenate([self.features([k for k in known if k != s]) for s in known])
        Y = np.concatenate([self.y[s] for s in known])
        F = self.features(known)
        model = HistGradientBoostingRegressor(loss="poisson", max_iter=120, learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=60, l2_regularization=5, random_state=0)
        preds = {"model": model.fit(X, Y).predict(F)}
        preds.update({name: F[:, col] for name, col in BASELINES.items()})
        preds["river_mean"] = np.full(len(F), Y.mean())
        return {name: np.maximum(p, MIN_PRED) for name, p in preds.items()}


def poisson_deviance(y, p):
    """Per-row deviance; its mean is sklearn's mean_poisson_deviance."""
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0) - y + p)


def evaluate(hist, runs) -> dict:
    """Score held-out forecasts. runs: test date index -> predictions by name."""
    tests = sorted(runs)
    names = ["model", *BASELINES, "river_mean"]
    dev = {m: [mean_poisson_deviance(hist.y[t], runs[t][m]) for t in tests] for m in names}
    ap = {m: np.mean([average_precision_score(hist.y[t] > 0, runs[t][m]) for t in tests])
          for m in names if m != "river_mean"}
    top = {m: np.mean([hist.y[t][np.argsort(-runs[t][m], kind="stable")[:TOP_K]].sum() / hist.y[t].sum()
                       for t in tests]) for m in names if m != "river_mean"}

    # Nearby cells are alike, so resample whole blocks of river, not single cells
    g = hist.grid
    _, block = np.unique((g.rows // BLOCK_CELLS) * g.gw + g.cols // BLOCK_CELLS, return_inverse=True)
    nb = block.max() + 1
    block_dev = {m: np.bincount(block, sum(poisson_deviance(hist.y[t], runs[t][m]) for t in tests), nb)
                 for m in names}
    draws = np.random.default_rng(0).integers(0, nb, (N_BOOT, nb))

    def gain(base):
        boot = 100 * (1 - block_dev["model"][draws].sum(1) / block_dev[base][draws].sum(1))
        return (round(float(100 * (1 - np.mean(dev["model"]) / np.mean(dev[base]))), 1),
                [round(float(v), 1) for v in np.percentile(boot, [2.5, 97.5])])

    own, own_ci = gain("own_mean")
    near, near_ci = gain("neighbour_mean")
    r3 = lambda d: {k: round(float(np.mean(v)), 3) for k, v in d.items()}
    return {
        "n_dates": len(tests),
        "deviance": r3(dev),
        "avg_precision": {**r3(ap), "base_rate": round(float(np.mean([(hist.y[t] > 0).mean() for t in tests])), 3)},
        "top100_capture": r3(top),
        "gain_vs_own_pct": own, "gain_vs_own_ci": own_ci,
        "gain_vs_neighbour_pct": near, "gain_vs_neighbour_ci": near_ci,
        "wins_vs_neighbour": int(sum(a < b for a, b in zip(dev["model"], dev["neighbour_mean"]))),
    }


def flag(observed, expected):
    """Rule of thumb, not a statistical test."""
    if observed is None or expected < FLAG_MIN_EXPECTED:
        return None
    return "quiet" if observed < 0.5 * expected else "busy" if observed > 2 * expected else None


def words(metrics, per_date, hotspots) -> tuple[str, list[str]]:
    lo, fw = metrics["lodo"], metrics["forward"]
    ci = lambda c: f"95% interval {c[0]:g} to {c[1]:g}%"
    swing = lambda d: f"{per_date[d]['observed']} seen against {per_date[d]['expected']:g} expected"
    summary = (
        f"A small gradient-boosted tree model forecasts how many mid-river detections each 150 m river cell should "
        f"have on a date, using what the other dates showed in that cell and around it. Tested on each of "
        f"{lo['n_dates']} dates it had not seen, its error (Poisson deviance) was {lo['gain_vs_own_pct']:g}% lower "
        f"than using the cell's own average ({ci(lo['gain_vs_own_ci'])}) and {lo['gain_vs_neighbour_pct']:g}% lower "
        f"than a simple average of the neighbourhood ({ci(lo['gain_vs_neighbour_ci'])}). It beat the neighbourhood "
        f"average on {lo['wins_vs_neighbour']} of {lo['n_dates']} dates. Predicting the last {fw['n_dates']} dates "
        f"from earlier dates only, the gains were {fw['gain_vs_own_pct']:g}% and {fw['gain_vs_neighbour_pct']:g}%. "
        f"Most of the skill comes from boats returning to the same places, which a simple average already captures. "
        f"The forecast says where detections are likely, not whether anyone is mining sand.")
    top = lo["top100_capture"]
    clear = [v for h in hotspots.values() for v in h["by_date"].values() if v["observed"] is not None]
    hs_seen, hs_expected = sum(v["observed"] for v in clear), sum(v["expected"] for v in clear)
    limits = [
        f"The gain over a simple neighbourhood average is small: {lo['gain_vs_neighbour_pct']:g}% "
        f"({ci(lo['gain_vs_neighbour_ci'])}).",
        f"It is no better at picking the busiest places: its top 100 cells held {100 * top['model']:.1f}% of "
        f"detections, against {100 * top['own_mean']:.1f}% for the cell's own average.",
        f"It cannot foresee whole-river swings: around Tet on 20 Feb 2026, {swing('2026-02-20')}; "
        f"on 6 Apr 2026, {swing('2026-04-06')}.",
        f"It tends to run low at the hotspots: {hs_seen} sightings seen there over the test dates against "
        f"{hs_expected:.0f} expected. Hotspots were picked because they were busy on these same dates.",
        "Deviance gains depend on the 0.02 prediction floor used to keep Poisson deviance finite (the baselines often "
        "predict 0); across floors from 0.005 to 0.1 the model still wins, but the LODO gain vs neighbourhood mean "
        "ranges from 4.9% down to 1.2%.",
        "It predicts what the detector reports, not verified boats and not mining.",
        f"Quiet and busy flags are a rule of thumb (less than half or more than twice the expected count, only when "
        f"at least {FLAG_MIN_EXPECTED} are expected), not a statistical test.",
        "Only seven dates from one dry season were used. The intervals cover differences between parts of the river, "
        "not between dates or years.",
        "Clouded cells on the dates used count as zero detections, because the per-cell cloud mask is not published.",
    ]
    return summary, limits


def build_forecast(grid, props, hotspots) -> dict:
    dates = sorted({p["date"] for p in props} - set(EXCLUDED))
    hist = History(grid, props, dates)
    n = hist.n
    lodo = {t: hist.fit_predict([k for k in range(n) if k != t]) for t in range(n)}
    forward = {t: hist.fit_predict(list(range(t))) for t in range(FORWARD_FROM, n)}
    final = hist.fit_predict(list(range(n)))["model"]
    metrics = {"lodo": evaluate(hist, lodo), "forward": evaluate(hist, forward)}
    per_date = {d: {"observed": int(hist.y[t].sum()), "expected": round(float(lodo[t]["model"].sum()), 1)}
                for t, d in enumerate(dates)}

    cells_of = match_hotspots(grid, hotspots)
    hs = {}
    for f in hotspots:
        h = f["properties"]
        idx = cells_of[h["id"]]
        by_date = {}
        for t, d in enumerate(dates):
            observed = h["boats_per_date"].get(d, 0) if d in h["dates_clear"] else None
            expected = float(lodo[t]["model"][idx].sum())
            by_date[d] = {"observed": observed, "expected": round(expected, 1), "flag": flag(observed, expected)}
        hs[h["id"]] = {"typical_expected": round(float(final[idx].sum()), 1), "by_date": by_date}

    cells = []
    for c in np.argsort(-final, kind="stable"):
        if final[c] < MIN_CELL_EXPECTED:
            break
        b = shp_transform(to_ll, grid.cell(grid.rows[c], grid.cols[c])).bounds
        cells.append({"b": [round(v, 5) for v in b], "e": round(float(final[c]), 2)})

    summary, limits = words(metrics, per_date, hs)
    return {
        "model": "Gradient-boosted trees (Poisson)",
        "target": "mid-river detections per 150 m cell per date",
        "n_cells": int(grid.ok.sum()),
        "dates_used": dates, "dates_excluded": EXCLUDED,
        "features": FEATURES, "metrics": metrics, "per_date": per_date,
        "hotspots": hs, "cells": cells, "summary": summary, "limits": limits,
    }


# ---------- web app data ----------

def read_data_js() -> dict:
    text = DATA_JS.read_text(encoding="utf-8")
    assert text.startswith(JS_HEAD) and text.endswith(JS_TAIL), "unexpected data.js wrapper"
    return json.loads(text[len(JS_HEAD):-len(JS_TAIL)])


def evidence(h) -> str:
    if h["n_seen"] == h["n_clear"] and h["mean_boats"] >= 5:
        return "strong"
    if h["cells"] == 1 and h["mean_boats"] < 1:
        return "weak"
    return "moderate"


def patch_data_js(ml) -> None:
    data = read_data_js()
    rivers = [(f["properties"]["river"], shape(f["geometry"]).buffer(0.001))   # as in p07
              for f in read_json(OUT / "rivers_named.geojson")["features"]]
    for d in data["detections"]:
        p = Point(d["lon"], d["lat"])
        d["river"] = next((name for name, g in rivers if g.contains(p)), "Side channel")
    data["reaches"] = REACHES
    for f in data["hotspots"]["features"]:
        f["properties"]["evidence"] = evidence(f["properties"])
    for r in data["per_date"].values():
        r["per_km2"] = round(r["mid_river"] / (data["channel_km2"] * (r["clear_pct"] / 100.0)), 1)
    data["ml"] = ml
    DATA_JS.write_text(JS_HEAD + json.dumps(data, separators=(",", ":"), allow_nan=False) + JS_TAIL, encoding="utf-8")


# ---------- check ----------

def non_finite(o) -> bool:
    if isinstance(o, dict):
        return any(map(non_finite, o.values()))
    if isinstance(o, list):
        return any(map(non_finite, o))
    return isinstance(o, float) and not math.isfinite(o)


def check() -> None:
    ml, data = read_json(ML_JSON), read_data_js()
    hotspots = read_json(OUT / "hotspots.geojson")["features"]
    failed = []

    def ok(name, cond):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            failed.append(name)

    ok("ml_forecast.json keys", list(ml) == ["model", "target", "n_cells", "dates_used", "dates_excluded", "features",
                                            "metrics", "per_date", "hotspots", "cells", "summary", "limits"])
    ok("SW_DATA.ml equals ml_forecast.json", data.get("ml") == ml)
    ok("no NaN or Inf", not non_finite(ml) and not non_finite(data))
    ok("1817 cells, 7 dates used, 1 excluded, 10 features",
       (ml["n_cells"], len(ml["dates_used"]), list(ml["dates_excluded"]), len(ml["features"]))
       == (1817, 7, ["2026-03-23"], 10))

    # metric: (model deviance, gain vs own, gain vs neighbour, dates), from the prototype
    for name, dev, own, near, n in [("lodo", 0.560, 12.6, 3.5, 7), ("forward", None, 16.6, 4.0, 4)]:
        m = ml["metrics"][name]
        ok(f"{name} metric keys",
           set(m) == {"n_dates", "deviance", "avg_precision", "top100_capture", "gain_vs_own_pct", "gain_vs_own_ci",
                      "gain_vs_neighbour_pct", "gain_vs_neighbour_ci", "wins_vs_neighbour"}
           and set(m["deviance"]) == {"model", "own_mean", "neighbour_mean", "river_mean"}
           and set(m["avg_precision"]) == {"model", "own_mean", "neighbour_mean", "base_rate"}
           and set(m["top100_capture"]) == {"model", "own_mean", "neighbour_mean"})
        ok(f"{name} gains near prototype, inside their intervals, wins {n}/{n}",
           (dev is None or abs(m["deviance"]["model"] - dev) <= 0.01)
           and abs(m["gain_vs_own_pct"] - own) <= 1 and abs(m["gain_vs_neighbour_pct"] - near) <= 1
           and m["gain_vs_own_ci"][0] <= m["gain_vs_own_pct"] <= m["gain_vs_own_ci"][1]
           and m["gain_vs_neighbour_ci"][0] <= m["gain_vs_neighbour_pct"] <= m["gain_vs_neighbour_ci"][1]
           and m["wins_vs_neighbour"] == m["n_dates"] == n)
        ok(f"{name} shares between 0 and 1",
           all(0 < v < 1 for k in ("avg_precision", "top100_capture") for v in m[k].values()))

    ok("per_date covers the dates used", list(ml["per_date"]) == ml["dates_used"])
    ids = [f["properties"]["id"] for f in hotspots]
    ok("13 hotspots, every date", len(ids) == 13 and list(ml["hotspots"]) == ids
       and all(list(h["by_date"]) == ml["dates_used"] for h in ml["hotspots"].values()))
    ok("flags only when >= 5 expected and the date was clear",
       all(v["flag"] in (None, "quiet", "busy") and (v["flag"] is None or (v["observed"] is not None and v["expected"] >= FLAG_MIN_EXPECTED))
           for h in ml["hotspots"].values() for v in h["by_date"].values()))
    grid = Grid()
    try:
        match_hotspots(grid, hotspots)
        ok("hotspot cells match hotspots.geojson", int(grid.ok.sum()) == ml["n_cells"])
    except AssertionError as e:
        ok(f"hotspot cells match hotspots.geojson ({e})", False)
    e = [c["e"] for c in ml["cells"]]
    ok(f"{len(e)} map cells, all >= {MIN_CELL_EXPECTED}, highest first",
       bool(e) and min(e) >= MIN_CELL_EXPECTED and e == sorted(e, reverse=True)
       and all(c["b"][0] < c["b"][2] and c["b"][1] < c["b"][3] for c in ml["cells"]))

    rivers = Counter(d.get("river") for d in data["detections"])
    ok(f"river counts {dict(rivers)}", rivers == {"Tien River": 2917, "Hau River": 273, "Side channel": 137})
    ok("reaches", data["reaches"] == REACHES)
    ev = Counter(f["properties"].get("evidence") for f in data["hotspots"]["features"])
    ok(f"evidence counts {dict(ev)}", ev == {"strong": 5, "moderate": 4, "weak": 4})
    per_km2 = {d: r.get("per_km2") for d, r in data["per_date"].items()}
    ok(f"per_km2 {per_km2}", None not in per_km2.values() and len(per_km2) == 8
       and per_km2["2026-03-23"] == 19.1 and per_km2["2026-02-20"] == 5.1)

    if failed:
        raise SystemExit(f"{len(failed)} check(s) failed")
    print("all checks passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate the outputs without rebuilding them")
    if ap.parse_args().check:
        check()
        return
    props = [f["properties"] for f in read_json(OUT / "detections.geojson")["features"]]
    hotspots = read_json(OUT / "hotspots.geojson")["features"]
    ml = build_forecast(Grid(), props, hotspots)
    write_json(ML_JSON, ml)
    patch_data_js(ml)
    print(f"{ml['n_cells']} river cells, {len(ml['dates_used'])} dates, {len(ml['cells'])} map cells "
          f"-> outputs/ml_forecast.json, webapp/data/data.js")
    for name, m in ml["metrics"].items():
        print(f"  {name:8s} deviance {m['deviance']['model']:.3f}; gain vs own mean {m['gain_vs_own_pct']}% "
              f"{m['gain_vs_own_ci']}, vs neighbourhood mean {m['gain_vs_neighbour_pct']}% "
              f"{m['gain_vs_neighbour_ci']}, wins {m['wins_vs_neighbour']}/{m['n_dates']}")


if __name__ == "__main__":
    main()
