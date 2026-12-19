"""
hydro_core.py
=============
Core library for the project:

    "Machine Learning-Based Smart Hydroponic Crop Monitoring and
     Disease Prediction System for Pakistan"

Course   : Machine Learning for Engineers (MS Artificial Intelligence Engineering (MSAIE), NUTECH)
Student  : Muhammad Sami Uddin Rafay  (Roll No. F26711003)
Instructor: Dr. Ehsan Ullah

This module holds everything that both the training pipeline
(hydroponic_ml_project.py) and the dashboard (app.py) need:

  1. Crop knowledge base  - crop-specific optimum ranges (EC, pH, air
                            temperature, humidity, light) taken from
                            extension / FAO guidance.
  2. Pakistani site model - approximate monthly climate normals for
                            hydroponic regions (Islamabad/Rawat, Lahore,
                            Faisalabad, Multan, Karachi).
  3. Greenhouse simulator - hourly sensor streams with realistic faults
                            (load-shedding, pump failure, cooling failure,
                            pH/EC drift, winter smog, cold snaps ...).
  4. Stress labelling     - crop-specific, duration-aware stress scores
                            that turn latent (true) conditions into labels.
  5. Feature engineering  - rolling statistics and crop-normalised
                            deviation features.
  6. Remedy recommender   - rule-based, crop-specific corrective actions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. CROP KNOWLEDGE BASE
# ---------------------------------------------------------------------------
# EC (mS/cm) and pH ranges: Oklahoma State University Extension fact sheet
# HLA-6722 "Electrical Conductivity and pH Guide for Hydroponics"
# (Dunn & Singh, 2017), Table 2.
# Air temperature / humidity / light: general greenhouse vegetable guidance
# (FAO Plant Production & Protection Paper 217, 2013; extension literature).
# Every value is editable here - the rest of the system is driven by this
# table, so nothing downstream uses a single fixed threshold for all crops.
CROPS = {
    "Tomato": dict(
        ec=(2.0, 4.0), ph=(6.0, 6.5), temp=(18.0, 27.0), heat=31.0, cold=12.0,
        rh=(60.0, 80.0), fungal_rh=88.0, light=380.0, wtemp=(18.0, 24.0),
        cycle_days=120, potential_kg_m2=12.0,
    ),
    "Lettuce": dict(
        ec=(1.2, 1.8), ph=(6.0, 7.0), temp=(15.0, 22.0), heat=26.0, cold=7.0,
        rh=(50.0, 70.0), fungal_rh=88.0, light=250.0, wtemp=(18.0, 22.0),
        cycle_days=40, potential_kg_m2=3.5,
    ),
    "Cucumber": dict(
        ec=(1.7, 2.0), ph=(5.0, 5.5), temp=(20.0, 28.0), heat=33.0, cold=14.0,
        rh=(70.0, 85.0), fungal_rh=92.0, light=400.0, wtemp=(20.0, 25.0),
        cycle_days=90, potential_kg_m2=15.0,
    ),
    "Bell Pepper": dict(
        ec=(0.8, 1.8), ph=(5.5, 6.0), temp=(20.0, 27.0), heat=32.0, cold=13.0,
        rh=(60.0, 75.0), fungal_rh=88.0, light=350.0, wtemp=(18.0, 24.0),
        cycle_days=120, potential_kg_m2=8.0,
    ),
    "Spinach": dict(
        ec=(1.8, 2.3), ph=(6.0, 7.0), temp=(15.0, 21.0), heat=26.0, cold=5.0,
        rh=(50.0, 70.0), fungal_rh=88.0, light=250.0, wtemp=(16.0, 22.0),
        cycle_days=45, potential_kg_m2=3.0,
    ),
}
CROP_NAMES = list(CROPS)
# typical planting months in Pakistani protected cultivation (start of window)
GROW_SEASON = {"Tomato": [2, 3, 8, 9, 10], "Lettuce": [10, 11, 12, 1, 2], "Cucumber": [2, 3, 4, 8, 9],
               "Bell Pepper": [2, 3, 8, 9], "Spinach": [10, 11, 12, 1]}

# Problem classes predicted by the stress model
CLASSES = [
    "Healthy",
    "Water stress",
    "Heat stress",
    "Cold stress",
    "High humidity / fungal risk",
    "pH imbalance",
    "Nutrient deficiency (low EC)",
    "Nutrient excess (high EC)",
    "Low light",
]
STRESS_KEYS = ["water", "heat", "cold", "humid", "ph", "ec_low", "ec_high", "light"]

SENSORS = ["air_temp", "humidity", "water_temp", "ph", "ec",
           "water_level", "flow_rate", "light_ppfd"]
SENSOR_UNITS = {"air_temp": "°C", "humidity": "%", "water_temp": "°C", "ph": "",
                "ec": "mS/cm", "water_level": "%", "flow_rate": "L/min",
                "light_ppfd": "µmol/m²/s"}

# ---------------------------------------------------------------------------
# 2. PAKISTANI SITES  (approximate monthly normals: max °C, min °C, mean RH %)
# Indicative values compiled for simulation; replace with Pakistan
# Meteorological Department (PMD) station data for a deployment.
# ---------------------------------------------------------------------------
SITES = {
    "Islamabad (Rawat)": dict(
        tmax=[17, 19, 24, 30, 35, 39, 35, 34, 33, 30, 25, 20],
        tmin=[3, 6, 10, 15, 20, 24, 24, 23, 20, 14, 8, 4],
        rh=[60, 58, 55, 45, 38, 42, 70, 76, 64, 55, 57, 61], smog=0.25, lat=33.6),
    "Lahore": dict(
        tmax=[19, 22, 28, 34, 39, 40, 36, 35, 35, 32, 27, 21],
        tmin=[7, 10, 15, 21, 25, 28, 27, 27, 25, 19, 12, 8],
        rh=[72, 66, 58, 44, 38, 45, 70, 75, 66, 60, 66, 72], smog=0.55, lat=31.5),
    "Faisalabad": dict(
        tmax=[19, 22, 28, 35, 40, 41, 37, 36, 35, 33, 27, 21],
        tmin=[5, 8, 14, 20, 25, 28, 28, 27, 25, 18, 10, 6],
        rh=[74, 68, 60, 45, 37, 42, 66, 72, 66, 61, 68, 74], smog=0.45, lat=31.4),
    "Multan": dict(
        tmax=[21, 23, 29, 36, 41, 42, 39, 38, 37, 34, 28, 22],
        tmin=[5, 8, 14, 20, 25, 29, 29, 28, 25, 18, 11, 6],
        rh=[70, 65, 58, 42, 34, 40, 60, 66, 60, 55, 63, 70], smog=0.40, lat=30.2),
    "Karachi": dict(
        tmax=[26, 28, 32, 34, 35, 35, 33, 32, 33, 35, 31, 27],
        tmin=[13, 15, 19, 23, 27, 29, 28, 27, 26, 23, 18, 14],
        rh=[50, 55, 62, 68, 72, 75, 78, 79, 77, 66, 54, 51], smog=0.10, lat=24.9),
}
SITE_NAMES = list(SITES)


# ---------------------------------------------------------------------------
# 3. GREENHOUSE SIMULATOR
# ---------------------------------------------------------------------------
def _segment_drift(n, rate, noise, reset_every, rng, start, target):
    """Value that drifts linearly with noise and is periodically reset to
    a target (dosing correction). Used for pH and EC."""
    out = np.empty(n)
    v = start
    next_reset = rng.integers(reset_every[0], reset_every[1])
    for t in range(n):
        if t == next_reset:
            v = target + rng.normal(0, noise * 3)
            next_reset = t + rng.integers(reset_every[0], reset_every[1])
        v += rate + rng.normal(0, noise)
        out[t] = v
    return out


def simulate_cycle(crop: str, site: str, start_month: int, days: int,
                   rng: np.random.Generator, cycle_id: int = 0,
                   fault_scale: float = 1.0) -> pd.DataFrame:
    """Simulate one monitoring window of an indoor/greenhouse hydroponic
    crop at a Pakistani site. Returns hourly *true* conditions (prefixed
    'true_') plus noisy sensor readings and the active fault label."""
    cp, sp = CROPS[crop], SITES[site]
    n = days * 24
    hours = np.arange(n)
    hod = hours % 24
    doy = (start_month - 1) * 30.4 + hours / 24.0
    month_idx = (doy / 30.4).astype(int) % 12
    frac = (doy / 30.4) % 1.0
    nxt = (month_idx + 1) % 12
    tmax = np.interp(frac, [0, 1], [0, 1]) * (np.take(sp["tmax"], nxt) - np.take(sp["tmax"], month_idx)) + np.take(sp["tmax"], month_idx)
    tmin = frac * (np.take(sp["tmin"], nxt) - np.take(sp["tmin"], month_idx)) + np.take(sp["tmin"], month_idx)
    rh_m = frac * (np.take(sp["rh"], nxt) - np.take(sp["rh"], month_idx)) + np.take(sp["rh"], month_idx)

    # day-to-day weather variability (AR(1))
    daily = np.zeros(days)
    for d in range(1, days):
        daily[d] = 0.7 * daily[d - 1] + rng.normal(0, 1.6)
    wx = np.repeat(daily, 24)

    diurnal = 0.5 * (1 - np.cos(2 * np.pi * (hod - 4) / 24))           # 0 at 4am, 1 at 4pm
    t_out = tmin + (tmax - tmin) * diurnal + wx

    # greenhouse quality differs between farms (cooling, insulation, control)
    cooling_cap = rng.uniform(7, 14)        # pad-and-fan cooling capacity (°C)
    insulation = rng.uniform(1.0, 4.0)      # night-time heat retention (°C)
    solar_gain = rng.uniform(3.0, 7.0)

    # daylight & PPFD
    decl = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    daylen = 24 / np.pi * np.arccos(-np.tan(np.radians(sp["lat"])) * np.tan(np.radians(decl)))
    sunrise, sunset = 12 - daylen / 2, 12 + daylen / 2
    sun = np.clip(np.sin(np.pi * (hod + 0.5 - sunrise) / daylen), 0, None) * ((hod >= sunrise) & (hod <= sunset))
    transmit = rng.uniform(0.55, 0.75)
    winter = np.isin(month_idx, [10, 11, 0])                            # Nov-Jan smog/fog season
    cloud_daily = np.clip(rng.normal(0.9, 0.12, days), 0.3, 1.0)
    cloud = np.repeat(cloud_daily, 24)
    ppfd = 1800 * sun * transmit * cloud

    t_in = t_out + solar_gain * sun + insulation * (sun == 0)
    hot = t_in > 26
    t_in = np.where(hot, t_in - np.minimum(cooling_cap, (t_in - 26) * 0.8), t_in)
    rh_in = rh_m + 4 + 8 * (1 - diurnal) + 5 * hot - 0.8 * (t_in - 25).clip(0)  # evaporative pads add moisture
    vent = rng.uniform(0.3, 0.7)            # ventilation removes part of the excess humidity
    rh_in = np.where(rh_in > 80, 80 + (rh_in - 80) * vent, rh_in)
    rh_in = np.clip(rh_in + rng.normal(0, 2, n), 25, 99)

    ec_mid, ph_mid = np.mean(cp["ec"]), np.mean(cp["ph"])
    ec = _segment_drift(n, rate=-ec_mid * rng.uniform(0.0008, 0.002), noise=0.01 * ec_mid,
                        reset_every=(24, 72), rng=rng, start=ec_mid, target=ec_mid)
    ph = _segment_drift(n, rate=rng.uniform(0.002, 0.006), noise=0.01,
                        reset_every=(24, 72), rng=rng, start=ph_mid, target=ph_mid)
    level = np.full(n, 85.0) + rng.normal(0, 1.5, n)
    flow = np.full(n, 1.5) + rng.normal(0, 0.05, n)        # NFT flow ~1.5 L/min
    fault = np.array(["none"] * n, dtype=object)

    def window(dur_lo, dur_hi):
        d = int(rng.integers(dur_lo, dur_hi + 1))
        s = int(rng.integers(24, max(25, n - d - 1)))
        return s, s + d

    summer = np.isin(month_idx, [4, 5, 6, 7])
    # ---- inject faults -------------------------------------------------------
    n_days = days
    lam = fault_scale
    # (a) load-shedding: pumps and fans stop for 1-4 h (more frequent in summer)
    for _ in range(rng.poisson(lam * n_days * (0.18 if summer.mean() > 0.5 else 0.08))):
        s, e = window(1, 4)
        flow[s:e] = 0.0
        t_in[s:e] += rng.uniform(2, 6) * sun[s:e].clip(0.3)
        fault[s:e] = "load_shedding"
    # (b) pump failure (long)
    for _ in range(rng.poisson(lam * 1.3)):
        s, e = window(5, 30)
        flow[s:e] = rng.uniform(0, 0.25)
        fault[s:e] = "pump_failure"
    # (c) reservoir leak / missed top-up
    for _ in range(rng.poisson(lam * 1.2)):
        s, e = window(18, 60)
        level[s:e] = level[s] - np.linspace(0, rng.uniform(62, 85), e - s)
        fault[s:e] = "low_reservoir"
    # (d) cooling failure / heatwave
    for _ in range(rng.poisson(lam * (1.0 if summer.mean() > 0.5 else 0.4))):
        s, e = window(18, 72)
        t_in[s:e] += rng.uniform(4, 9) * (0.4 + sun[s:e])
        fault[s:e] = "cooling_failure"
    # (e) ventilation failure / monsoon humidity
    for _ in range(rng.poisson(lam * 1.8)):
        s, e = window(18, 72)
        rh_in[s:e] = np.clip(rh_in[s:e] + rng.uniform(12, 25), 0, 99.5)
        fault[s:e] = "ventilation_failure"
    # (f) pH doser fault / drift
    for _ in range(rng.poisson(lam * 2.6)):
        s, e = window(12, 48)
        ph[s:e] += np.linspace(0, rng.choice([-1, 1]) * rng.uniform(1.0, 2.0), e - s)
        fault[s:e] = "ph_drift"
    # (g) nutrient depletion
    for _ in range(rng.poisson(lam * 2.0)):
        s, e = window(24, 72)
        ec[s:e] -= np.linspace(0, ec_mid * rng.uniform(0.45, 0.7), e - s)
        fault[s:e] = "nutrient_depletion"
    # (h) over-dosing / evaporation concentration
    for _ in range(rng.poisson(lam * 1.6)):
        s, e = window(12, 48)
        ec[s:e] += ec_mid * rng.uniform(0.5, 1.0)
        fault[s:e] = "over_dosing"
    # (i) winter smog / fog (Punjab), several dark days
    if winter.mean() > 0.3:
        for _ in range(rng.poisson(lam * 3 * sp["smog"])):
            s, e = window(48, 120)
            ppfd[s:e] *= rng.uniform(0.2, 0.45)
            fault[s:e] = "smog_low_light"
    # (i2) overcast / dust-storm days (any season)
    for _ in range(rng.poisson(lam * 1.0)):
        s, e = window(36, 96)
        ppfd[s:e] *= rng.uniform(0.15, 0.4)
        fault[s:e] = "overcast_low_light"
    # (j) cold snap
    if np.isin(month_idx, [11, 0, 1]).mean() > 0.3:
        for _ in range(rng.poisson(lam * 1.2)):
            s, e = window(12, 48)
            t_in[s:e] -= rng.uniform(4, 9) * (1 - sun[s:e])
            fault[s:e] = "cold_snap"

    ec = np.clip(ec, 0.05, None)
    ph = np.clip(ph, 3.5, 9.0)
    level = np.clip(level, 0, 100)
    # water temperature follows air temperature with lag
    wt = np.empty(n)
    wt[0] = np.clip(t_in[0], 12, 30)
    for t in range(1, n):
        wt[t] = wt[t - 1] + 0.12 * (t_in[t] - wt[t - 1])

    df = pd.DataFrame({
        "cycle_id": cycle_id, "crop": crop, "site": site, "start_month": start_month,
        "hour": hours, "day": hours // 24, "hour_of_day": hod, "month": month_idx + 1,
        "true_air_temp": t_in, "true_humidity": rh_in, "true_water_temp": wt,
        "true_ph": ph, "true_ec": ec, "true_water_level": level, "true_flow_rate": flow,
        "true_light_ppfd": ppfd, "fault": fault,
    })
    # ---- sensor readings = truth + sensor noise (+ occasional spikes) --------
    noise = {"air_temp": 0.4, "humidity": 2.0, "water_temp": 0.3, "ph": 0.06,
             "ec": 0.04, "water_level": 2.0, "flow_rate": 0.06, "light_ppfd": 25}
    for s in SENSORS:
        v = df[f"true_{s}"].to_numpy() + rng.normal(0, noise[s], n)
        spikes = rng.random(n) < 0.003
        v[spikes] += rng.normal(0, 6 * noise[s], spikes.sum())
        if s in ("light_ppfd", "flow_rate", "ec", "water_level"):
            v = np.clip(v, 0, None)
        df[s] = v
    return df


# ---------------------------------------------------------------------------
# 4. STRESS LABELLING  (crop-specific, duration-aware)
# ---------------------------------------------------------------------------
def stress_scores(df: pd.DataFrame, prefix: str = "true_") -> pd.DataFrame:
    """Return a score per stress type (>0 means the stress is present).
    Scores use rolling windows because plant damage depends on how long a
    condition lasts, not on one reading. Computed per cycle."""
    out = []
    for _, g in df.groupby("cycle_id", sort=False):
        cp = CROPS[g["crop"].iloc[0]]
        r = lambda c, w: g[prefix + c].rolling(w, min_periods=1).mean()
        sc = pd.DataFrame(index=g.index)
        # water: low reservoir or stopped flow for >= ~2 h in NFT
        flow2 = r("flow_rate", 2)
        lvl = r("water_level", 2)
        sc["water"] = np.maximum((0.6 - flow2) / 0.6, (30 - lvl) / 30) * 1.2 - 0.25
        sc["heat"] = (r("air_temp", 3) - cp["heat"]) / 3.0
        sc["cold"] = (cp["cold"] - r("air_temp", 3)) / 3.0
        sc["humid"] = (r("humidity", 6) - cp["fungal_rh"]) / 4.0
        ph3 = r("ph", 3)
        lo, hi = cp["ph"]
        sc["ph"] = (np.maximum(lo - 0.5 - ph3, ph3 - (hi + 0.5))) / 0.4
        ec6 = r("ec", 6)
        sc["ec_low"] = (0.8 * cp["ec"][0] - ec6) / (0.25 * cp["ec"][0])
        sc["ec_high"] = (ec6 - 1.25 * cp["ec"][1]) / (0.25 * cp["ec"][1])
        light24 = g[prefix + "light_ppfd"].rolling(24, min_periods=24).mean() * 24 / 12  # mean daytime PPFD approx
        sc["light"] = ((0.55 * cp["light"] - light24) / (0.2 * cp["light"])).fillna(-1)
        out.append(sc)
    return pd.concat(out).loc[df.index]


def label_from_scores(sc: pd.DataFrame, rng=None, label_noise=0.0) -> np.ndarray:
    """Dominant stress = largest positive score; otherwise Healthy.
    Optional label noise simulates imperfect expert labelling."""
    arr = sc[STRESS_KEYS].to_numpy()
    best = arr.argmax(1)
    lab = np.where(arr.max(1) > 0, best + 1, 0)
    if rng is not None and label_noise > 0:
        flip = rng.random(len(lab)) < label_noise
        lab[flip] = rng.integers(0, len(CLASSES), flip.sum())
    return lab


def generate_dataset(n_cycles=240, days=40, seed=42, label_noise=0.02,
                     fault_scale=1.6) -> pd.DataFrame:
    """Generate the full hourly sensor dataset (many crops/sites/seasons)."""
    rng = np.random.default_rng(seed)
    frames = []
    for cid in range(n_cycles):
        crop = CROP_NAMES[cid % len(CROP_NAMES)]
        site = SITE_NAMES[rng.integers(len(SITE_NAMES))]
        # growers mostly plant in the crop's suitable season; 25% off-season
        month = int(rng.choice(GROW_SEASON[crop])) if rng.random() < 0.75 else int(rng.integers(1, 13))
        frames.append(simulate_cycle(crop, site, month, days, rng, cid, fault_scale))
    df = pd.concat(frames, ignore_index=True)
    sc = stress_scores(df)
    for k in STRESS_KEYS:
        df[f"score_{k}"] = sc[k].to_numpy()
    df["label_id"] = label_from_scores(sc, rng, label_noise)
    df["label"] = np.array(CLASSES)[df["label_id"]]
    return df


# ---------------------------------------------------------------------------
# 5. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def crop_deviation(value, lo, hi):
    """Signed, range-normalised deviation: 0 inside [lo, hi], negative
    below, positive above, in units of the optimum range width."""
    width = max(hi - lo, 1e-6)
    return np.where(value < lo, (value - lo) / width,
                    np.where(value > hi, (value - hi) / width, 0.0))


RAW_FEATURES = SENSORS + ["hour_of_day"] + [f"crop_{c}" for c in CROP_NAMES]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features computed from *sensor* columns only
    (never from the true_ columns). Works per cycle (or per stream)."""
    feats = []
    for _, g in df.groupby("cycle_id", sort=False):
        cp = CROPS[g["crop"].iloc[0]]
        f = pd.DataFrame(index=g.index)
        for s in SENSORS:
            f[f"{s}_r3"] = g[s].rolling(3, min_periods=1).mean()
            f[f"{s}_r6"] = g[s].rolling(6, min_periods=1).mean()
            f[f"{s}_d1"] = g[s].diff().fillna(0)
        f["light_r24"] = g["light_ppfd"].rolling(24, min_periods=1).mean()
        f["flow_min3"] = g["flow_rate"].rolling(3, min_periods=1).min()
        f["temp_max6"] = g["air_temp"].rolling(6, min_periods=1).max()
        # crop-normalised deviations (the key domain features)
        f["dev_ec"] = crop_deviation(f["ec_r6"], *cp["ec"])
        f["dev_ph"] = crop_deviation(f["ph_r3"], *cp["ph"])
        f["dev_temp"] = crop_deviation(f["air_temp_r3"], *cp["temp"])
        f["dev_heat"] = f["air_temp_r3"] - cp["heat"]
        f["dev_cold"] = cp["cold"] - f["air_temp_r3"]
        f["dev_rh"] = f["humidity_r6"] - cp["fungal_rh"]
        f["dev_light"] = (f["light_r24"] * 2 - cp["light"]) / cp["light"]
        # vapour pressure deficit (kPa) - plant water demand indicator
        es = 0.6108 * np.exp(17.27 * g["air_temp"] / (g["air_temp"] + 237.3))
        f["vpd"] = es * (1 - g["humidity"] / 100)
        feats.append(f)
    F = pd.concat(feats).loc[df.index]
    out = pd.concat([df, F], axis=1)
    for c in CROP_NAMES:
        out[f"crop_{c}"] = (out["crop"] == c).astype(int)
    return out


def engineered_feature_names(df_feat: pd.DataFrame):
    eng = [c for c in df_feat.columns if c.endswith(("_r3", "_r6", "_d1"))
           or c.startswith("dev_") or c in ("light_r24", "flow_min3", "temp_max6", "vpd")]
    return RAW_FEATURES + eng


# --- sequence helpers for the 6-hour early-warning model -------------------
SEQ_FEATS = ["dev_ec", "dev_ph", "dev_heat", "dev_cold", "dev_rh", "dev_light",
             "flow_rate", "water_level", "vpd"]


def seq_matrix(g: pd.DataFrame) -> np.ndarray:
    """Hourly matrix (n_hours x 11) of scaled, crop-normalised features
    used as LSTM input: 9 features + sin/cos of hour of day."""
    A = g[SEQ_FEATS].to_numpy(dtype=np.float32).copy()
    A[:, 6] /= 1.5
    A[:, 7] /= 100.0
    A[:, :6] = np.clip(A[:, :6], -10, 10) / np.array([1, 1, 5, 5, 10, 1], dtype=np.float32)
    hod = g["hour_of_day"].to_numpy()
    return np.column_stack([A, np.sin(2 * np.pi * hod / 24),
                            np.cos(2 * np.pi * hod / 24)]).astype(np.float32)


def flat_seq(X: np.ndarray) -> np.ndarray:
    """Summary features of a (batch, 24, 11) window for tree / linear models."""
    return np.column_stack([X[:, -1, :], X[:, -6:, :].mean(1), X[:, -6:, :].max(1),
                            X[:, -6:, :].min(1), X.mean(1), X[:, -1, :] - X[:, -4, :]])


# ---------------------------------------------------------------------------
# 6. YIELD MODEL (per growing cycle)
# ---------------------------------------------------------------------------
def cycle_summary(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Aggregate one row per cycle and compute relative yield (% of crop
    potential) from stress exposure, light and temperature suitability.
    The yield response is deliberately non-linear (multiplicative
    penalties, saturating light response, interaction of heat x humidity),
    as observed in crop-physiology literature."""
    rows = []
    for cid, g in df.groupby("cycle_id", sort=False):
        crop = g["crop"].iloc[0]
        cp = CROPS[crop]
        sc = g[[f"score_{k}" for k in STRESS_KEYS]].to_numpy()
        frac = (sc > 0).mean(0)                         # fraction of hours in each stress
        sev = np.where(sc > 0, sc, 0).mean(0)           # mean severity
        dli = g["true_light_ppfd"].mean() * 0.0864       # mol/m2/day
        dli_target = cp["light"] * 12 * 3600 / 1e6
        light_f = 1 - np.exp(-2.2 * dli / dli_target)
        t = g["true_air_temp"].to_numpy()
        tlo, thi = cp["temp"]
        t_suit = np.mean(np.exp(-0.5 * (crop_deviation(t, tlo, thi) * 1.6) ** 2))
        k = np.array([1.6, 1.1, 0.9, 0.6, 0.8, 1.0, 0.9, 0.5])
        penalty = np.prod(np.clip(1 - k * frac - 0.15 * sev, 0.05, 1))
        interact = 1 - 0.8 * frac[1] * (g["true_humidity"].mean() > 75)
        rel = 100 * penalty * light_f * t_suit ** 1.3 * interact
        rel = float(np.clip(rel * rng.normal(1.0, 0.045), 2, 100))
        rows.append(dict(
            cycle_id=cid, crop=crop, site=g["site"].iloc[0], start_month=g["start_month"].iloc[0],
            mean_temp=g["air_temp"].mean(), max_temp=g["air_temp"].max(), min_temp=g["air_temp"].min(),
            mean_rh=g["humidity"].mean(), mean_ph=g["ph"].mean(), std_ph=g["ph"].std(),
            mean_ec=g["ec"].mean(), std_ec=g["ec"].std(), mean_level=g["water_level"].mean(),
            mean_flow=g["flow_rate"].mean(), dli=g["light_ppfd"].mean() * 0.0864,
            dev_ec_mean=np.abs(crop_deviation(g["ec"], *cp["ec"])).mean(),
            dev_ph_mean=np.abs(crop_deviation(g["ph"], *cp["ph"])).mean(),
            dev_temp_mean=np.abs(crop_deviation(g["air_temp"], *cp["temp"])).mean(),
            hours_flow_off=(g["flow_rate"] < 0.5).mean(),
            hours_hot=(g["air_temp"] > cp["heat"]).mean(),
            hours_cold=(g["air_temp"] < cp["cold"]).mean(),
            hours_humid=(g["humidity"] > cp["fungal_rh"]).mean(),
            relative_yield=rel,
            yield_kg_m2=rel / 100 * cp["potential_kg_m2"],
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. REMEDY RECOMMENDER  (crop-specific, rule-based knowledge base)
# ---------------------------------------------------------------------------
REMEDIES = {
    "Healthy": ["All monitored parameters are within the crop's optimum range.",
                "Continue daily EC/pH checks at the same time of day; replace the nutrient solution about every two weeks."],
    "Water stress": ["Restore nutrient flow immediately: check pump, power supply and blocked channels/emitters.",
                     "Refill the reservoir and look for leaks; keep reservoir level above 60%.",
                     "Pakistan-specific: put the circulation pump on a UPS or solar backup to ride through load-shedding."],
    "Heat stress": ["Increase ventilation and run pad-and-fan cooling; deploy 40-50% shade netting at midday.",
                    "Keep nutrient solution cool (insulate/shade the reservoir; evaporative cooling of the solution).",
                    "Avoid nutrient top-ups at peak heat; slightly lower EC to reduce salt stress while plants transpire heavily."],
    "Cold stress": ["Close vents and side curtains before sunset; add a thermal screen or second plastic layer.",
                    "Use night heating or warm the nutrient solution to the crop's water-temperature range.",
                    "Delay transplanting of warm-season crops during Dec-Jan cold spells."],
    "High humidity / fungal risk": ["Improve air circulation (horizontal airflow fans) and vent humid air, especially at night/dawn.",
                                    "Reduce plant density and prune lower leaves; avoid evening misting or wet foliage.",
                                    "Scout leaves for mould/blight lesions; remove infected leaves and follow local extension advice on registered fungicides."],
    "pH imbalance": ["Correct EC first, then adjust pH (pH-down acid if high, pH-up base if low) in small doses; mix and re-measure after 15-30 min.",
                     "Calibrate the pH probe with pH 4 and 7 buffers; check the dosing pump.",
                     "Persistent drift: refresh the nutrient solution and check source-water alkalinity."],
    "Nutrient deficiency (low EC)": ["Add concentrated A+B nutrient stock gradually until EC returns to the crop range; re-check after mixing.",
                                     "Check whether recent top-ups used plain water only (dilution).",
                                     "Inspect leaves for chlorosis (yellowing) of older leaves as confirmation."],
    "Nutrient excess (high EC)": ["Dilute the solution with fresh low-EC water until EC is back in range.",
                                  "In hot weather, top up with water (not nutrient) because evaporation concentrates salts.",
                                  "Flush the root zone if leaf-tip burn or wilting is visible."],
    "Low light": ["Add supplemental LED grow lights to reach the crop's daily light requirement (common during Punjab winter smog/fog).",
                  "Clean greenhouse glazing/plastic and remove unnecessary shade nets in winter.",
                  "Extend photoperiod with lighting in early morning/evening."],
}

DISEASE_CLASSES = ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
                   "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
                   "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___healthy"]
DISEASE_INFO = {
    "Tomato___Bacterial_spot": ("Bacterial spot (Xanthomonas spp.)",
        "Remove infected leaves; avoid overhead wetting and handling wet plants; use certified disease-free seed/transplants; apply copper-based bactericide only as advised by local extension services.",
        "Warm, wet conditions; splashing water."),
    "Tomato___Early_blight": ("Early blight (Alternaria solani)",
        "Remove lower infected leaves; keep foliage dry; improve airflow; balanced nutrition (avoid low EC); registered fungicide per extension advice.",
        "Warm days with leaf wetness; stressed or nutrient-deficient plants."),
    "Tomato___Late_blight": ("Late blight (Phytophthora infestans)",
        "Act quickly - remove and destroy infected plants/leaves; cut humidity and leaf wetness; protective fungicide per extension advice.",
        "Cool (15-22 °C), very humid conditions - typical of winter nights in Punjab greenhouses."),
    "Tomato___Leaf_Mold": ("Leaf mould (Passalora fulva)",
        "Keep relative humidity below ~85%, increase ventilation and spacing, prune lower leaves, remove infected foliage.",
        "Very high humidity in poorly ventilated greenhouses - directly linked to the humidity sensor."),
    "Tomato___Septoria_leaf_spot": ("Septoria leaf spot (Septoria lycopersici)",
        "Remove spotted leaves, sanitise tools and benches, avoid wet foliage, registered fungicide per extension advice.",
        "Prolonged leaf wetness and moderate temperatures."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Tomato yellow leaf curl virus (whitefly-transmitted)",
        "Remove infected plants; control whiteflies with insect-proof (40-50 mesh) nets, yellow sticky traps and double-door entry; there is no cure once infected.",
        "Whitefly pressure, high in Pakistan's warm season."),
    "Tomato___healthy": ("Healthy leaf", "No disease symptoms detected. Continue routine scouting.", "-"),
}


def recommend(crop: str, reading: dict, predicted: str, proba: float | None = None):
    """Build a crop-specific recommendation list.
    reading: latest (or smoothed) sensor values.
    Returns (severity, list_of_actions, list_of_parameter_checks)."""
    cp = CROPS[crop]
    checks = []

    def chk(name, val, lo, hi, unit):
        if val < lo:
            checks.append((name, val, f"{lo}-{hi} {unit}", "LOW"))
        elif val > hi:
            checks.append((name, val, f"{lo}-{hi} {unit}", "HIGH"))
        else:
            checks.append((name, val, f"{lo}-{hi} {unit}", "OK"))

    chk("EC", reading["ec"], *cp["ec"], "mS/cm")
    chk("pH", reading["ph"], *cp["ph"], "")
    chk("Air temperature", reading["air_temp"], *cp["temp"], "°C")
    chk("Humidity", reading["humidity"], *cp["rh"], "%")
    chk("Water temperature", reading["water_temp"], *cp["wtemp"], "°C")
    chk("Water level", reading["water_level"], 60, 100, "%")
    chk("Flow rate", reading["flow_rate"], 1.0, 2.0, "L/min")

    actions = list(REMEDIES[predicted])
    # quantitative, crop-specific targets
    if predicted == "Nutrient deficiency (low EC)":
        actions.insert(0, f"Raise EC from {reading['ec']:.2f} to {cp['ec'][0]:.1f}-{cp['ec'][1]:.1f} mS/cm (target {np.mean(cp['ec']):.1f}) for {crop}.")
    elif predicted == "Nutrient excess (high EC)":
        actions.insert(0, f"Lower EC from {reading['ec']:.2f} to {cp['ec'][0]:.1f}-{cp['ec'][1]:.1f} mS/cm for {crop} (dilute about {max(0, (reading['ec'] / cp['ec'][1] - 1) * 100):.0f}% with fresh water).")
    elif predicted == "pH imbalance":
        d = "lower" if reading["ph"] > cp["ph"][1] else "raise"
        actions.insert(0, f"{d.capitalize()} pH from {reading['ph']:.2f} to {cp['ph'][0]:.1f}-{cp['ph'][1]:.1f} for {crop}.")
    elif predicted == "Heat stress":
        actions.insert(0, f"Bring air temperature from {reading['air_temp']:.1f} °C down to below {cp['temp'][1]:.0f} °C ({crop} heat-stress limit about {cp['heat']:.0f} °C).")
    elif predicted == "Cold stress":
        actions.insert(0, f"Raise air temperature from {reading['air_temp']:.1f} °C to at least {cp['temp'][0]:.0f} °C for {crop}.")
    elif predicted == "High humidity / fungal risk":
        actions.insert(0, f"Reduce humidity from {reading['humidity']:.0f}% to {cp['rh'][0]:.0f}-{cp['rh'][1]:.0f}% for {crop}.")
    sev = "None"
    if predicted != "Healthy":
        sev = "High" if (proba or 0) >= 0.8 else "Medium" if (proba or 0) >= 0.55 else "Low"
    return sev, actions, checks
