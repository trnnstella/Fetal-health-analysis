import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

DATA_DIR = Path(__file__).parent / "data" / "raw" / "ctu-uhb-ctgdb-1.0.0"


def clean_name(name):
    return (name.strip().replace(" ", "_").replace(".", "")
                .replace("(", "").replace(")", "").replace("/", "_"))


def read_header(hea_path):
    lines = Path(hea_path).read_text().splitlines()
    struct = [l for l in lines if l.strip() and not l.startswith("#")]
    comments = [l for l in lines if l.startswith("#")]
    first = struct[0].split()
    n_sig, fs, n_samp = int(first[1]), int(first[2]), int(first[3])
    signals = []
    for line in struct[1:1 + n_sig]:
        f = line.split()
        signals.append({
            "format": int(f[1]),
            "gain": float(f[2].split("(")[0].split("/")[0]),
            "zero": int(f[4]),
            "first_value": int(f[5]),
            "name": f[-1],
        })
    params = {}
    for line in comments:
        if len(line) < 2 or line[1] == "-":
            continue
        key = clean_name(line[1:14])
        try:
            params[key] = float(line[14:])
        except ValueError:
            params[key] = np.nan
    return {"n_sig": n_sig, "fs": fs, "n_samples": n_samp,
            "signals": signals, "params": params}


def read_signals(dat_path, hdr):
    if hdr["signals"][0]["format"] != 16:
        raise ValueError("Only format 16 is supported")
    raw = np.fromfile(dat_path, dtype="<i2", count=hdr["n_samples"] * hdr["n_sig"])
    data = raw.reshape(-1, hdr["n_sig"])
    for i, s in enumerate(hdr["signals"]):
        if data[0, i] != s["first_value"]:
            raise ValueError(f"First value mismatch in {dat_path}")
    fhr = (data[:, 0] - hdr["signals"][0]["zero"]) / hdr["signals"][0]["gain"]
    uc = (data[:, 1] - hdr["signals"][1]["zero"]) / hdr["signals"][1]["gain"]
    return fhr, uc


def load_record(name, data_dir=DATA_DIR, trim_second_stage=False):
    data_dir = Path(data_dir)
    hdr = read_header(data_dir / f"{name}.hea")
    fhr, uc = read_signals(data_dir / f"{name}.dat", hdr)
    if trim_second_stage:
        pos = hdr["params"].get("Pos_IIst", np.nan)
        if not np.isnan(pos) and int(pos) != -1:
            fhr, uc = fhr[:int(pos)], uc[:int(pos)]
    return fhr, uc, hdr["params"], hdr["fs"]


def runs(mask, fs):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return starts, (ends - starts) / fs

def fill_short_gaps(x, max_gap):
    s = pd.Series(x)
    isna = s.isna()
    gap_id = (isna != isna.shift()).cumsum()
    gap_len = isna.groupby(gap_id).transform("sum")
    filled = s.interpolate(limit_area="inside")
    return filled.where(~isna | (gap_len <= max_gap), np.nan).to_numpy()

def ctu_features(name, data_dir=DATA_DIR, minutes=30):
    fhr, uc, params, fs = load_record(name, data_dir, trim_second_stage=True)
    n = minutes * fs * 60
    fhr, uc = fhr[-n:], uc[-n:]
    raw = np.where(fhr == 0, np.nan, fhr)
    dropout = np.isnan(raw).mean()
    x = fill_short_gaps(raw, 10 * fs)
    valid = ~np.isnan(x)
    secs = valid.sum() / fs
    if secs == 0:
        return {"record": name, "dropout": dropout}
    baseline = np.nanmedian(x)
    spm = 60 * fs
    m = len(x) // spm
    if m < 1:
        return {"record": name, "dropout": dropout}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        blocks = x[:m * spm].reshape(m, spm)
        ltv = np.nanmean(np.nanmax(blocks, axis=1) - np.nanmin(blocks, axis=1))
        k = len(x) // fs
        sec_mean = np.nanmean(x[:k * fs].reshape(k, fs), axis=1)
        stv = np.nanmean(np.abs(np.diff(sec_mean)))
    _, d_dur = runs(x < baseline - 15, fs)
    _, a_dur = runs(x > baseline + 15, fs)
    n_decel = int((d_dur >= 15).sum())
    n_prolonged = int((d_dur >= 120).sum())
    n_accel = int((a_dur >= 15).sum())
    uc_s = pd.Series(uc).rolling(30 * fs, center=True, min_periods=1).mean().to_numpy()
    peaks, _ = find_peaks(uc_s, prominence=10, distance=60 * fs)
    n_contr = len(peaks)
    v = x[valid]
    return {
        "record": name, "dropout": dropout, "secs_valid": secs,
        "baseline": baseline, "ltv": ltv, "stv": stv,
        "n_decel": n_decel, "n_prolonged": n_prolonged, "n_accel": n_accel,
        "n_contr": n_contr,
        "decel_rate": n_decel / secs, "prolonged_rate": n_prolonged / secs,
        "accel_rate": n_accel / secs, "contr_rate": n_contr / (len(uc) / fs),
        "hist_mean": v.mean(), "hist_median": np.median(v), "hist_var": v.var(),
        "hist_min": v.min(), "hist_max": v.max(), "hist_width": v.max() - v.min(),
        "hist_mode": pd.Series(v.round()).mode()[0],
    }

def plot_window(name, minutes=30):
    fhr, uc, params, fs = load_record(name, DATA_DIR, trim_second_stage=True)
    fhr = np.where(fhr == 0, np.nan, fhr)[-minutes * 60 * fs:]
    uc = uc[-minutes * 60 * fs:]
    t = np.arange(len(fhr)) / fs / 60
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(12, 5))
    ax[0].plot(t, fhr, "k", lw=0.6); ax[0].set_ylim(50, 200)
    ax[0].axhline(np.nanmedian(fhr), color="tab:blue"); ax[0].set_ylabel("FHR [bpm]")
    ax[1].plot(t, uc, "k", lw=0.6); ax[1].set_ylabel("UC"); ax[1].set_xlabel("minutes")
    ax[0].set_title(f"Record {name}, pH = {params['pH']}")
    plt.show()

def plot_contractions(name, prominence=10, minutes=30, smooth_s=30,
                      min_gap_s=60, data_dir=DATA_DIR):
    fhr, uc, params, fs = load_record(name, data_dir, trim_second_stage=True)
    uc = uc[-minutes * 60 * fs:]
    uc_s = pd.Series(uc).rolling(smooth_s * fs, center=True, min_periods=1).mean().to_numpy()
    peaks, _ = find_peaks(uc_s, prominence=prominence, distance=min_gap_s * fs)
    t = np.arange(len(uc)) / fs / 60
    plt.figure(figsize=(10, 5))
    plt.plot(t, uc, color="lightgray", label="Raw UC")
    plt.plot(t, uc_s, "k", label="Smoothed UC")
    plt.plot(t[peaks], uc_s[peaks], "rv", label=f"{len(peaks)} peaks")
    plt.xlabel("minutes"); plt.ylabel("UC")
    plt.legend(); plt.show()
    return uc_s
def load_data(root=None):
    root = Path(root) if root else Path(__file__).parent
    clin = pd.read_csv(root / "data" / "processed" / "clinical_ctu_chb.csv")
    ctg = pd.read_csv(root / "data" / "processed" / "ctg.csv")

    clin["acidemia"] = clin["pH"] < 7.15
    clin["any_prolonged"] = clin["n_prolonged"] > 0
    clin["low_quality"] = clin["dropout_last30"] > 0.3

    ctg["fetal_health"] = pd.Categorical(ctg["fetal_health"],
                                         categories=["normal", "suspect", "pathological"],
                                         ordered=True)
    ctg["any_light"] = ctg["light_decelerations"] > 0
    ctg["any_severe"] = ctg["severe_decelerations"] > 0
    ctg["any_prolonged"] = ctg["prolongued_decelerations"] > 0

    assert clin.shape[0] == 552, f"expected 552 CTU records, got {clin.shape[0]}"
    assert ctg.shape[0] == 2113, f"expected 2113 CTG records (duplicates removed), got {ctg.shape[0]}"
    assert "Unnamed: 0" not in clin.columns and "Unnamed: 0" not in ctg.columns
    return clin, ctg