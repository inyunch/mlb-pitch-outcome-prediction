"""Load, clean, feature-engineer and split the Statcast pitch dataset.

Every statistic used for imputation is fit on the TRAINING split only and
then applied to validation / test (fixes the leakage in the original notebook).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

CLASSES = ["ball", "called_strike", "foul", "in_play", "swinging_strike"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Half plate width (8.5 in) + ball radius (~1.45 in), in feet.
HALF_PLATE_FT = (8.5 + 1.45) / 12
BALL_RADIUS_FT = 1.45 / 12

# ---- feature groups (used for ablation + SHAP grouping) -------------------
CONTEXT = [
    "balls", "strikes", "pitch_number", "outs_when_up", "inning", "inning_topbot",
    "on_1b", "on_2b", "on_3b", "bat_score_diff", "n_thruorder_pitcher",
    "n_priorpa_thisgame_player_at_bat", "pitcher_days_since_prev_game",
    "is_season_debut", "age_pit", "age_bat", "p_throws", "stand",
    "if_fielding_alignment", "of_fielding_alignment",
]
PITCH = [
    "pitch_type", "release_speed", "release_spin_rate", "spin_axis_sin",
    "spin_axis_cos", "release_extension", "release_pos_x", "release_pos_z",
    "arm_angle", "pfx_x", "pfx_z",
]
LOCATION = [
    "plate_x", "plate_z", "zone_top", "zone_bot", "plate_x_batter", "plate_z_norm",
    "dist_x_edge", "dist_z_edge", "edge_dist", "in_zone",
]
SEQUENCE = [
    "is_first_pitch", "prev_pitch_type", "prev_outcome", "prev_release_speed",
    "prev_plate_x", "prev_plate_z", "speed_diff", "loc_change",
]
FEATURE_GROUPS = {"context": CONTEXT, "pitch": PITCH, "location": LOCATION, "sequence": SEQUENCE}
ALL_FEATURES = CONTEXT + PITCH + LOCATION + SEQUENCE
CATEGORICAL = ["pitch_type", "prev_pitch_type", "prev_outcome",
               "if_fielding_alignment", "of_fielding_alignment"]
PREV_NUM = ["prev_release_speed", "prev_plate_x", "prev_plate_z", "speed_diff", "loc_change"]


def load_raw(path: str) -> pd.DataFrame:
    # keep_default_na=False for the string column 'none' is not needed (pandas
    # does not treat lowercase 'none' as NaN), so a plain read is fine.
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning that uses no cross-row statistics (safe before split)."""
    df = df.copy()
    # ~100 rows have missing alignment / prev_pitch_type (broken records): drop.
    df = df.dropna(subset=["if_fielding_alignment", "of_fielding_alignment",
                           "prev_pitch_type", "prev_outcome"]).reset_index(drop=True)
    df = df[df["outcome"].isin(CLASSES)].reset_index(drop=True)
    df["y"] = df["outcome"].map(CLASS_TO_ID).astype(int)   # encode ONCE, fixed order
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic per-row features (no fitted statistics)."""
    df = df.copy()
    rad = np.deg2rad(df["spin_axis"])
    df["spin_axis_sin"], df["spin_axis_cos"] = np.sin(rad), np.cos(rad)

    df["p_throws"] = (df["p_throws"] == "R").astype(int)
    df["stand"] = (df["stand"] == "R").astype(int)
    df["inning_topbot"] = (df["inning_topbot"] == "Top").astype(int)

    # NOTE: strike-zone features are NOT built here. Statcast's per-pitch
    # sz_top / sz_bot leak the label (see add_zone_features); the zone is
    # rebuilt from training-set batter medians inside Preprocessor.
    df["plate_x_batter"] = np.where(df["stand"] == 1, 1.0, -1.0) * df["plate_x"]

    # Sequence: prev_* are NaN for the first pitch of a PA (prev_pitch_type == 'none')
    # and also for ~80 rows whose previous pitch had no tracking. Flag + keep NaN;
    # imputation happens later with TRAIN statistics only.
    df["is_first_pitch"] = (df["prev_pitch_type"] == "none").astype(int)
    df["speed_diff"] = df["release_speed"] - df["prev_release_speed"]
    df["loc_change"] = np.hypot(df["plate_x"] - df["prev_plate_x"],
                                df["plate_z"] - df["prev_plate_z"])

    df["is_season_debut"] = df["pitcher_days_since_prev_game"].isna().astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    return df


class BatterZone:
    """Leak-free strike zone: each batter's median sz_top / sz_bot over TRAINING rows.

    Why not use the per-pitch sz_top / sz_bot columns directly? In 2024-25
    Statcast data they are measured from the batter's posture at the plate and
    take a default/rounded value when the batter swings. sz_top + sz_bot alone
    predict swing vs take with 97% accuracy in 2024-25 and 52% (chance) in 2026,
    when MLB switched to a height-based (constant per batter) zone. Using the raw
    columns is therefore label leakage.
    """

    def fit(self, df):
        g = df.groupby("batter")[["sz_top", "sz_bot"]].median()
        self.top, self.bot = g["sz_top"], g["sz_bot"]
        self.gtop, self.gbot = df["sz_top"].median(), df["sz_bot"].median()
        return self

    def transform(self, df):
        df = df.copy()
        df["zone_top"] = df["batter"].map(self.top).fillna(self.gtop)
        df["zone_bot"] = df["batter"].map(self.bot).fillna(self.gbot)
        return add_zone_features(df)


def add_zone_features(df):
    height = (df["zone_top"] - df["zone_bot"]).clip(lower=0.5)
    df["plate_z_norm"] = (df["plate_z"] - df["zone_bot"]) / height
    # signed distance to the zone boundary (ft); negative = inside the zone
    df["dist_x_edge"] = df["plate_x"].abs() - HALF_PLATE_FT
    dz = np.maximum(df["zone_bot"] - BALL_RADIUS_FT - df["plate_z"],
                    df["plate_z"] - df["zone_top"] - BALL_RADIUS_FT)
    df["dist_z_edge"] = dz
    outside = np.sqrt(np.clip(df["dist_x_edge"], 0, None) ** 2 + np.clip(dz, 0, None) ** 2)
    inside = np.maximum(df["dist_x_edge"], dz)
    df["edge_dist"] = np.where((df["dist_x_edge"] <= 0) & (dz <= 0), inside, outside)
    df["in_zone"] = (df["edge_dist"] <= 0).astype(int)
    return df


def split_by_game(df: pd.DataFrame, test_size=0.2, seed=87):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(df, groups=df["game_pk"]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


class Preprocessor:
    """Fit-on-train imputation + encoding.

    mode='tree'   -> numeric NaNs left as-is (LightGBM/XGBoost handle them),
                     categoricals as pandas 'category' with train-fitted levels.
    mode='linear' -> numeric NaNs filled with train medians (plus the
                     is_first_pitch flag already present), one-hot categoricals,
                     standardised with train mean/std.
    """

    def __init__(self, features=ALL_FEATURES, mode="tree", days_cap_q=0.90):
        self.features, self.mode, self.days_cap_q = list(features), mode, days_cap_q

    def fit(self, df: pd.DataFrame):
        self.zone = BatterZone().fit(df)
        df = self.zone.transform(df)
        X = df[self.features]
        self.cat_cols = [c for c in self.features if c in CATEGORICAL]
        self.num_cols = [c for c in self.features if c not in CATEGORICAL]
        if "pitcher_days_since_prev_game" in self.features:
            self.days_cap = float(df["pitcher_days_since_prev_game"].quantile(self.days_cap_q))
        self.medians = X[self.num_cols].median()
        self.levels = {c: sorted(X[c].unique()) for c in self.cat_cols}
        if self.mode == "linear":
            Z = self._linear(df, fit=True)
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        return self

    def _base(self, df):
        if "zone_top" not in df:
            df = self.zone.transform(df)
        X = df[self.features].copy()
        if "pitcher_days_since_prev_game" in X:
            X["pitcher_days_since_prev_game"] = X["pitcher_days_since_prev_game"] \
                .fillna(self.days_cap).clip(upper=self.days_cap)
        return X

    def _linear(self, df, fit=False):
        X = self._base(df)
        X[self.num_cols] = X[self.num_cols].fillna(self.medians)
        parts = [X[self.num_cols].astype(float)]
        for c in self.cat_cols:
            parts.append(pd.get_dummies(pd.Categorical(X[c], categories=self.levels[c]),
                                        prefix=c, dtype=float).set_index(X.index))
        return pd.concat(parts, axis=1)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mode == "linear":
            return (self._linear(df) - self.mu) / self.sd
        X = self._base(df)
        for c in self.cat_cols:
            X[c] = pd.Categorical(X[c], categories=self.levels[c])
        return X
