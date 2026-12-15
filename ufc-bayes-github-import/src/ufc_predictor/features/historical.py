from __future__ import annotations
import numpy as np
import pandas as pd

STAT_COLUMNS = [
    "sig_str_landed","sig_str_attempted","total_str_landed",
    "total_str_attempted","td_landed","td_attempted",
    "sub_attempts","knockdowns","control_seconds",
]

def safe_rate(numerator, denominator):
    return np.where(denominator > 0, numerator / denominator, np.nan)

def build_pre_fight_history(fights, stats):
    fights = fights.copy()
    stats = stats.copy()
    fights["event_date"] = pd.to_datetime(fights["event_date"])
    fights = fights.sort_values(["event_date", "fight_id"])

    for c in STAT_COLUMNS:
        if c not in stats:
            stats[c] = np.nan

    stats = stats.merge(
        fights[["fight_id","event_date","fighter_a_id","fighter_b_id","winner"]],
        on="fight_id", how="left", validate="many_to_one"
    )
    stats["win"] = (
        ((stats.fighter_id == stats.fighter_a_id) & (stats.winner == "A")) |
        ((stats.fighter_id == stats.fighter_b_id) & (stats.winner == "B"))
    ).astype(float)

    stats = stats.sort_values(["fighter_id","event_date","fight_id"])
    for c in STAT_COLUMNS + ["win"]:
        stats[f"pre_{c}_sum"] = (
            stats.groupby("fighter_id")[c]
            .transform(lambda s: s.fillna(0).cumsum().shift(1))
        )
    stats["pre_fights"] = stats.groupby("fighter_id").cumcount()

    out = stats[["fight_id","fighter_id","event_date","pre_fights"] +
                [f"pre_{c}_sum" for c in STAT_COLUMNS + ["win"]]].copy()
    out["pre_win_rate"] = safe_rate(out.pre_win_sum, out.pre_fights)
    out["pre_sig_str_accuracy"] = safe_rate(
        out.pre_sig_str_landed_sum, out.pre_sig_str_attempted_sum)
    out["pre_td_accuracy"] = safe_rate(
        out.pre_td_landed_sum, out.pre_td_attempted_sum)
    return out
