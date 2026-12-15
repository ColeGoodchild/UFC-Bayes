import pandas as pd

def make_matchup_dataset(fights, snapshots):
    fights = fights.copy()
    s = snapshots.copy()

    a = s.rename(columns={"fighter_id":"fighter_a_id"}).add_prefix("a_")
    a = a.rename(columns={"a_fighter_a_id":"fighter_a_id","a_fight_id":"fight_id"})
    b = s.rename(columns={"fighter_id":"fighter_b_id"}).add_prefix("b_")
    b = b.rename(columns={"b_fighter_b_id":"fighter_b_id","b_fight_id":"fight_id"})

    out = fights.merge(a, on=["fight_id","fighter_a_id"], how="left")
    out = out.merge(b, on=["fight_id","fighter_b_id"], how="left")

    a_cols = [c for c in out.columns if c.startswith("a_") and pd.api.types.is_numeric_dtype(out[c])]
    for c in a_cols:
        base = c[2:]
        bc = f"b_{base}"
        if bc in out:
            out[f"diff_{base}"] = out[c] - out[bc]

    out["target"] = (out["winner"] == "A").astype(int)
    return out
