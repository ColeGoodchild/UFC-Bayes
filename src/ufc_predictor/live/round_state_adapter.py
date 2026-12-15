"""Convert completed per-round aggregates into the trained 12-feature schema."""
from __future__ import annotations
from collections import defaultdict
import math

STAT_METRICS = (
    "knockdowns", "sig_str_landed", "sig_str_attempted", "total_str_landed",
    "total_str_attempted", "td_landed", "td_attempted", "sub_attempts", "control_seconds",
)
STATE_FEATURES = (
    "cum_sig_rate_diff", "cum_sig_accuracy_diff", "cum_td_rate_diff", "cum_control_diff",
    "cum_kd_rate_diff", "cum_sub_rate_diff", "cum_total_strike_rate_diff",
    "round_sig_rate_diff", "round_sig_accuracy_diff", "round_td_rate_diff",
    "round_control_diff", "workload_change_diff",
)


class IncompleteRoundState(ValueError):
    pass


def build_round_state_features(observations: list[dict], fighter_a: str, fighter_b: str,
                               round_number: int) -> dict:
    """Build features from complete round-scoped counts through `round_number`.

    This intentionally rejects fight-total counters, partial rounds, missing
    fighter/metric rows, and unequal clocks rather than silently imputing zero.
    """
    if fighter_a == fighter_b or not fighter_a or not fighter_b:
        raise ValueError("fighter_a and fighter_b must be distinct non-empty identifiers")
    if round_number < 1:
        raise ValueError("round_number must be positive")
    values = defaultdict(dict)
    clocks = defaultdict(set)
    for row in observations:
        if row.get("kind") != "cumulative" or row.get("scope") != "round":
            continue
        rnd = int(row["round_number"])
        if rnd > round_number:
            continue
        fighter, metric = str(row.get("fighter", "")), str(row.get("metric", ""))
        if fighter not in (fighter_a, fighter_b) or metric not in STAT_METRICS:
            continue
        if row.get("round_complete") not in (True, 1):
            raise IncompleteRoundState(f"round {rnd} is not marked complete")
        key = (rnd, fighter)
        if metric in values[key]:
            raise IncompleteRoundState(f"duplicate round metric {metric} for {fighter} R{rnd}")
        val = float(row["value"])
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"invalid value for {metric}")
        values[key][metric] = val
        clocks[key].add(int(row["elapsed_seconds"]))

    cumulative = {f: dict.fromkeys(STAT_METRICS, 0.0) | {"seconds": 0.0} for f in (fighter_a, fighter_b)}
    previous_attempt_rate = {f: 0.0 for f in (fighter_a, fighter_b)}
    final_features = None

    def rate(f, stat, scale=1.0):
        return scale * cumulative[f][stat] / max(cumulative[f]["seconds"], 1.0)

    for rnd in range(1, round_number + 1):
        per_round = {}
        durations = []
        for fighter in (fighter_a, fighter_b):
            key = (rnd, fighter)
            missing = [m for m in STAT_METRICS if m not in values[key]]
            if missing:
                raise IncompleteRoundState(f"missing {fighter} R{rnd} metrics: {missing}")
            if len(clocks[key]) != 1:
                raise IncompleteRoundState(f"metrics for {fighter} R{rnd} have mixed elapsed clocks: {sorted(clocks[key])}")
            duration = next(iter(clocks[key]))
            if duration <= 0:
                raise IncompleteRoundState(f"missing completed-round duration for {fighter} R{rnd}")
            durations.append(duration)
            per_round[fighter] = values[key]
        if abs(durations[0] - durations[1]) > 1:
            raise IncompleteRoundState(f"fighter round clocks disagree in R{rnd}: {durations}")
        seconds = float(sum(durations) / 2.0)
        for fighter in (fighter_a, fighter_b):
            for metric in STAT_METRICS:
                cumulative[fighter][metric] += per_round[fighter][metric]
            cumulative[fighter]["seconds"] += seconds

        def current_rate(f, stat, scale=1.0):
            return scale * per_round[f][stat] / seconds
        def accuracy(stats):
            return (stats["sig_str_landed"] + 1.0) / (stats["sig_str_attempted"] + 2.0)
        def control(stats, elapsed):
            return stats["control_seconds"] / max(elapsed, 1.0)

        a, b = fighter_a, fighter_b
        final_features = {
            "cum_sig_rate_diff": rate(a, "sig_str_landed", 300) - rate(b, "sig_str_landed", 300),
            "cum_sig_accuracy_diff": (cumulative[a]["sig_str_landed"] + 1) / (cumulative[a]["sig_str_attempted"] + 2) - (cumulative[b]["sig_str_landed"] + 1) / (cumulative[b]["sig_str_attempted"] + 2),
            "cum_td_rate_diff": rate(a, "td_landed", 900) - rate(b, "td_landed", 900),
            "cum_control_diff": cumulative[a]["control_seconds"] / cumulative[a]["seconds"] - cumulative[b]["control_seconds"] / cumulative[b]["seconds"],
            "cum_kd_rate_diff": rate(a, "knockdowns", 900) - rate(b, "knockdowns", 900),
            "cum_sub_rate_diff": rate(a, "sub_attempts", 900) - rate(b, "sub_attempts", 900),
            "cum_total_strike_rate_diff": rate(a, "total_str_landed", 300) - rate(b, "total_str_landed", 300),
            "round_sig_rate_diff": current_rate(a, "sig_str_landed", 300) - current_rate(b, "sig_str_landed", 300),
            "round_sig_accuracy_diff": accuracy(per_round[a]) - accuracy(per_round[b]),
            "round_td_rate_diff": current_rate(a, "td_landed", 900) - current_rate(b, "td_landed", 900),
            "round_control_diff": control(per_round[a], seconds) - control(per_round[b], seconds),
            "workload_change_diff": (current_rate(a, "sig_str_attempted", 300) - previous_attempt_rate[a]) - (current_rate(b, "sig_str_attempted", 300) - previous_attempt_rate[b]),
        }
        previous_attempt_rate = {f: current_rate(f, "sig_str_attempted", 300) for f in (a, b)}
    return final_features
