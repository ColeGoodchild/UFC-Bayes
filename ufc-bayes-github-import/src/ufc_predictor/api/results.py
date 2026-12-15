"""Presentation-only outcomes matched by event day and both canonical fighter IDs."""
import pandas as pd


def card_results(predictions, fights):
    output = []
    for row in predictions.to_dict('records'):
        home, away = row['fighter_home_id'], row['fighter_away_id']
        day = pd.Timestamp(row['ufc_event_date']).date()
        matches = fights[
            pd.to_datetime(fights.event_date).dt.date.eq(day)
            & ((fights.fighter_a_id.eq(home) & fights.fighter_b_id.eq(away))
               | (fights.fighter_a_id.eq(away) & fights.fighter_b_id.eq(home)))
        ]
        # Ambiguous matches and unrecorded outcomes must never produce winner badges.
        if len(matches) != 1:
            continue
        fight = matches.iloc[0]
        winner = fight.winner
        if winner in ('A', 'B'):
            winner_id = fight['fighter_a_id' if winner == 'A' else 'fighter_b_id']
            outcome = 'home' if winner_id == home else 'away'
        elif winner in ('draw', 'no_contest', 'cancelled'):
            winner_id, outcome = None, winner
        else:
            continue
        def integer(value, minimum, maximum):
            return int(value) if pd.notna(value) and float(value).is_integer() and minimum <= value <= maximum else None
        output.append(dict(
            provider_event_id=row['provider_event_id'], outcome=outcome,
            winner_id=winner_id,
            winner_name=row['fighter_'+outcome] if winner_id else None,
            method=fight.method if pd.notna(fight.method) else None,
            finish_round=integer(fight.finish_round, 1, 20),
            finish_time_seconds=integer(fight.finish_time_seconds, 0, 1200),
            source_url=fight.fight_url if pd.notna(fight.fight_url) else None,
        ))
    return output
