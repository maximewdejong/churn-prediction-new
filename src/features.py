"""Build one feature row per (user, cutoff), using only events before the cutoff."""

import pandas as pd

WINDOW_DAYS = 7          # main window; must fit in the 10 days of history before 11 Oct
MAX_RECENCY_DAYS = 10    # longest gap we can observe at every cutoff (11 Oct has 10 days)
HISTORY_DAYS = 20        # longest history every cutoff has when the first cutoff is 21 Oct
WEEK_DAYS = 7
TEST_CUTOFF = "2018-11-20"
ANONYMOUS_TEST_ID = "1261737"  # logged-out bucket, predicted 0 (see DECISION_LOG.md)
FEATURE_EVENT_COLUMNS = ["userId", "time", "page", "level", "registration", "sessionId"]

# Pages turned into "per song" rates: they tell how a listening session felt.
RATE_PAGES = {
    "Thumbs Up": "thumbs_up_per_song",
    "Thumbs Down": "thumbs_down_per_song",
    "Roll Advert": "adverts_per_song",
    "Error": "errors_per_song",
    "Add to Playlist": "playlist_adds_per_song",
    "Add Friend": "friend_adds_per_song",
}
# Pages kept as raw counts: visiting them at all signals an intention.
INTENT_PAGES = {
    "Downgrade": "downgrade_visits",
    "Submit Downgrade": "downgrades_submitted",
    "Upgrade": "upgrade_visits",
    "Help": "help_visits",
    "Settings": "settings_visits",
}

COUNT_COLUMNS = ["songs", "active_days", "sessions"] + list(INTENT_PAGES.values())
FEATURE_COLUMNS = (
    COUNT_COLUMNS
    + ["days_since_last_event"]
    + list(RATE_PAGES.values())
    + ["paid", "plan_changed", "days_since_registration"]
)
# Extra features that need HISTORY_DAYS of history (so only with cutoffs from 21 Oct on).
HISTORY_COUNT_COLUMNS = ["downgrades_submitted_20d", "upgrades_submitted_20d"]
HISTORY_COLUMNS = ["songs_week_over_week", "plan_changed_20d"] + HISTORY_COUNT_COLUMNS

# Users only ever reach "Cancel" from these pages (notebook 05), so they are churn "triggers".
TRIGGER_PAGES = ["Downgrade", "Settings", "Roll Advert", "Thumbs Down"]
TRIGGER_RATES_UNTIL = "2018-10-21"  # estimate trigger rates only before the first training cutoff
TRIGGER_COLUMNS = ["trigger_risk", "adverts", "thumbs_down"]

# Feature set versions (v1 = notebooks 02-03, v2/v3 = notebook 04, v4 = notebook 05).
FEATURE_VERSIONS = {
    "v1: 7-day window": {"window_days": 7, "recency_days": 10,
                         "with_history": False, "with_triggers": False},
    "v2: 14-day window": {"window_days": 14, "recency_days": 14,
                          "with_history": False, "with_triggers": False},
    "v3: 14-day window + history": {"window_days": 14, "recency_days": 14,
                                    "with_history": True, "with_triggers": False},
    "v4: 14-day window + triggers": {"window_days": 14, "recency_days": 14,
                                     "with_history": False, "with_triggers": True},
}


def feature_columns(with_history=False, with_triggers=False, **other_settings):
    """List of model features for a version; extra settings (window sizes) are ignored here."""
    columns = list(FEATURE_COLUMNS)
    if with_history:
        columns += HISTORY_COLUMNS
    if with_triggers:
        columns += TRIGGER_COLUMNS
    return columns


def cancel_rates(events, until=TRIGGER_RATES_UNTIL):
    """For each trigger page, the share of visits directly followed by "Cancel" (events before `until`)."""
    early = events[events["time"] < pd.Timestamp(until)].sort_values(["userId", "time"])
    next_page = early.groupby("userId")["page"].shift(-1)
    followed_by_cancel = (next_page == "Cancel").groupby(early["page"]).mean()
    return followed_by_cancel.reindex(TRIGGER_PAGES)


def trigger_features(window, trigger_rates):
    """Expected chance of reaching Cancel from recent trigger-page visits, plus two raw counts."""
    counts = count_pages(window, TRIGGER_PAGES)
    # Each visit to a trigger page is a "chance" to cancel; weight it by how often it leads there.
    risk = (counts * trigger_rates).sum(axis=1)
    return pd.DataFrame({"trigger_risk": risk, "adverts": counts["Roll Advert"],
                         "thumbs_down": counts["Thumbs Down"]})


def events_in_window(events, cutoff, days):
    """Keep the events in the `days` days just before the cutoff (cutoff excluded)."""
    start = cutoff - pd.Timedelta(days=days)
    return events[(events["time"] >= start) & (events["time"] < cutoff)]


def count_pages(window, pages):
    """Count visits per user to each page in `pages`; pages nobody visited become 0 columns."""
    selected = window[window["page"].isin(pages)]
    counts = pd.crosstab(selected["userId"], selected["page"])
    return counts.reindex(columns=pages, fill_value=0)


def activity_features(window):
    """Songs played, distinct active days and distinct sessions per user in the window."""
    songs = (window["page"] == "NextSong").groupby(window["userId"]).sum()
    active_days = window["time"].dt.floor("D").groupby(window["userId"]).nunique()
    sessions = window["sessionId"].groupby(window["userId"]).nunique()
    return pd.DataFrame({"songs": songs, "active_days": active_days, "sessions": sessions})


def recency_feature(events, cutoff, recency_days=MAX_RECENCY_DAYS):
    """Days since each user's last event, looking back at most `recency_days` days."""
    recent = events_in_window(events, cutoff, recency_days)
    last_event = recent.groupby("userId")["time"].max()
    return (cutoff - last_event).dt.total_seconds() / 86400


def account_features(events, cutoff, window):
    """Paid at cutoff (last known plan), plan change in the window, and days since registration."""
    history = events[events["time"] < cutoff].sort_values("time")
    last_level = history.groupby("userId")["level"].last()
    registration = history.groupby("userId")["registration"].first()
    levels_in_window = window.groupby("userId")["level"].nunique()

    account = pd.DataFrame({"paid": (last_level == "paid").astype(int)})
    account["plan_changed"] = (levels_in_window.reindex(account.index, fill_value=1) > 1).astype(int)
    account["days_since_registration"] = (cutoff - registration).dt.days
    return account


def history_features(events, cutoff):
    """Week-over-week listening trend, and plan changes over the last HISTORY_DAYS days."""
    last_week = events_in_window(events, cutoff, WEEK_DAYS)
    two_weeks = events_in_window(events, cutoff, 2 * WEEK_DAYS)
    songs_last_week = (last_week["page"] == "NextSong").groupby(last_week["userId"]).sum()
    songs_two_weeks = (two_weeks["page"] == "NextSong").groupby(two_weeks["userId"]).sum()
    songs_week_before = songs_two_weeks.sub(songs_last_week, fill_value=0)

    history = events_in_window(events, cutoff, HISTORY_DAYS)
    submitted = count_pages(history, ["Submit Downgrade", "Submit Upgrade"])
    table = pd.DataFrame({
        # Two full weeks contain the same weekdays, so this ratio is weekday-safe. +1 avoids /0.
        "songs_week_over_week": (songs_last_week.reindex(songs_two_weeks.index, fill_value=0) + 1)
                                / (songs_week_before + 1),
        "plan_changed_20d": (history.groupby("userId")["level"].nunique() > 1).astype(int),
    })
    table["downgrades_submitted_20d"] = submitted["Submit Downgrade"]
    table["upgrades_submitted_20d"] = submitted["Submit Upgrade"]
    return table


def features_at_cutoff(events, user_ids, cutoff, window_days=WINDOW_DAYS, recency_days=MAX_RECENCY_DAYS,
                       with_history=False, with_triggers=False, trigger_rates=None):
    """Build the full feature row for each user in `user_ids` at one cutoff."""
    cutoff = pd.Timestamp(cutoff)
    window = events_in_window(events, cutoff, window_days)

    table = pd.DataFrame(index=pd.Index(user_ids, name="userId"))
    # Users with no event in the window had zero activity, not missing activity.
    table = table.join(activity_features(window)).fillna(0)
    intent = count_pages(window, list(INTENT_PAGES)).rename(columns=INTENT_PAGES)
    table = table.join(intent).fillna(0)

    rate_counts = count_pages(window, list(RATE_PAGES)).reindex(table.index, fill_value=0)
    for page, column in RATE_PAGES.items():
        table[column] = rate_counts[page] / (table["songs"] + 1)  # +1 avoids dividing by zero

    recency = recency_feature(events, cutoff, recency_days).reindex(table.index)
    table["days_since_last_event"] = recency.fillna(recency_days)
    table = table.join(account_features(events, cutoff, window))
    if with_history:
        # No events in the history window: no change, no submissions, steady trend (1).
        table = table.join(history_features(events, cutoff)).fillna(0)
        table["songs_week_over_week"] = table["songs_week_over_week"].replace(0, 1)
    if with_triggers:
        table = table.join(trigger_features(window, trigger_rates)).fillna(0)
    return table[feature_columns(with_history, with_triggers)]


def build_feature_table(events, labels, **version):
    """Features for every (user, cutoff) row of the labels table, with the churn label attached."""
    tables = []
    for cutoff, rows in labels.groupby("cutoff"):
        features = features_at_cutoff(events, rows["userId"], cutoff, **version)
        features = features.reset_index()
        features["cutoff"] = cutoff
        features["churn"] = rows["churn"].to_numpy()  # same user order as rows["userId"]
        tables.append(features)
    return pd.concat(tables, ignore_index=True)


def build_test_features(test_events, **version):
    """Features at the test cutoff for every real test user (the anonymous id is left out)."""
    real_users = test_events.loc[test_events["userId"] != ANONYMOUS_TEST_ID, "userId"].unique()
    features = features_at_cutoff(test_events, real_users, TEST_CUTOFF, **version)
    return features.reset_index()
