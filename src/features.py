"""Build one feature row per (user, cutoff), using only events before the cutoff."""

import pandas as pd

WINDOW_DAYS = 7          # main window; must fit in the 10 days of history before 11 Oct
MAX_RECENCY_DAYS = 10    # longest gap we can observe at every cutoff (11 Oct has 10 days)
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


def recency_feature(events, cutoff):
    """Days since each user's last event, capped at MAX_RECENCY_DAYS so every cutoff can see it."""
    recent = events_in_window(events, cutoff, MAX_RECENCY_DAYS)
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


def features_at_cutoff(events, user_ids, cutoff):
    """Build the full feature row for each user in `user_ids` at one cutoff."""
    cutoff = pd.Timestamp(cutoff)
    window = events_in_window(events, cutoff, WINDOW_DAYS)

    table = pd.DataFrame(index=pd.Index(user_ids, name="userId"))
    # Users with no event in the window had zero activity, not missing activity.
    table = table.join(activity_features(window)).fillna(0)
    intent = count_pages(window, list(INTENT_PAGES)).rename(columns=INTENT_PAGES)
    table = table.join(intent).fillna(0)

    rate_counts = count_pages(window, list(RATE_PAGES)).reindex(table.index, fill_value=0)
    for page, column in RATE_PAGES.items():
        table[column] = rate_counts[page] / (table["songs"] + 1)  # +1 avoids dividing by zero

    recency = recency_feature(events, cutoff).reindex(table.index)
    table["days_since_last_event"] = recency.fillna(MAX_RECENCY_DAYS)
    table = table.join(account_features(events, cutoff, window))
    return table[FEATURE_COLUMNS]


def build_feature_table(events, labels):
    """Features for every (user, cutoff) row of the labels table, with the churn label attached."""
    tables = []
    for cutoff, rows in labels.groupby("cutoff"):
        features = features_at_cutoff(events, rows["userId"], cutoff)
        features = features.reset_index()
        features["cutoff"] = cutoff
        features["churn"] = rows["churn"].to_numpy()  # same user order as rows["userId"]
        tables.append(features)
    return pd.concat(tables, ignore_index=True)


def build_test_features(test_events):
    """Features at the test cutoff for every real test user (the anonymous id is left out)."""
    real_users = test_events.loc[test_events["userId"] != ANONYMOUS_TEST_ID, "userId"].unique()
    features = features_at_cutoff(test_events, real_users, TEST_CUTOFF)
    return features.reset_index()
