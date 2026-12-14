from math import log2

import polars as pl


def dcg(labels):
    total = 0
    for position, target in enumerate(labels, start=1):
        total += target / log2(position + 1)

    return total


def ndcg_one_feed(scores, targets):
    pairs = sorted(zip(scores, targets), key=lambda pair: (-pair[0], pair[1]))
    ranked_targets = []
    for score, target in pairs:
        ranked_targets.append(target)

    actual_dcg = dcg(ranked_targets)
    ideal_dcg = dcg(sorted(ranked_targets, reverse=True))
    if ideal_dcg == 0:
        return 1.0
    return actual_dcg / ideal_dcg


def ndcg_last_feed(df: pl.DataFrame) -> float:
    """Средний NDCG по последней ленте каждого пользователя."""

    feed_rows = (df.select("user_id", "timestamp", "feed_id")
                 .unique())
    last_feeds = (feed_rows.sort("user_id", "timestamp", "feed_id")
                  .group_by("user_id").last())
    last_candidates = df.join(last_feeds, on="feed_id", how="semi")

    by_feed = last_candidates.group_by("feed_id").agg(
        pl.col("score"),
        pl.col("target"),
    )

    values = []

    for row in by_feed.iter_rows(named=True):
        values.append(ndcg_one_feed(row["score"], row["target"]))

    return sum(values) / len(values)

