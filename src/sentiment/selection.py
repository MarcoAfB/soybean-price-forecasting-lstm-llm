"""Mode-independent daily article selection for sentiment extraction."""


SELECTION_POLICY = "stable_first"


def selectDailyArticles(articles, maxNews=20):
    """Select one deterministic prefix while preserving corpus row order.

    The published paper caps each trading day at 20 articles but does not
    identify which articles were retained when the cap was exceeded.  The
    repository's historical artifacts disagree.  A stable prefix is therefore
    the single canonical policy used by every sentiment representation.
    """

    if maxNews < 0:
        raise ValueError("max_news must be non-negative.")
    return list(articles[:maxNews])
