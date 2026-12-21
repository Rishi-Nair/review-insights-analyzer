import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import reviews as r  # noqa: E402


@pytest.fixture(scope="module")
def analyzer():
    return r.make_analyzer()


def test_split_sentences():
    assert r.split_sentences("Love it! Runs small. Would buy again?") == [
        "Love it!", "Runs small.", "Would buy again?"]
    assert r.split_sentences("") == []


@pytest.mark.parametrize("sentence, theme", [
    ("It runs small, size up.", "Fit & sizing"),
    ("The fabric is see-through.", "Fabric & quality"),
    ("Gorgeous colour in person", "Colour & print"),
    ("So comfy I live in it", "Comfort"),
    ("The sleeves were too long", "Cut & length"),
    ("Got so many compliments", "Look & style"),
    ("Worth the full price", "Price & value"),
    ("Looks nothing like the picture", "Photo vs reality"),
])
def test_themes_detected(sentence, theme):
    assert theme in r.themes_in(sentence)


def test_themes_match_whole_words_only():
    # "fit" must not match inside "outfit"; "size" not inside "oversized"
    assert r.themes_in("Great outfit, very oversized") == []


@pytest.mark.parametrize("sentence", [
    "It runs a little small.",
    "Way too big in the shoulders.",
    "Sadly it is see through.",
    "I sent it back the next day.",
    "Cheaply made and fell apart.",
])
def test_clothing_complaints_are_negative(analyzer, sentence):
    assert r.label(r.sentence_score(sentence, analyzer)) == "negative"


@pytest.mark.parametrize("sentence", [
    "So flattering and comfy!",
    "I love this dress, fits perfectly.",
])
def test_praise_is_positive(analyzer, sentence):
    assert r.label(r.sentence_score(sentence, analyzer)) == "positive"


def test_mentions_return():
    assert r.mentions_return("Unfortunately I returned it")
    assert r.mentions_return("this one is going back")
    assert not r.mentions_return("I will definitely buy this again")


def _toy():
    reviews = pd.DataFrame({
        "review_id": [0, 1, 2, 3],
        "text": [
            "Love the colour. It runs small and I returned it.",
            "Fabric is so soft and the fit is perfect.",
            "The fabric is thin and cheaply made.",
            "Nice.",
        ],
        "rating": [2, 5, 1, 4],
        "recommended": [0, 1, 0, 1],
        "department": ["Tops", "Tops", "Dresses", "Dresses"],
    })
    return r.analyse(reviews)


def test_theme_summary_on_toy_data():
    data = _toy()
    assert data.reviews["returned"].tolist() == [True, False, False, False]
    s = data.mentions.set_index(["review_id", "theme"])["label"]
    assert s[(0, "Fit & sizing")] == "negative"
    assert s[(0, "Colour & print")] == "positive"
    assert s[(2, "Fabric & quality")] == "negative"

    summary = r.theme_summary(data).set_index("theme")
    fabric = summary.loc["Fabric & quality"]
    assert fabric["reviews_mentioning"] == 2
    assert fabric["pct_criticised"] == pytest.approx(25.0)
    assert fabric["pct_praised"] == pytest.approx(25.0)
    assert fabric["rating_when_criticised"] == 1
    # the only return cites fit
    assert summary.loc["Fit & sizing", "pct_of_returns_citing"] == pytest.approx(100.0)


def test_department_complaint_rates():
    rate = r.complaint_rate_by_department(_toy(), min_size=1)
    assert rate.loc["Tops", "Fit & sizing"] == pytest.approx(50.0)
    assert rate.loc["Dresses", "Fabric & quality"] == pytest.approx(50.0)


@pytest.mark.skipif(not r.RAW_FILE.exists(), reason="dataset not downloaded")
def test_sentiment_tracks_star_rating_on_real_data():
    df = r.load_reviews().sample(3000, random_state=0)
    data = r.analyse(df)
    check = r.sentiment_check(data.reviews)
    assert check["spearman"] > 0.4
    means = check["mean_sentiment_by_rating"]
    assert means[1] < means[3] < means[5]
