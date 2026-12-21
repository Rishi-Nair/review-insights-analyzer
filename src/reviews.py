"""
Review insights analyzer: what do customers love, and what do they complain about?

Pipeline:
  1. Download (once) and load 23,000+ real women's clothing e-commerce reviews.
  2. Split each review into sentences and tag each sentence with the themes it
     mentions (fit, fabric, colour, price ...) using a transparent keyword map.
  3. Score each sentence's sentiment with VADER, tuned with clothing-specific
     words ("runs small", "see-through", "returned") that generic sentiment
     tools miss.
  4. Roll up to themes: how often each is mentioned, how often it is praised or
     criticised, how much a complaint drags down the star rating, and which
     themes drive returns.
  5. Save charts, CSVs and an auto-written INSIGHTS.md report to outputs/.

Run:  python src/reviews.py
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
RAW_FILE = DATA_DIR / "reviews.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/AFAgarap/ecommerce-reviews-analysis/"
    "master/Womens%20Clothing%20E-Commerce%20Reviews.csv"
)

# A sentence is "positive" or "negative" past these VADER compound cut-offs
# (VADER's own recommended thresholds).
POS_CUTOFF = 0.05
NEG_CUTOFF = -0.05

# Theme -> keywords / phrases. Matched on whole words, case-insensitive.
THEMES: dict[str, list[str]] = {
    "Fit & sizing": [
        "fit", "fits", "fitted", "fitting", "size", "sized", "sizes", "sizing",
        "true to size", "runs small", "runs large", "runs big", "tight", "loose",
        "baggy", "snug", "petite", "xs", "xxs", "too small", "too big",
        "too large", "size up", "size down", "sized up", "sized down",
    ],
    "Fabric & quality": [
        "fabric", "material", "quality", "thin", "thick", "sheer", "see through",
        "see-through", "itchy", "scratchy", "pilling", "pilled", "shrank",
        "shrunk", "seam", "seams", "stitching", "durable", "flimsy", "wrinkle",
        "wrinkles", "wrinkled", "lining", "cheaply made", "well made",
    ],
    "Colour & print": [
        "color", "colors", "colour", "colours", "print", "pattern", "shade",
        "faded", "vibrant", "dye",
    ],
    "Comfort": [
        "comfortable", "comfy", "cozy", "cosy", "comfort", "uncomfortable",
        "stretchy", "stretch", "breathable", "warm",
    ],
    "Cut & length": [
        "length", "long", "short", "hem", "waist", "waistband", "torso",
        "sleeve", "sleeves", "neckline", "bust", "hips", "chest", "shoulders",
        "armholes", "cropped", "boxy", "shapeless",
    ],
    "Look & style": [
        "cute", "gorgeous", "beautiful", "flattering", "unflattering", "stylish",
        "compliments", "elegant", "pretty", "style", "chic", "classy", "frumpy",
        "lovely", "stunning",
    ],
    "Price & value": [
        "price", "priced", "expensive", "worth", "sale", "value", "money",
        "pricey", "cost", "overpriced", "full price", "bargain", "deal",
    ],
    "Photo vs reality": [
        "picture", "pictures", "pictured", "photo", "photos", "online",
        "on the model", "in person", "expected", "looks different",
        "not as shown", "misleading",
    ],
}

# Clothing-specific sentiment that generic VADER misses or under-weights.
# Values use VADER's -4..+4 scale.
DOMAIN_LEXICON = {
    "returned": -1.8, "returning": -1.8, "return": -1.0, "refund": -1.0,
    "thin": -1.0, "flimsy": -2.0, "sheer": -0.6, "itchy": -2.0,
    "scratchy": -2.0, "pilling": -2.0, "pilled": -2.0, "shrank": -2.0,
    "shrunk": -2.0, "boxy": -1.2, "shapeless": -1.8, "frumpy": -2.0,
    "unflattering": -2.2, "baggy": -1.0, "overpriced": -2.0, "tent": -1.2,
    "maternity": -0.8, "wrinkled": -1.2, "snag": -1.2, "snagged": -1.5,
    "flattering": 2.2, "comfy": 2.0, "compliments": 2.0, "cozy": 1.8,
    "staple": 1.2, "versatile": 1.5,
}

# Multi-word complaints that VADER scores as neutral. A sentence containing one
# is always counted as negative.
COMPLAINT_PATTERNS = [
    r"\bruns? (?:very |really |a bit |a little |way )?(?:small|large|big|short|long)\b",
    r"\b(?:way |much |a bit |a little |slightly )?too (?:small|big|large|tight|loose|short|long|wide|boxy|thin|sheer|low|high)\b",
    r"\bsee[- ]through\b",
    r"\bsent (?:it )?back\b",
    r"\bgoing back\b",
    r"\b(?:had|have) to return\b",
    r"\bnot (?:as|like) (?:pictured|shown|the picture|the photo)\b",
    r"\bcheap(?:ly)? (?:made|looking|fabric|material|feel)\b",
    r"\bfell apart\b",
    r"\bsize (?:up|down)\b",
    r"\bsized (?:up|down)\b",
]
_COMPLAINT_RE = re.compile("|".join(COMPLAINT_PATTERNS), re.IGNORECASE)

RETURN_RE = re.compile(
    r"\b(?:returned|returning|return(?:ing)? (?:it|this|them)|sent (?:it |them )?back|"
    r"going back|had to return|will be returned|exchang(?:e|ed))\b",
    re.IGNORECASE,
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _theme_regex(words: list[str]) -> re.Pattern:
    alts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(alts) + r")(?![\w-])", re.IGNORECASE)


THEME_RES = {theme: _theme_regex(words) for theme, words in THEMES.items()}


def make_analyzer() -> SentimentIntensityAnalyzer:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(DOMAIN_LEXICON)
    return analyzer


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]


def themes_in(sentence: str) -> list[str]:
    return [t for t, rx in THEME_RES.items() if rx.search(sentence)]


def sentence_score(sentence: str, analyzer: SentimentIntensityAnalyzer) -> float:
    """VADER compound score, forced negative when a clothing complaint phrase appears."""
    score = analyzer.polarity_scores(sentence)["compound"]
    if _COMPLAINT_RE.search(sentence):
        score = min(score, -0.3)
    return score


def label(score: float) -> str:
    if score >= POS_CUTOFF:
        return "positive"
    if score <= NEG_CUTOFF:
        return "negative"
    return "neutral"


def mentions_return(text: str) -> bool:
    return bool(RETURN_RE.search(text or ""))


@dataclass
class Data:
    reviews: pd.DataFrame
    mentions: pd.DataFrame  # one row per (review, sentence, theme)


def download_data() -> None:
    if RAW_FILE.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL) as resp:
        RAW_FILE.write_bytes(resp.read())


def load_reviews() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, index_col=0)
    df = df.rename(columns={
        "Clothing ID": "item_id", "Age": "age", "Title": "title",
        "Review Text": "text", "Rating": "rating",
        "Recommended IND": "recommended", "Positive Feedback Count": "helpful",
        "Division Name": "division", "Department Name": "department",
        "Class Name": "category",
    })
    df = df.dropna(subset=["text", "department"])
    df = df.drop_duplicates(subset=["item_id", "text"])
    df["review_id"] = np.arange(len(df))
    return df.reset_index(drop=True)


def analyse(df: pd.DataFrame) -> Data:
    analyzer = make_analyzer()
    rows = []
    review_scores, any_neg = [], []
    for rid, text in zip(df["review_id"], df["text"]):
        sentences = split_sentences(text)
        scores = [sentence_score(s, analyzer) for s in sentences]
        review_scores.append(float(np.mean(scores)) if scores else 0.0)
        any_neg.append(any(sc <= NEG_CUTOFF for sc in scores))
        for s, sc in zip(sentences, scores):
            found = themes_in(s)
            for theme in found:
                rows.append((rid, theme, sc, label(sc), s, len(found)))
    df = df.copy()
    df["sentiment"] = review_scores
    df["has_negative"] = any_neg
    df["returned"] = df["text"].map(mentions_return)
    mentions = pd.DataFrame(rows, columns=["review_id", "theme", "score", "label", "sentence", "n_themes"])
    return Data(df, mentions)


def theme_summary(data: Data) -> pd.DataFrame:
    """One row per theme: reach, praise vs complaint, and damage to ratings."""
    df, m = data.reviews, data.mentions
    n = len(df)
    # A review "praises"/"criticises" a theme if any sentence about it does.
    per_review = (
        m.assign(pos=m["label"].eq("positive"), neg=m["label"].eq("negative"))
        .groupby(["theme", "review_id"])[["pos", "neg"]].any()
        .reset_index()
        .merge(df[["review_id", "rating", "recommended", "returned"]], on="review_id")
    )
    overall_rating = df["rating"].mean()
    out = []
    for theme, g in per_review.groupby("theme"):
        neg = g[g["neg"]]
        pos = g[g["pos"]]
        out.append({
            "theme": theme,
            "reviews_mentioning": len(g),
            "pct_of_reviews": len(g) / n * 100,
            "pct_praised": len(pos) / n * 100,
            "pct_criticised": len(neg) / n * 100,
            "net_sentiment": (len(pos) - len(neg)) / len(g) * 100,
            "rating_when_criticised": neg["rating"].mean(),
            "rating_drop": overall_rating - neg["rating"].mean(),
            "recommend_when_criticised": neg["recommended"].mean() * 100,
            "pct_of_returns_citing": (
                neg["returned"].sum() / max(df["returned"].sum(), 1) * 100
            ),
        })
    return (pd.DataFrame(out)
            .sort_values("pct_criticised", ascending=False)
            .reset_index(drop=True))


def complaint_rate_by_department(data: Data, min_size: int = 500) -> pd.DataFrame:
    """% of each department's reviews that criticise each theme."""
    df, m = data.reviews, data.mentions
    neg = (m[m["label"].eq("negative")]
           .drop_duplicates(["review_id", "theme"])
           .merge(df[["review_id", "department"]], on="review_id"))
    counts = neg.groupby(["department", "theme"]).size().unstack(fill_value=0)
    sizes = df.groupby("department").size()
    rate = counts.div(sizes, axis=0) * 100
    keep = sizes[sizes >= min_size].index  # drop tiny departments (e.g. "Trend")
    return rate.loc[rate.index.intersection(keep)]


def department_hotspots(rate: pd.DataFrame, summary: pd.DataFrame,
                        k: int = 3, min_rate: float = 3.0) -> list[tuple]:
    """(department, theme, dept rate, store rate) with the largest ratio to the store average."""
    avg = summary.set_index("theme")["pct_criticised"]
    cells = []
    for dept in rate.index:
        for theme in rate.columns:
            v = rate.loc[dept, theme]
            if v >= min_rate and avg[theme] > 0:
                cells.append((v / avg[theme], dept, theme, v, avg[theme]))
    cells.sort(reverse=True)
    return [c[1:] for c in cells[:k]]


def sentiment_check(df: pd.DataFrame) -> dict:
    """How well does review-level sentiment agree with the star rating?"""
    low = df["rating"] <= 2
    high = df["rating"] >= 4
    return {
        "spearman": df["sentiment"].corr(df["rating"], method="spearman"),
        "mean_sentiment_by_rating": df.groupby("rating")["sentiment"].mean().round(3).to_dict(),
        "pct_low_with_negative": df.loc[low, "has_negative"].mean() * 100,
        "pct_high_with_negative": df.loc[high, "has_negative"].mean() * 100,
    }


def example_quotes(data: Data, theme: str, label_: str, k: int = 2,
                   max_len: int = 140) -> list[str]:
    """Clear-cut short sentences for a theme, for the report.

    Complaints come from 1-2 star reviews and praise from 5 star reviews, so a
    sentence the sentiment model misread is unlikely to be picked.
    """
    m = data.mentions.merge(data.reviews[["review_id", "rating"]], on="review_id")
    stars = m["rating"] <= 2 if label_ == "negative" else m["rating"] == 5
    g = m[(m["theme"] == theme) & (m["label"] == label_) & (m["n_themes"] == 1) & stars]
    g = g[g["sentence"].str.len().between(40, max_len)]
    g = g[~g["sentence"].str.match(r"(?i)^(but|and|so|or)\b")]
    if label_ == "positive":
        g = g[~g["sentence"].str.contains(r"(?i)\bbut\b|\bhowever\b")]
    g = g.sort_values("score", ascending=(label_ == "negative"))
    seen, out = set(), []
    for s in g["sentence"]:
        key = s.lower()[:40]
        if key not in seen:
            seen.add(key)
            out.append(s[0].upper() + s[1:])
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------- charts

INK = "#1f2933"
MUTED = "#6b7280"
NEG_C = "#c2410c"
POS_C = "#0f766e"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors=MUTED)


def chart_love_vs_complain(summary: pd.DataFrame, path: Path) -> None:
    s = summary.sort_values("pct_criticised")
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    y = np.arange(len(s))
    ax.barh(y, -s["pct_criticised"], color=NEG_C, height=0.62, label="Criticised")
    ax.barh(y, s["pct_praised"], color=POS_C, height=0.62, label="Praised")
    for yi, (neg, pos) in enumerate(zip(s["pct_criticised"], s["pct_praised"])):
        ax.text(-neg - 0.8, yi, f"{neg:.0f}%", va="center", ha="right", color=NEG_C, fontsize=9)
        ax.text(pos + 0.8, yi, f"{pos:.0f}%", va="center", ha="left", color=POS_C, fontsize=9)
    ax.set_yticks(y, s["theme"], color=INK)
    ax.axvline(0, color="#9ca3af", lw=0.8)
    lim = max(s["pct_praised"].max(), s["pct_criticised"].max()) + 10
    ax.set_xlim(-lim, lim)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(-lim * 0.5, -0.9, "← criticised", color=NEG_C, ha="center", fontsize=10, weight="bold")
    ax.text(lim * 0.5, -0.9, "praised →", color=POS_C, ha="center", fontsize=10, weight="bold")
    ax.set_ylim(-1.2, len(s) - 0.5)
    ax.set_title("What customers praise and criticise\n% of all reviews with a positive / negative sentence about each theme",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_rating_damage(summary: pd.DataFrame, overall: float, path: Path) -> None:
    s = summary.sort_values("rating_when_criticised", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    y = np.arange(len(s))
    ax.hlines(y, s["rating_when_criticised"], overall, color="#d1d5db", lw=2)
    ax.scatter(s["rating_when_criticised"], y, color=NEG_C, s=55, zorder=3)
    ax.axvline(overall, color=MUTED, ls="--", lw=1)
    ax.text(overall + 0.03, len(s) - 0.6, f"All reviews\n{overall:.2f}★", color=MUTED, fontsize=9)
    for yi, v in enumerate(s["rating_when_criticised"]):
        ax.text(v - 0.05, yi, f"{v:.2f}★", va="center", ha="right", color=NEG_C, fontsize=9)
    ax.set_yticks(y, s["theme"], color=INK)
    ax.set_xlim(2.0, 4.6)
    ax.set_xlabel("Average star rating", color=MUTED)
    ax.set_title("Which complaints hurt the rating most\nAverage stars of reviews that criticise each theme",
                 loc="left", color=INK, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_department_heatmap(rate: pd.DataFrame, order: list[str], path: Path) -> None:
    rate = rate[[t for t in order if t in rate.columns]]
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    im = ax.imshow(rate.values, cmap="Oranges", aspect="auto", vmin=0)
    ax.set_xticks(range(rate.shape[1]), rate.columns, rotation=25, ha="right", color=INK)
    ax.set_yticks(range(rate.shape[0]), rate.index, color=INK)
    vmax = rate.values.max()
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            v = rate.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > vmax * 0.6 else INK)
    ax.set_title("Complaint rate by department: % of reviews criticising each theme",
                 loc="left", color=INK, fontsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- report

def write_report(data: Data, summary: pd.DataFrame, rate: pd.DataFrame,
                 check: dict, path: Path) -> None:
    df = data.reviews
    n = len(df)
    overall = df["rating"].mean()
    returns = int(df["returned"].sum())
    top_complaints = summary.head(5)
    loves = summary.sort_values("pct_praised", ascending=False).head(3)
    return_drivers = summary.sort_values("pct_of_returns_citing", ascending=False).head(3)

    lines = [
        "# Insight report: women's clothing reviews",
        "",
        f"*Auto-generated by `src/reviews.py` from {n:,} reviews. "
        f"Average rating {overall:.2f}★, {df['recommended'].mean()*100:.0f}% would recommend.*",
        "",
        "## Top 5 complaints",
        "",
        "| # | Theme | Reviews criticising it | Avg rating when criticised | Still recommend |",
        "|---|---|---:|---:|---:|",
    ]
    for i, r in enumerate(top_complaints.itertuples(), 1):
        lines.append(f"| {i} | {r.theme} | {r.pct_criticised:.1f}% | {r.rating_when_criticised:.2f}★ "
                     f"| {r.recommend_when_criticised:.0f}% |")
    lines += ["", "**What customers say:**", ""]
    for r in top_complaints.head(3).itertuples():
        for q in example_quotes(data, r.theme, "negative", k=2):
            lines.append(f"- *{r.theme}:* \"{q}\"")
    lines += [
        "",
        "## Top 3 things people love",
        "",
        "| # | Theme | Reviews praising it | Net sentiment |",
        "|---|---|---:|---:|",
    ]
    for i, r in enumerate(loves.itertuples(), 1):
        lines.append(f"| {i} | {r.theme} | {r.pct_praised:.1f}% | {r.net_sentiment:+.0f} |")
    lines += ["", "**What customers say:**", ""]
    for r in loves.itertuples():
        for q in example_quotes(data, r.theme, "positive", k=1):
            lines.append(f"- *{r.theme}:* \"{q}\"")
    lines += [
        "",
        "## What drives returns",
        "",
        f"{returns:,} reviews ({returns/n*100:.1f}%) say the item was or will be returned. "
        "Share of those that also criticise each theme:",
        "",
    ]
    for r in return_drivers.itertuples():
        lines.append(f"- **{r.theme}:** {r.pct_of_returns_citing:.0f}%")
    lines += ["", "## Hotspots by department",
              "", "Where a department's complaint rate is furthest above the average for that theme:", ""]
    for dept, theme, v, avg in department_hotspots(rate, summary):
        lines.append(f"- **{dept}, {theme.lower()}:** {v:.0f}% of reviews criticise it, "
                     f"against {avg:.0f}% across the store")
    lines += [
        "",
        "## How much to trust this",
        "",
        f"- Sentence sentiment averaged per review tracks the star rating "
        f"(Spearman correlation {check['spearman']:.2f}).",
        f"- {check['pct_low_with_negative']:.0f}% of 1-2★ reviews contain at least one negative "
        f"sentence, against {check['pct_high_with_negative']:.0f}% of 4-5★ reviews (happy customers "
        "still mention small gripes).",
        "- Themes come from a keyword map, so a sentence like \"I love the color but it runs small\" "
        "counts against both Colour and Fit. Treat small differences between themes as noise.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    download_data()
    OUT_DIR.mkdir(exist_ok=True)
    df = load_reviews()
    print(f"Loaded {len(df):,} reviews")
    data = analyse(df)
    summary = theme_summary(data)
    rate = complaint_rate_by_department(data)
    check = sentiment_check(data.reviews)

    summary.round(2).to_csv(OUT_DIR / "theme_summary.csv", index=False)
    rate.round(2).to_csv(OUT_DIR / "complaints_by_department.csv")
    chart_love_vs_complain(summary, OUT_DIR / "love_vs_complain.png")
    chart_rating_damage(summary, data.reviews["rating"].mean(), OUT_DIR / "rating_damage.png")
    chart_department_heatmap(rate, list(summary["theme"]), OUT_DIR / "department_heatmap.png")
    write_report(data, summary, rate, check, OUT_DIR / "INSIGHTS.md")

    print(summary.round(1).to_string(index=False))
    print(check)
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
