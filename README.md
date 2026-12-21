# Review Insights Analyzer

**Business question:** an online clothing brand has 22,000+ customer reviews. Nobody has time to read them. What do customers actually complain about, which complaints cost the most, and what should marketing and merchandising do about it?

**Answer in one line:** fit is the most common complaint (1 in 4 reviews) and the top reason for returns, but customers forgive it. The complaints that really cost the brand are about how the clothes *look* on them and the *fabric*: those reviews average about 3.4★ and only 54-60% would still recommend the item.

![What customers praise and criticise, by theme](outputs/love_vs_complain.png)

## What I did

1. **Loaded 22,626 real reviews** of 1,206 clothing items from a women's fashion e-commerce store (rating, recommendation, department and review text).
2. **Split every review into sentences** and tagged each one with the themes it mentions (fit, fabric, colour, price ...) using a transparent keyword map, so every number can be traced back to the words customers used.
3. **Scored each sentence's sentiment** with VADER, tuned for clothing. Generic sentiment tools read "runs small", "see-through" or "I sent it back" as neutral, so those phrases are added as complaints.
4. **Rolled it up by theme:** how often each is praised or criticised, the average star rating when it is criticised, how many of those customers still recommend the item, and how often it shows up in reviews that mention a return.
5. **Auto-wrote an insight report** with the top 5 complaints, top 3 things people love, return drivers, department hotspots and real customer quotes: see **[outputs/INSIGHTS.md](outputs/INSIGHTS.md)**.

## Key findings

| Theme | Reviews criticising it | Avg rating when criticised | Still recommend | Share of return reviews citing it |
|---|---:|---:|---:|---:|
| Fit & sizing | 23% | 3.94★ | 77% | 38% |
| Cut & length | 16% | 3.79★ | 71% | 24% |
| Fabric & quality | 13% | 3.49★ | 60% | 22% |
| Look & style ("unflattering", "frumpy") | 7% | 3.35★ | 54% | 16% |
| Photo vs reality | 4% | 3.47★ | 60% | 8% |

*Store average: 4.18★, 82% recommend. 8.8% of reviews mention returning the item.*

- **Fit is a returns problem, not a brand problem.** It's the most common complaint and is cited in 38% of reviews that mention a return, but 77% of those customers still recommend the item. They like the product; they got the wrong size.
- **Fabric and "unflattering" complaints are the brand problem.** They are rarer but pull the rating down the most and cut recommendations to 54-60%.
- **What people love is how they look.** Half of all reviews praise the look ("so flattering", "got so many compliments"). That is the message for ads, not price: only 7% of reviews mention value at all.

![Average star rating of reviews criticising each theme](outputs/rating_damage.png)

## What a marketing team would do with this

| Finding | Action | KPI |
|---|---|---|
| Fit drives returns but not dislike | Add "runs small / true to size" badges from review data, model height and size worn on every product page, and a size-advice line in the post-purchase email | Return rate, size-related exchanges |
| Fabric complaints hurt ratings most | Show fabric close-ups and "sheer / lined / not lined" notes; flag high-complaint items to the buying team | Avg rating on flagged items, recommend % |
| Customers love how they look | Use customer language ("flattering", "compliments") in ad copy and subject lines; run UGC and review-quote creatives | CTR and conversion vs. current copy |
| Dresses get the most fit and cut complaints | Prioritise fit guides and extra photos for dresses first | Dress return rate |

![Complaint rate by department and theme](outputs/department_heatmap.png)

## Run it yourself

```bash
pip install -r requirements.txt
python src/reviews.py
```

The script downloads the dataset on first run (about 8 MB) and writes to `outputs/`:

- `INSIGHTS.md`: the auto-written insight report with quotes
- `theme_summary.csv`: one row per theme with all the metrics above
- `complaints_by_department.csv`: complaint rate per department and theme
- `love_vs_complain.png`, `rating_damage.png`, `department_heatmap.png`: the charts above

Swap in any CSV with a review text column and a star rating to run it on another brand.

## Tests

```bash
pytest
```

21 tests check sentence splitting, theme tagging (including whole-word matching, so "outfit" doesn't count as "fit"), that clothing complaints such as "runs a little small" score as negative, the theme maths on a hand-built example, and that on real data the sentiment score rises with the star rating.

## How much to trust it

- Sentence sentiment averaged per review tracks the star rating (Spearman correlation 0.53). 88% of 1-2★ reviews contain a negative sentence, against 45% of 4-5★ reviews, because happy customers still mention small gripes.
- Themes come from keywords, so "I love the colour but it runs small" counts as praise for colour and a complaint about fit. That's intended, but small differences between themes are noise.
- A large language model could label themes with more nuance. I chose a keyword map and VADER so the method is fast, free, reproducible and easy to explain to a non-technical stakeholder.

## Tools

Python, pandas, VADER sentiment, matplotlib, pytest.

## Data

*Women's E-Commerce Clothing Reviews*, published on Kaggle by Nick Brooks (anonymised real reviews; company name replaced with "retailer"). Released under CC0: Public Domain. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
