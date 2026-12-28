# Football xG

How likely is a shot to become a goal? This is a shot-level expected goals (xG) model, trained on StatsBomb open data and tested against StatsBomb's own xG on matches the model never saw.

**Result so far:** log loss 0.270 on 792 held-out matches, against 0.262 for StatsBomb. The model comes close, and StatsBomb is still ahead.

| Model | Log loss | Brier score | AUC |
|---|---|---|---|
| Average goal rate only | 0.3281 | 0.0911 | 0.500 |
| Logistic regression: distance and angle | 0.2907 | 0.0828 | 0.745 |
| **Logistic regression: with shot context** | **0.2702** | **0.0771** | **0.794** |
| StatsBomb xG (benchmark) | 0.2621 | 0.0748 | 0.811 |

Lower is better for log loss and Brier score. Test set: 20,141 shots.

![Predicted xG against observed goal rate for each model](reports/figures/phase3_reliability.png)

The orange line is the current model. When it says a chance is worth 0.39 xG, about 39% of those shots are scored.

## How it works

- **Data:** 99,682 shots from 3,960 matches in men's and women's football. Penalties and direct corners are left out.
- **Features:** distance, angle, body part, technique, shot type, play pattern, assist type, and flags such as first-time shot, under pressure and one-on-one.
- **Split by match:** shots from one match are never in both the training and test sets.
- **No leakage:** fields that describe what happened after the shot are left out. StatsBomb's xG is only a benchmark, never a feature.
- **No resampling:** goals are not oversampled or reweighted, because that breaks the probabilities.

## Limits

- The model does not use the positions of the goalkeeper and defenders yet.
- There are no confidence intervals on the gap to StatsBomb yet.
- The "lob" label may be partly applied with hindsight, which would flatter the model on those shots.

## Next steps

1. Goalkeeper and defender positions from StatsBomb freeze frames
2. Gradient boosting with calibration
3. Confidence intervals, and a test on a competition the model has not seen

Full plan: [docs/PLAN.md](docs/PLAN.md). Full results and notes: [reports/results.md](reports/results.md).

## Run it

Python 3.11 or later. Run these from the repository root. The first step downloads events for about 4,000 matches.

```bash
pip install -r requirements.txt
python -m src.load       # download StatsBomb open data
python -m src.shots      # build the shot table
python -m src.train      # fit the models
python -m src.evaluate   # score them against StatsBomb xG
pytest                   # run the tests
```

## Data credit

Data provided by [StatsBomb](https://statsbomb.com) via their free open data repository, https://github.com/hudl/open-data.

![StatsBomb](https://raw.githubusercontent.com/hudl/open-data/master/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)
