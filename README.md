# Predicting machine failure at factories the model has never seen

A class competition from an Introduction to Machine Learning course, hosted on Codabench.
Each row is one machine inspection: 23 sensor readings and the machine type. The task is to predict the risk of failure.

The twist: the 3,600 training rows come from 18 factories, and the test rows come from 12 **other** factories.
The model has to work in places it has never seen.

**Result:** ROC AUC from 0.651 (Naive Bayes baseline) to 0.7465 in validation and **0.744 on the public leaderboard**, 2nd place at the time of my last submission. Only scikit-learn.

![Validation score of each step](figures/progress.png)

Everything is in [`predictive_maintenance.ipynb`](predictive_maintenance.ipynb), in the order I tried it.

## Three things I found in the data

**1. Most sensors are noise.**
I shuffled one column at a time and watched how much the score dropped. Only about 8 of the 23 sensors mattered.
Keeping just those 8 took the random forest from 0.721 to 0.731.

**2. Sensors work in pairs.**
Failures go from 14% to 66% depending on the combination of two sensors, so looking at one sensor at a time is not enough.

<img src="figures/pairs.png" width="430" alt="Share of failures by level of x10 and x11">

I checked this with boosting: one sensor at a time scored 0.713, pairs 0.736, and no limit 0.734. Pairs are enough.

**3. The median is the wrong guess for a missing value.**
A third of the rows miss at least one of the 8 useful sensors. These sensors have two humps, and the median falls in the valley between them.
Filling each gap from the 15 most similar rows took the forest from 0.733 to 0.739.

![x10 has two humps, x1 has one bell](figures/two_humps.png)

## What did not work

| Idea | What happened | Why, probably |
|---|---|---|
| Use 12 sensors instead of 8 | 0.7308 vs 0.7311 | The extra sensors add noise, not signal |
| Give "missing machine type" its own category | 0.7214 vs 0.7209 | A missing type says nothing about failure |
| Machine type as an input for ExtraTrees | 0.7316 with it, 0.7393 without | It barely helps, and random splits get wasted on it |
| Scale the inputs of the curve model | 0.7365 vs 0.7399 | Rare combinations of curves end up counting as much as common ones (I only tried one penalty for it) |
| A bigger ensemble (forest + ExtraTrees + SVM + boosting) | 0.7409, the forest alone had 0.7390 | Three of the four are tree models and make similar mistakes |
| Add boosting to the final pair | 0.7463 vs 0.7465 | It learns the same sensor pairs as the curve model |

## The final model

The average of two models that work very differently:

```mermaid
flowchart LR
    A["Inspection<br/>23 sensors + machine type"] --> B["Fill gaps from the<br/>15 most similar rows"]
    B --> C["ExtraTrees<br/>8 sensors"]
    B --> D["Curve model<br/>9 sensors"]
    C --> E(("Average"))
    D --> E
    E --> F["Failure risk"]
```

- **ExtraTrees:** 500 trees with random splits.
- **Curve model:** each sensor becomes a smooth curve (splines), the curves are multiplied in pairs, and a penalized logistic regression keeps what matters.

Alone they score 0.7393 and 0.7425. Together: 0.7465.

## Did the validation tell the truth?

Every score above comes from `GroupKFold`: a factory is either completely in training or completely in validation, never both.
I used 6 of the 10 allowed submissions, and each time the local score went up, the leaderboard did too.

| Submission | Model | Local validation | Public leaderboard |
|---|---|---|---|
| 1 | Logistic regression | – | 0.695 |
| 2 | Random forest, 8 best sensors | 0.733 | 0.732 |
| 3 | Forest + SVM + kNN | 0.735 | 0.737 |
| 4 | Better gap filling, four-model ensemble | 0.741 | 0.739 |
| 5 | ExtraTrees + boosting + curve model | 0.746 | 0.743 |
| 6 | ExtraTrees + curve model | 0.7465 | **0.744** |

Submissions 1 to 5 were earlier versions. The notebook reproduces number 6 exactly.

The local score is slightly optimistic, because I chose features and settings on the same folds.
It also moves by about 0.03 from one group of factories to another, so I did not trust differences of 0.001.
When two models were that close, I kept the simpler one.

## Where it still fails

![Final model scored on different kinds of rows](figures/weak_spots.png)

- **Noise bursts.** In 5% of the rows nearly all sensors jump at once. The model is much weaker there (0.635).
- **Missing key sensors.** When one of the two best sensors is missing, filling the gap helps but cannot bring it back (0.711).
- Even on rows with no gaps the score stays around 0.76, so cleaner rows alone would not push it much higher.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook predictive_maintenance.ipynb
```

The data belongs to the course competition, so it is not in this repository.
With `train.csv`, `test.csv` and `sample_submission.csv` in `data/`, the notebook runs in about two minutes and writes `submission.csv`.
