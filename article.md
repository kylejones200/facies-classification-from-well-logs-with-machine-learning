# Facies Classification from Well Logs with Machine Learning

*Using GR, NPHI, RHOB, and RT to classify lithology automatically*

---

Facies classification is one of the most common tasks in petrophysics: given a set of well log curves, assign each depth interval to a lithology category — sandstone, shale, carbonate, or something more specific to the play. Traditionally this is done by hand, which is slow, inconsistent between interpreters, and difficult to scale across hundreds of wells.

Machine learning automates the process. The log curves become features, the lithology labels become targets, and the classifier learns to replicate — and generalize — the pattern that a petrophysicist would recognize.

## The Well Log Features

Four standard curves drive most facies classification:

| Curve | Measurement | Key Diagnostic |
|---|---|---|
| GR | Natural gamma ray (API units) | Low = clean sand/carbonate; High = shale |
| NPHI | Neutron porosity (fraction) | High = porous rock or gas effect |
| RHOB | Bulk density (g/cc) | Low ≈ 2.1 = light hydrocarbons; High ≈ 2.7 = tight/carbonate |
| RT | True resistivity (ohm·m) | High = hydrocarbons or tight rock; Low = brine-saturated |

The combination of these four curves creates a multi-dimensional fingerprint for each facies. Sand looks different from shale on all four curves simultaneously, which is why classifiers trained on all four outperform any single-curve cutoff.

## Generating Synthetic Log Data

A real implementation uses LAS files loaded with `lasio`. For prototyping, synthetic data captures the key statistical signatures:

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

def make_facies(n_samples, gr_mean, gr_std, nphi_mean, nphi_std,
                rhob_mean, rhob_std, rt_loc, rt_scale, label):
    return pd.DataFrame({
        'GR':   np.random.normal(gr_mean, gr_std, n_samples).clip(5, 200),
        'NPHI': np.random.normal(nphi_mean, nphi_std, n_samples).clip(0, 0.45),
        'RHOB': np.random.normal(rhob_mean, rhob_std, n_samples).clip(1.9, 2.75),
        'RT':   np.random.lognormal(rt_loc, rt_scale, n_samples).clip(0.5, 2000),
        'facies': label
    })

# Sand: low GR, moderate NPHI, low-moderate RHOB, high RT
df_sand = make_facies(int(n*0.35), 35, 15, 0.18, 0.06, 2.25, 0.10, 1.5, 0.8, 'Sand')
# Shale: high GR, high NPHI, moderate-high RHOB, low RT
df_shale = make_facies(int(n*0.45), 90, 20, 0.30, 0.07, 2.52, 0.08, 0.3, 0.6, 'Shale')
# Carbonate: low-moderate GR, low NPHI, high RHOB, very high RT
df_carb = make_facies(int(n*0.20), 20, 10, 0.08, 0.04, 2.65, 0.06, 2.5, 0.5, 'Carbonate')

df = pd.concat([df_sand, df_shale, df_carb], ignore_index=True).sample(frac=1, random_state=42)
```

## Training the Classifier

Random Forest is the standard starting point for facies classification. It handles the nonlinear boundaries between facies (especially the carbonate vs. clean sand distinction on RHOB/NPHI), provides feature importance, and generalizes well with default hyperparameters:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

features = ['GR', 'NPHI', 'RHOB', 'RT']
le = LabelEncoder()
y = le.fit_transform(df['facies'])
X = df[features]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
print(classification_report(y_test, preds, target_names=le.classes_))
```

For real well data with depth structure (adjacent samples are correlated), use a temporal cross-validator — train on one well, test on another — rather than random splitting, which leaks depth information.

## Reading the Results

The confusion matrix reveals the most common misclassification patterns:

```python
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Facies Confusion Matrix')
```

Common patterns:
- **Sand vs. Carbonate confusion:** both have low GR; separated mainly by NPHI and RHOB. Adding the NPHI-RHOB crossover as a derived feature often helps.
- **Shale vs. Tight sand confusion:** both can have low RT; separated by GR. Adding depth trend features helps.

## Feature Importance

```python
importances = clf.feature_importances_
for feat, imp in sorted(zip(features, importances), key=lambda x: -x[1]):
    print(f"{feat}: {imp:.3f}")
```

Typical ranking: GR > RT > RHOB > NPHI. GR is the dominant lithology indicator. RT separates resistive facies (hydrocarbon-bearing sand, carbonate) from conductive ones (shale, brine sand). RHOB and NPHI refine the carbonate identification.

## Crossplot Visualization

Before and after classification, the neutron-density (NPHI-RHOB) crossplot is the standard QC plot in petrophysics. Color the points by predicted facies:

```python
fig, ax = plt.subplots(figsize=(7, 7))
colors = {'Sand': 'black', 'Shale': 'gray', 'Carbonate': 'lightgray'}
for facies_label in le.classes_:
    mask = df['facies'] == facies_label
    ax.scatter(df.loc[mask, 'NPHI'], df.loc[mask, 'RHOB'],
               s=5, alpha=0.4, label=facies_label, c=colors[facies_label])
ax.set_xlabel("NPHI (fraction)")
ax.set_ylabel("RHOB (g/cc)")
ax.invert_yaxis()
ax.legend()
ax.set_title("NPHI-RHOB Crossplot by Facies")
```

The Sand-Shale-Carbonate triangle should be visible in the NPHI-RHOB space. Points that do not fall in the expected cluster are candidates for misclassification or unusual formations.

## Key Takeaways

The biggest mistake in well log facies classification is overstating accuracy by testing on the same well you trained on. Adjacent depth samples are highly correlated — a classifier that memorizes the training well's patterns will look excellent on held-out samples from that well and fail on the next well drilled. Always test on a held-out well, preferably from a different part of the field. A model that achieves 80% accuracy on a different well is more useful than one achieving 95% on the training well.

The second biggest mistake is treating the model's predictions as ground truth. Use the NPHI-RHOB crossplot to verify that predictions are physically reasonable. A "carbonate" point with NPHI > 0.30 is probably wrong — the model is extrapolating beyond the training data's physics. Flag these and route them to a petrophysicist for review. The model speeds up the workflow; domain knowledge still owns the interpretation.
