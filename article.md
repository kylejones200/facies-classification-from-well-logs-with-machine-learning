# Facies Classification from Well Logs with Machine Learning

*Classifying lithology from GR, NPHI, RHOB, and RT*

---

Facies classification is one of the most routine tasks in petrophysics: given a set of well log curves, assign each depth interval to a lithology category. Sandstone, shale, carbonate, or something more specific to the play. Done by hand, it is slow, inconsistent between interpreters, and impossible to scale across hundreds of wells.

A classifier trained on log curves can replicate what a petrophysicist does, and generalize it across a basin.

## The Log Features

Four standard curves drive most facies classification:

| Curve | Measurement | Key diagnostic |
|---|---|---|
| GR | Natural gamma ray (API) | Low = clean sand or carbonate; High = shale |
| NPHI | Neutron porosity (fraction) | High = porous rock or gas effect |
| RHOB | Bulk density (g/cc) | Low near 2.1 = light hydrocarbons; High near 2.7 = tight or carbonate |
| RT | True resistivity (ohm·m) | High = hydrocarbons or tight rock; Low = brine-saturated |

All four together create a multi-dimensional fingerprint for each facies. Sand looks different from shale on all four curves at once. That is why classifiers trained on all four outperform any single-curve cutoff.

## The Data

A real implementation uses LAS files loaded with `lasio`. Synthetic data is sufficient for prototyping:

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

def make_facies(n_s, gr_mu, gr_s, nphi_mu, nphi_s, rhob_mu, rhob_s, rt_mu, rt_s, label):
    return pd.DataFrame({
        'GR':   np.random.normal(gr_mu, gr_s, n_s).clip(5, 200),
        'NPHI': np.random.normal(nphi_mu, nphi_s, n_s).clip(0, 0.45),
        'RHOB': np.random.normal(rhob_mu, rhob_s, n_s).clip(1.9, 2.75),
        'RT':   np.random.lognormal(rt_mu, rt_s, n_s).clip(0.5, 2000),
        'facies': label,
    })

df_sand = make_facies(int(n*0.35), 35, 15, 0.18, 0.06, 2.25, 0.10, 1.5, 0.8, 'Sand')
df_shale = make_facies(int(n*0.45), 90, 20, 0.30, 0.07, 2.52, 0.08, 0.3, 0.6, 'Shale')
df_carb = make_facies(int(n*0.20), 20, 10, 0.08, 0.04, 2.65, 0.06, 2.5, 0.5, 'Carbonate')
df = pd.concat([df_sand, df_shale, df_carb], ignore_index=True).sample(frac=1, random_state=42)
```

## Training

Random Forest is the right starting point. It handles nonlinear decision boundaries (especially carbonate vs. clean sand on RHOB/NPHI), provides feature importance, and generalizes well without hyperparameter tuning:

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

For real well data, adjacent samples are highly correlated by depth. Train on one well and test on another. Random splitting leaks depth information and overstates accuracy.

## Reading the Results

The confusion matrix shows the most common misclassifications:

```python
cm = confusion_matrix(y_test, preds)
```

Two patterns are common. Sand and Carbonate both have low GR and are separated mainly by NPHI and RHOB. Adding an NPHI-RHOB crossover flag as a derived feature helps. Shale and tight sand both can have low RT and are separated by GR. Depth trend features help there.

## Feature Importance

```python
importances = clf.feature_importances_
for feat, imp in sorted(zip(features, importances), key=lambda x: -x[1]):
    print(f"{feat}: {imp:.3f}")
```

Typical ranking: GR > RT > RHOB > NPHI. GR is the dominant lithology signal. RT separates resistive facies (hydrocarbon-bearing sand, carbonate) from conductive ones (shale, brine sand). RHOB and NPHI refine carbonate identification.

## Quality Control

The NPHI-RHOB crossplot is the standard QC check in petrophysics. Plot each facies separately and verify that predicted classes occupy their expected regions:

```python
fig, ax = plt.subplots(figsize=(7, 7))
for facies_label in le.classes_:
    mask = df['facies'] == facies_label
    ax.scatter(df.loc[mask, 'NPHI'], df.loc[mask, 'RHOB'],
               s=5, alpha=0.4, label=facies_label)
ax.set_xlabel("NPHI (fraction)")
ax.set_ylabel("RHOB (g/cc)")
ax.invert_yaxis()
ax.legend()
```

The sand-shale-carbonate triangle should be visible in NPHI-RHOB space. Points outside their expected cluster are candidates for misclassification or unusual formations worth investigating.

---

The biggest mistake in well log facies classification is testing on the same well you trained on. Adjacent depth samples are correlated. A classifier that memorizes the training well's patterns will look excellent on held-out samples from that well and fail on the next well drilled. A model at 80% accuracy on a held-out well is more useful than one at 95% on the training well.

The second mistake is treating model predictions as ground truth. A "carbonate" point at NPHI > 0.30 is probably wrong. The model is extrapolating outside the physics it was trained on. Flag those predictions and route them to a petrophysicist. The classifier speeds up the workflow. Domain knowledge still owns the interpretation.
