# 06 - Describing a Table

> Summary of exercise sheet 06 of Deep Network Development. Not official material.

## What the sheet is about
A network expects a float matrix with a row for each example, a fixed set of columns, and no empty cell. A real export is not like that: it mixes text and numbers and has empty fields. This week is about reading such a file with NumPy and the `csv` module, exploring it (missing values, counts, summary statistics, histograms, correlation, class balance) and finally encoding it as a network input.

## Reading the file
- Every field of a CSV is text; types, encoding and the "missing" marker must be decided by the reader. Read with `csv.reader` / `csv.DictReader` (it handles quoted delimiters, doubled quotes and newlines inside quotes), opening with `newline=""` and an explicit `encoding="utf-8"`. Plain `line.split(",")` breaks on a quoted comma.
- Two layouts: one array per column (numbers as `float64`, text as a string array) or one float table with categories replaced by integer codes. The latter has the network's shape, but codes are labels, not quantities: averaging them is meaningless.

> **Definition (NaN).** `np.nan` is a float that marks a missing number. It propagates: any sum, mean or weighted sum containing it is NaN, even $\text{NaN} \cdot 0$. One NaN row in training turns the loss and then every weight into NaN.

> **Mistake (testing for NaN).** `x == np.nan` is always False, because NaN is not equal to itself. Use `np.isnan(x)`, which gives an ordinary mask.

## Exploration toolbox
| Question | Expression |
|---|---|
| missing per column / rows with any gap | `np.isnan(T).sum(axis=0)` / `np.isnan(T).any(axis=1).sum()` |
| rows per category (fixed order, zeros visible) | `[(c == name).sum() for name in LEVELS]` |
| statistics ignoring gaps | `np.nanmean`, `np.nanmedian`, `np.nanstd`, `np.nanmin`, `np.nanmax` |
| quartiles | `np.quantile(v, [.25, .5, .75])` |
| mean within a group | `v[(cat == name) & ~np.isnan(v)].mean()` |
| histogram | `np.histogram(v, bins=20, range=(0, 100))` |
| joint histogram | `np.histogram2d(x, y, bins=[5, 5], range=[...])` |
| linear association | `np.corrcoef(x[k], y[k])[0, 1]` |
| class sizes / rate of ones | `np.bincount(label)` / `label[mask].mean()` |

> **Rule (pairwise vs. listwise deletion).** *Listwise*: drop every row with a gap anywhere, then compute (fewer rows, a different population). *Pairwise*: for each statistic keep every row where the columns *it needs* are present. The `nan*` functions do pairwise deletion for a single column.

> **Note (robustness).** Median and quartiles depend only on order, so one absurd value barely moves them; mean, standard deviation, min and max can move a lot. Mean clearly above median signals a long right tail (use a log axis, `np.geomspace` bin edges). `np.std` divides by $n$ (`ddof=0`); `ddof=1` divides by $n - 1$ for a sample estimate.

> **Pitfall (sorting with gaps).** NaNs sort to the end, so `np.sort(v)[-3:]` returns NaNs instead of the largest values. Drop them first, or copy and set them to `-np.inf`. With `argsort`, skip the last `n_missing` positions.

- **Histograms:** `n` bins have `n + 1` edges; bins are half-open except the last, which includes the maximum. Fix `range` from the quantity's definition so plots are comparable and empty bins show. `density=True` makes the *area* 1, useful when comparing classes of different sizes.
- **Shapes to recognise:** symmetric (mean $\approx$ median), right-skewed, two peaks (mixed populations), a spike at one value (often a filled-in default), a tall edge bin (clipping).
- **Correlation** $r \in [-1, 1]$ measures only straight-line agreement: $y = x^2$ on a symmetric range gives $r \approx 0$; one far-away point can flip the sign; and $r$ says nothing about cause.
- **Joint histogram orientation:** `histogram2d(x, y)` puts `x` on the first index, while `pcolormesh(X, Y, C)` draws the first index of `C` vertically. Pass edges as `(y_edges, x_edges)` and check one cell.
- **Plots:** `plt.bar` with `xticks` for categories, `plt.hist`, `plt.scatter` with `s`, `alpha`, `linewidths=0` against overplotting, `plt.subplots(..., sharex=True, sharey=True)` for side-by-side class comparison.

> **Example.** `v = [2, NaN, 6, 4]`: `v.mean()` is NaN; `np.nanmean(v)` $= 4$; `np.isnan(v).sum()` $= 1$. With a second column `w = [1, 3, NaN, 5]`, listwise deletion keeps rows 0 and 3 only, so the listwise mean of `v` is $3$ while the pairwise mean is $4$.

## Video notebook - a passenger table by hand
The video loads a public passenger CSV as one string, removes commas inside quoted names (a workaround the `csv` module makes unnecessary), splits lines, converts chosen columns to floats with empty fields as NaN, maps text categories through small dicts, and splits the float32 array into `inputs` and integer `labels`. Tasks then practise the toolbox: NaN counts per row and column, `nanmin`/`nanmax`/`nanmean` per column, the five oldest via sorting without NaNs, the median by hand (middle value, or mean of the two middle values) and with `np.median`, per-column smallest values with `np.sort(axis=0)`, the fare of the oldest passengers via `argsort`, bar charts of class counts per sex on shared axes, age histograms on a $2 \times 2$ grid, and a scatter of age vs. fare coloured by outcome with a log axis.

## Graded task - a customer register
9000 rows: four numeric columns (three with gaps), three categorical columns, a 0/1 churn label.

1. **(a)** NaN count per numeric column (`np.count_nonzero(np.isnan(num), axis=0)`), then rows per category against the fixed level lists.
2. **(b)** mean, median, population std, min, max per column with the `nan*` functions along `axis=0`; stack to (columns, statistics) and `reshape(-1)` to get the required order.
3. **(c)** grouped means: category mask `&` "present in the averaged column".
4. **(d)** 20-bin histogram over the defined range, a $5 \times 5$ joint histogram (first argument = row), and six pairwise-complete correlations.
5. **(e)** class sizes with `bincount`, majority-class baseline accuracy = largest share, churn rate per plan as the mean of the label, class means per column with `np.nanmean(v[label == c])`.

> **Example (baseline).** Labels with 70 zeros and 30 ones: always predicting 0 is right 70% of the time, so a model must beat 0.70 accuracy to be useful.

## Encoding the table for a network
1. **Text $\to$ one-hot:** one 0/1 column per level, `np.stack([(c == n).astype(np.float32) for n in LEVELS], axis=1)`. Keep the level order fixed.
2. **Gaps $\to$ median imputation:** `np.where(np.isnan(m), np.nanmedian(m, axis=0), m)` (median because skewed columns pull the mean).
3. **Missing indicators:** `np.isnan(m).astype(np.float32)` for each column that had gaps, since missingness itself may predict the label.
4. **Standardise:** $z = (x - \mu)/\sigma$ per column, so that no feature dominates the weighted sums and the gradient steps.
5. `np.concatenate(blocks, axis=1).astype(np.float32)`; check that no NaN is left.

> **Warning (data leakage).** Medians, means and standard deviations must be computed on the training rows only and reused unchanged on validation and test rows.

## Methods
- `csv.DictReader` plus per-column conversion with NaN for empty fields.
- `np.isnan` masks and reductions with `axis` for missing-value reports.
- `nan*` reductions (pairwise deletion); fixed-order category counts.
- Combined masks for grouped statistics and class comparisons.
- `np.histogram` / `np.histogram2d` with explicit `range`; `np.corrcoef` on pairwise-complete rows.
- One-hot, median imputation with indicators, and standardisation to build the input matrix.
