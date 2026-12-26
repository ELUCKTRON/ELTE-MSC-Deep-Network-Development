# 03 - NumPy Arrays in One Dimension

> Summary of exercise sheet 03 of Deep Network Development. Not official material.

## What the sheet is about
From this week on the practice works with NumPy. Every task on the sheet is a question about one or two short 1D series (twelve monthly values, or a year of hourly readings), and the rule of the game is: **no Python loops**, express each question as a few whole-array operations.

> **Note (why NumPy is fast).** A list holds references to separate Python objects and is processed one element at a time by the interpreter. An `ndarray` holds raw values of one `dtype` in one contiguous block, and its operations run in compiled code (and can use SIMD instructions). The complexity does not change; the constant factor drops by one to two orders of magnitude. Each Python statement still has overhead, so aim for *few operations on large arrays*.

> **Warning (arrays have fixed size and type).** `np.append` copies the whole array, so never grow an array in a loop; collect in a list or preallocate. Integer dtypes wrap silently on overflow (e.g. `uint8`: $200 \cdot 2 \to 144$); cast to `int64` before squaring or accumulating large values.

## Toolbox used on the sheet
> **Definition (core attributes).** `shape` (length per axis), `dtype` (element type), `ndim` (number of axes), `size` (number of elements). Creation: `np.array`, `np.zeros`, `np.ones`, `np.full`, `np.arange` (step, stop excluded), `np.linspace` (count, both ends included).

- **Ufuncs:** `+ - * / ** %` and comparisons act element by element; a scalar operand is broadcast to every element. `np.maximum(a, 0)` is element-wise, `a.max()` is a reduction.
- **Reductions:** `sum`, `mean`, `min`, `max`, `std`, `argmin`, `argmax` (first position on ties). `np.cumsum` keeps the length (running total).
- **Basic indexing** (ints, slices `a[i:j:k]`) returns a **view**: writing to it writes to the original. Use `.copy()` when you need independence.
- **Advanced indexing** with an integer array `a[[3, 0, 3]]` or a boolean mask `a[a > 0]` returns a **copy**; assigning through it (`a[a < 0] = 0`) still writes into `a`.

> **Rule (combining masks).** Use `&`, `|`, `~`, never `and`/`or`/`not`, and bracket every comparison: `(a > 1) & (a < 5)`. Without brackets `&` binds first and the expression means something else.

> **Pitfall (argmax on an all-False mask).** `np.argmax(mask)` gives the first `True`, but returns 0 when there is none. Guard it: `int(np.argmax(m)) if m.any() else -1`.

## Exercise 3.1 - Two monthly climate series
**Task:** two arrays of length 12 (mean temperature in °C, rainfall in mm) and twenty short questions, each answered with array expressions. Months are numbered 1-12 while indices are 0-11, which is the main source of off-by-one errors.

**Method by question type:**

| Question type | Array expression |
|---|---|
| total, maximum, mean | `r.sum()`, `t.max()`, `t.mean()` |
| per-month formula | arithmetic on whole arrays, e.g. $I = 12R/(T+10)$ |
| compare two months | `t[4] > t[8]` (index = month $-1$) |
| month of the minimum | `t.argmin() + 1` |
| best month inside a season | `s = slice(2, 5)`; `r[s].argmax() + 2 + 1` |
| odd vs. even months | `r[::2].sum()` vs. `r[1::2].sum()` |
| winter (Dec, Jan, Feb) together | integer index `t[[11, 0, 1]]` |
| mean absolute deviation | `np.abs(t - t.mean()).mean()` |
| any / all | `(cond).any()`, `(cond).all()` |
| conditional total | `r[t < 0].sum()` |
| months matching a test | `np.flatnonzero(cond) + 1` |
| count matching | `(r < r.max() / 2).sum()` |

The "no literals" variant asks for named constants plus `np.arange`, e.g. `months = np.arange(1, 13)` and then `months[mask]` instead of adding 1 by hand.

> **Example.** `t = [-3, 1, 6, 12]`, `r = [40, 35, 60, 80]` for four months. Rain in sub-zero months: `r[t < 0].sum()` $= 40$. Months where rain or temperature is above its own mean ($\bar t = 4$, $\bar r = 53.75$): mask `[F, F, T, T]`, so `np.flatnonzero(mask) + 1` gives `[3, 4]`. Warmest of months 1 and 2: `t[[0, 1]].argmax()` $= 1$, which maps back to month 2.

> **Tip (two ways to restrict to a subset).** Either slice or index the subset first and reduce there (then map the local position back), or build a full-length mask for the subset and combine it with the condition: `t[autumn & (r > 50)].max()`. A third trick is to copy the array and overwrite excluded months with $-\infty$ before `argmax`.

## Video notebook - vectorisation in practice
- Multiplying two $400 \times 400$ matrices with triple Python loops takes seconds; `np.matmul` takes milliseconds.
- Counting numbers below $n$ divisible by 3 or 5: `np.count_nonzero((x % 3 == 0) | (x % 5 == 0))` with `x = np.arange(n)`. Looping over a NumPy array element by element gains nothing (it is often slower than a list), because every access goes through the interpreter and creates a NumPy scalar.
- Larger example: rows of three numbers; keep the rows that form a valid triangle (each pair sums to more than the third side, no negatives) with one combined mask, then compute perimeter and Heron's area $\sqrt{s(s-a)(s-b)(s-c)}$ on all valid rows at once.

## Graded task - hourly harbour series
Two aligned arrays of 8760 hourly values (water level, wind speed).

- **(a) Total above a reference level in half-open windows $[i_0, i_1)$:** `(level[i0:i1] - ref).sum()`. Slicing excludes `i1` exactly as required.
- **(b) Count hours meeting two conditions:** `((level >= lo) & (wind <= hi)).sum()` for the AND rows, `((level >= lo) | (wind >= w)).sum()` for the OR rows.
- **(c) First hour strictly above a threshold, or $-1$:** guarded `argmax` on `level > thr`. **Sum at listed hours:** `level[np.array(idx)].sum()` (integer indexing, since the hours are not a range).

> **Example.** `level = [3, 7, 2, 9]`, threshold 5: mask `[F, T, F, T]`, answer 1. Threshold 10: mask all False, `argmax` would say 0, the guard gives $-1$.

## Methods
- Replace loops by ufuncs plus reductions (vectorisation).
- Slices for contiguous ranges, strided slices for every second element.
- Integer-array indexing for arbitrary or wrap-around positions.
- Boolean masks combined with `&`, `|`, `~`, then `.sum()`, `.mean()`, `.any()`, `.all()` or selection.
- `argmin`/`argmax` plus index-to-label mapping (`+ 1` or `np.arange` lookup).
- Guarded `argmax` for "first position satisfying", `np.flatnonzero` for all positions.
