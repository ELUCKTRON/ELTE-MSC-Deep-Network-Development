# 05 - NumPy Arrays in N Dimensions

> Summary of exercise sheet 05 of Deep Network Development. Not official material.

## What the sheet is about
The last NumPy week before networks: masks over arrays of any rank, turning a mask into coordinates, picking points with one integer array per axis, counting, sorting and searching, and broadcasting used on purpose. The exercises are preprocessing steps that every training pipeline needs (rescaling, standardising, histograms, lookups).

> **Rule (broadcasting algorithm).** Prepend length-1 axes to the shorter shape until both have the same rank. Then per axis: equal lengths are fine; if one is 1 it is virtually repeated; otherwise error. Nothing is physically copied, so it is cheaper than `np.tile`.

> **Warning (growing arrays).** `np.concatenate` / `np.stack` create a new array each time, so doing it in a loop is $O(n^2)$. Collect pieces in a list and concatenate once, or preallocate the final array and write into it.

## Toolbox
- **Masks on N axes:** `(w == k)` has the shape of `w`; reduce with `sum/any/all(axis=...)`, also over a tuple of axes.
- **Mask to coordinates:** `np.nonzero(m)` gives one index array per axis (usable directly as `w[np.nonzero(m)]`); `np.argwhere(m)` gives an $(n, \text{ndim})$ array, one row per point. Both are empty, not errors, when nothing matches.
- **Integer arrays on several axes are zipped, not crossed:** `a[[0, 2], [1, 3]]` picks `a[0,1]` and `a[2,3]`. For all combinations broadcast them: `a[i[:, None], j[None, :]]`. A typical use is one element per row: `a[np.arange(n), cols]`.
- **Counting:** `np.unique(x, return_counts=True)` for arbitrary values; `np.bincount(x.ravel(), minlength=k)` for small non-negative integers in one pass.
- **Sorting and searching:** `np.sort`, `np.argsort` (a permutation that can reorder another array), `np.searchsorted(sorted, v)` (binary search, $O(\log n)$ per value; `side="right"` gives one past the last equal element).

> **Pitfall (advanced indexing returns a copy).** `w[mask]` or `w[idx]` gathers into a new array, so writing into the *result* does not touch `w`. Writing *through* the index (`w[mask] = 0`) does. Chaining basic then advanced indexing on the left of `=` works; advanced then advanced does not.

## Video notebook - a shop chain in arrays
Sales `S` of shape (shops, products), prices `p` (products,), margins `m` (shops,), fixed costs `c` (shops,), a head-office cost $C$.

- **Best seller per shop:** `j = S.argmax(axis=1)`, the amount `S[np.arange(n), j]`, names via an object array `names[j]`, assembled with `np.stack(..., axis=1)`.
- **Total profit:** $\sum_s \big(m_s \sum_j S_{sj} p_j - c_s\big) - C$, i.e. `((S * p) * m[:, None]).sum() - c.sum() - C`. The margin must be made a column, `m[:, None]`, otherwise $(4,3)$ against $(4,)$ fails.
- **Break-even counts:** `np.ceil(c[:, None] / (p * m[:, None])).astype(int)` gives one count per (shop, product).
- **Pairs under a limit:** `np.where(mask)` returns row and column index arrays that pick shop and product names; the first pair comes from `np.unravel_index(mask.argmax(), mask.shape)`.

> **Example.** Two shops, two products: `S = [[10, 0], [2, 5]]`, `p = [4, 10]`, `m = [0.5, 0.2]`. Revenue rows $[40, 0]$ and $[8, 50]$; times the margins: $20$ and $11.6$; gross profit $31.6$ before fixed costs.

## Exercise 5.1 - Min-max scaling
**Task:** map values linearly into $[a, b]$, first globally, then per row, then along any given axis with one code path.

> **Formula (min-max).** $x' = a + (b - a)\dfrac{x - x_{\min}}{x_{\max} - x_{\min}}$

**Method:** compute `lo = x.min(axis=ax, keepdims=True)` and `hi` likewise; the kept length-1 axis lets the same expression broadcast for both `axis=0` and `axis=1`, so no `if` is needed.

> **Example.** Row `[1, 3, 5]` into $[0, 1]$: $(x - 1)/4 = [0, 0.5, 1]$.

## Exercise 5.2 - Standardisation
**Task:** per slice along an axis, subtract the mean and divide by the standard deviation.

> **Formula.** $z = (x - \mu)/\sigma$, with `mu = x.mean(axis=ax, keepdims=True)` and `sd = x.std(axis=ax, keepdims=True)`.

> **Example.** `[2, 4, 6]`: $\mu = 4$, $\sigma = \sqrt{8/3} \approx 1.633$, so $z \approx [-1.22, 0, 1.22]$.

## Exercise 5.3 - Index of first occurrence
**Task:** for every value in `vals` (any shape) return the index of its first occurrence in the 1D `arr`, or a fill value if absent.

- **Efficient:** `order = np.argsort(arr, kind="stable")`, `srt = arr[order]`, `pos = np.searchsorted(srt, vals)`; clip `pos`, check `srt[pos] == vals`, answer `order[pos]` where found, else the fill value. The stable sort makes the leftmost equal element the first occurrence.
- **Broadcasting:** `eq = vals[..., None] == arr` (shape `vals.shape + (n,)`), then `eq.argmax(axis=-1)` guarded by `eq.any(axis=-1)`.

> **Example.** `arr = [7, 3, 7, 1]`, `vals = [7, 5]`: sorted `[1, 3, 7, 7]` with order `[3, 1, 0, 2]`; 7 is found at sorted position 2, so index `order[2] = 0`; 5 lands at position 2, `srt[2] = 7 != 5`, so the fill value.

## Exercise 5.4 - Histogram without `np.histogram`
**Task:** `n_bins` equal-width bins between min and max of an array of any shape; half-open bins except the last, which includes the maximum. Return counts and the $n+1$ edges.

**Methods:**
1. Edges `np.linspace(lo, hi, n + 1)`.
2. Bin index by floor division: `k = ((x - lo) / width).astype(int)`, then `np.minimum(k, n - 1)` to push the maximum into the last bin; counts `np.bincount(k.ravel(), minlength=n)`.
3. Alternatively compare every value with the inner edges (broadcasting), count `True`s per value to get its bin, or count per edge to get a cumulative histogram and take `np.diff`.

> **Example.** `x = [0, 1, 2, 4]`, two bins: edges $[0, 2, 4]$, width 2, indices $[0, 0, 1, 2 \to 1]$, counts $[2, 2]$.

## Extra notebook - building a voxel world
A guided notebook builds a $16 \times 16 \times 48$ block world with only array operations: fill layers by slicing, a terrain height map from `np.sin` on a `np.linspace` grid compared against a height axis (new axis plus broadcasting), grass and water by masks relative to the mean height, trees from `np.full` blocks copied into slices, caves by zeroing slabs, ores via `np.random.choice` masks on every second layer, and random diamonds via `np.random.randint` plus `np.unravel_index`. Its point is the difference between views and copies when you write.

## Graded task - a $96 \times 48 \times 96$ voxel world
- **(a) Block counts in a region:** slice the half-open region, then `np.bincount(region.ravel(), minlength=14)` (every id gets a row, even if absent).
- **(b) Highest and lowest surface per $16 \times 16$ chunk:** solid mask (not air, not water); surface height = top-most solid $y$ via `H - 1 - solid[:, ::-1, :].argmax(axis=1)`; reshape the $(96,96)$ height map to $(6,16,6,16)$ and take `max`/`min` over `axis=(1, 3)`.
- **(c) A hidden hollow cube:** `pts = np.argwhere(w == target)`; corners `pts.min(axis=0)`, `pts.max(axis=0)`; edge `hi - lo + 1`, centre `(lo + hi) // 2`; count gold in the interior slice `lo+1 : hi` on each axis.

## Methods
- Masks over N axes reduced with `axis` tuples.
- `np.nonzero` / `np.argwhere` for coordinates; bounding box by `min`/`max` over points.
- Zipped integer indexing (`a[np.arange(n), j]`) and broadcast index grids.
- `keepdims=True` for axis-agnostic normalisation (min-max, z-score).
- `argsort` + `searchsorted` for lookups; broadcast comparison + guarded `argmax` as the simple alternative.
- Floor-division binning plus `bincount` for histograms.
- Reshape into blocks `(6,16,6,16)` for per-chunk statistics.
