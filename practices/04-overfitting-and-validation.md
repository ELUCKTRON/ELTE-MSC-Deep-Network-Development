# 04 - NumPy Arrays in Two Dimensions

> Summary of exercise sheet 04 of Deep Network Development. Not official material.

## What the sheet is about
The NumPy work moves from one axis to several. The recurring skill is to **predict the shape** of every intermediate result: which axis an index removes, which axis a reduction removes, and how two differently shaped operands line up. Typical deep-learning data is multidimensional anyway: a table is `(examples, features)`, a colour image `(height, width, 3)`, a batch of feature maps `(batch, channels, h, w)`.

> **Definition (memory layout).** Elements sit in one flat block in row-major order (last axis fastest). `strides` gives the byte step per axis, so `a[i, j]` lives at `i*strides[0] + j*strides[1]`. Reshape and transpose only change shape and strides, which is why they are usually **views**.

## Toolbox
> **Rule (index vs. slice).** An integer index removes its axis, a slice keeps it, even with length 1. For `b` of shape $(2,3)$: `b[1, :]` is $(3,)$ but `b[1:2, :]` is $(1,3)$.

> **Rule (reductions with `axis`).** The named axis disappears: for shape $(2,3)$, `sum(axis=0)` gives $(3,)$ (one value per column), `sum(axis=1)` gives $(2,)$. `keepdims=True` keeps it with length 1 so it broadcasts back, e.g. `m - m.mean(axis=1, keepdims=True)`. `axis` can also be a tuple.

> **Rule (broadcasting).** (1) Pad the shorter shape with 1s **on the left**. (2) Compare axis by axis: equal, or one of them is 1 (it stretches). Otherwise `ValueError`. So $(240,360)$ with $(360,)$ works per column; per row needs `v[:, None]`, i.e. $(240,1)$.

- `reshape(-1, k)` lets NumPy infer one length; `x[None, :]` / `x[:, None]` add a length-one axis.
- `argmax` without `axis` returns a **flat** index; `np.unravel_index(i, shape)` turns it into `(row, col)`, `np.ravel_multi_index` goes back.
- Matrix product `A @ B`: $`(m,k)\,@\,(k,n) \to (m,n)`$, entry $[i,j] = \sum_t A_{it} B_{tj}$. Element-wise `*` is a different operation with broadcasting rules.
- Integer arrays on two axes pick element pairs: `a[[1, 0], [2, 2]]` selects `a[1,2]` and `a[0,2]`.

> **Pitfall (argmax inside a slice).** A position found in `grid[:, c0:c1]` is relative to the slice. Add `c0` back to the column before reporting a position in the full grid.

## Video notebook - a Sudoku board class
A $9 \times 9$ `uint8` board (0 = empty) with `can_place(r, c, num)` and `place((r, c), num)`.

1. The cell must be empty; `num` must not occur in row `r` (`board[r, :]`), column `c` (`board[:, c]`) or the $3 \times 3$ block.
2. The block can be sliced as `board[3*(r//3):3*(r//3)+3, 3*(c//3):3*(c//3)+3]`, or via a **block view** `B = board.reshape(3, 3, 3, 3)` whose axes are (block row, row in block, block column, column in block): the block is `B[r//3, :, c//3, :]`. The view shares memory, so it always reflects the current board.
3. Extras: numbers per block `np.count_nonzero(B, axis=(1, 3))` $\to (3,3)$; chosen rows `board[idx, :]`; columns containing `num` via the mask `(board == num).any(axis=0)` used on axis 1.

> **Example.** After placing 7 at $(4, 5)$, `can_place(4, 0, 7)` is false (same row), `can_place(3, 3, 7)` is false (same middle block), `can_place(0, 0, 7)` is true.

## Exercise 4.1 - Five years of monthly climate data
**Task:** temperature and rainfall arrays of shape $(5, 12)$ (year, month); seven questions.

| Question | Method |
|---|---|
| overall record | `t.max()` |
| mean of a season per year | `t[:, 3:10].mean(axis=1)` $\to (5,)$ |
| driest winter month in total | `r[:, [11, 0, 1]].sum(axis=0)`, `argmin`, map back through `[12, 1, 2]` |
| last month above a threshold per year | reverse the months: `11 - (t[:, ::-1] > x).argmax(axis=1)`, then $+1$ |
| count of cold and dry months per year | `((t < a) & (r < b)).sum(axis=1)` |
| coldest month among wet ones | set non-wet entries to $+\infty$ in a copy, `unravel_index(argmin, shape)` |
| biggest average warm-up | `np.diff(t, axis=1).mean(axis=0).argmax() + 2` |

> **Example.** `t = [[1, 9, 4], [2, 8, 7]]` and threshold 5. Reversed rows `[4, 9, 1]` and `[7, 8, 2]`; the first value above 5 is at reversed position 1 and 0, so original positions $2 - 1 = 1$ and $2 - 0 = 2$.

## Exercises 4.2 - 4.4
- **Palette image decoding:** `image` is $(h, w)$ of colour indices, `palette` is $(n, 3)$. Integer-array indexing does it in one step: `palette[image]` has shape $(h, w, 3)$, since each index is replaced by its row of the palette.
- **One-hot encoding:** three equivalent ways. (i) `out = np.zeros((len(y), n)); out[np.arange(len(y)), y] = 1` (paired indices on both axes). (ii) `np.eye(n)[y]` (pick rows of the identity). (iii) broadcasting: `(y[:, None] == np.arange(n)).astype(float)`.
- **Multi-class accuracy:** predicted class is `probs.argmax(axis=1)`; accuracy is `(pred == y).mean()`. Alternative: compare one-hot versions row-wise.

> **Example.** `y = [2, 0]`, `probs = [[.1, .3, .6], [.2, .5, .3]]`: predictions `[2, 1]`, accuracy $1/2$. One-hot of `y` with $n = 3$: `[[0,0,1],[1,0,0]]`.

## Graded task - a $240 \times 360$ grid
- **(a) Window sums:** half-open window `grid[r0:r1, c0:c1].sum()`.
- **(b) Maxima:** column of a row's maximum `grid[r].argmax()`; maximum inside a column band: `unravel_index` on the band's own shape, add `c0`, then convert to a flat index `row * 360 + col`.
- **(c) Per-column offsets:** `grid - offsets` broadcasts $(360,)$ as $(1,360)$, exactly one offset per column. No loop, no reshape.
- **(d) Matrix product entries:** `left @ right` with $`(48,36)\,@\,(36,52) \to (48,52)`$; read `[i, j]`.

> **Mistake.** Transposing an operand just to make shapes "fit" usually computes a different product. Check the intended order first.

## Methods
- Shape bookkeeping: integer index drops an axis, slice keeps it.
- Reductions with `axis` (and `keepdims`) for per-row / per-column statistics.
- Reshape into a block view `(3,3,3,3)` and reduce over a tuple of axes.
- Broadcasting with left-padding and explicit `[:, None]`.
- Flat vs. multi-index via `unravel_index`, offset correction for slices.
- Reversed slicing plus `argmax` for "last position satisfying".
- Lookup tables via integer indexing (`palette[image]`, `np.eye(n)[y]`).
- `argmax(axis=1)` plus mean of matches for accuracy; `@` for matrix products.
