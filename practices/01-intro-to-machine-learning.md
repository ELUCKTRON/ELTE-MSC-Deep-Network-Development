# 01 - Python Fundamentals and the Cost of Containers

> Summary of exercise sheet 01 of Deep Network Development. Not official material.

## What the sheet is about
The first practice is a Python refresher. The exercises are small, but the real lesson is cost: two programs can give the same answer while one of them is linear and the other quadratic. Picking the wrong container never raises an error, it only makes the code crawl once the input is large.

> **Note (how Python runs code).** Source is parsed first (a `SyntaxError` stops everything before any line runs), then compiled to bytecode, then executed instruction by instruction by the interpreter. Type checks happen only at execution time, so a bad line inside a branch that never runs stays silent.

> **Definition (dynamic vs. strong typing).** *Dynamic*: a name is just a reference and may point to objects of any type over time. *Strong*: Python does not silently convert operands, so `1 + "1"` is a `TypeError`; you convert explicitly with `int()` or `str()`.

> **Warning (notebook state).** A notebook kernel keeps every variable from every cell that has run, in run order. Before trusting a notebook, restart the kernel and run all cells from the top.

## Exercise 1.1 - Primality test
**Task:** write `is_prime(n)`; numbers at or below 1 are not prime.

**Method:** trial division up to $\sqrt{n}$. If $n = a \cdot b$ with $a \le b$, then $a \le \sqrt{n}$, so a divisor above the root always has a partner below it.

1. Return `False` for $n \le 1$, `True` for $n = 2$, `False` for other even numbers.
2. Try odd divisors $3, 5, 7, \dots$ while $i^2 \le n$.
3. Check with a few `assert` lines, including the edge cases 0, 1 and negatives.

> **Example.** $n = 91$: test 3 (no), 5 (no), 7: $91 = 7 \cdot 13$, so not prime. For $n = 97$ we stop after $i = 9$ because $11^2 = 121 > 97$, so 97 is prime.

> **Mistake.** With `range(3, int(math.sqrt(n)), 2)` a perfect square like 25 slips through, since the stop value is excluded. Add 1 to the bound.

## Exercise 1.2 - Remove negative values
**Task:** return the list without its negative numbers.

**Method:** build a fresh list instead of deleting in place. `pop(i)` from the middle shifts all later references one slot left, which is $O(n)$ per removal and $O(n^2)$ overall. Appending is amortised $O(1)$ because the list keeps spare capacity and grows geometrically.

```python
def keep_non_negative(values):
    return [v for v in values if v >= 0]

keep_non_negative([-2, 3, -1, 0])   # [3, 0]
```

> **Note (arguments are shared).** A function receives a reference to the caller's list. Mutating it (e.g. `pop`) changes the caller's data too; building a new list leaves the input untouched.

## Exercise 1.3 - Duplicate submissions
**Task:** given a log of IDs, report every ID seen more than once, each only once.

**Method:** keep a `set` of IDs already seen. Membership in a list is a linear scan; in a set it is a hash lookup, $O(1)$ on average. That turns the whole loop from $O(n^2)$ into $O(n)$.

1. `seen = set()`, `dupes = set()` (note: `{}` is an empty *dict*, not a set).
2. For each ID: if it is in `seen`, add it to `dupes`; otherwise add it to `seen`.

> **Example.** Log `A, B, A, C, A`: after the loop `seen = {A, B, C}` and `dupes = {A}`; the third `A` changes nothing because sets ignore repeats.

## Exercises 1.4 - 1.6 (extra)
- **Rotate right by $k$:** reduce $k$ modulo the length first (this also handles negative $k$ and $k > n$), then join two slices: `lst[-k:] + lst[:-k]`. Guard the empty list. Example: `[1,2,3,4]`, $k = 5 \to k = 1 \to$ `[4,1,2,3]`.
- **Palindrome after cleaning:** keep only `ch.isalnum()` characters, lower-case them, compare the string with its reverse `s[::-1]`. A string with no letters at all counts as a palindrome.
- **Invert a grouped dict:** loop over `items()`, and for every item in a category's list store `inverse[item] = category`. Example: `{"Fruit": ["kiwi"], "Veg": ["leek"]}` becomes `{"kiwi": "Fruit", "leek": "Veg"}`.

## Why lists, sets and dicts cost what they cost
A list is a contiguous block of *references* (8 bytes each) to objects stored elsewhere. Indexing is address arithmetic, hence $O(1)$; but each element is a full Python object, so memory use and cache behaviour are poor. Array libraries such as NumPy fix this by packing raw values of one type.

> **Rule (hashable keys).** Only immutable, hashable objects can be dict keys or set members. A list's hash would change when the list is mutated, leaving the entry in a slot no lookup visits again, so Python refuses lists outright. A tuple works if everything inside it is hashable: `(1, 2)` is fine, `(1, [2])` is not.

| Operation | list | tuple | set | dict |
|---|---|---|---|---|
| index `x[i]` | $O(1)$ | $O(1)$ | - | - |
| key lookup | - | - | - | $O(1)$ avg |
| `v in x` | $O(n)$ | $O(n)$ | $O(1)$ avg | $O(1)$ avg |
| append | $O(1)$ amort. | - | $O(1)$ avg | $O(1)$ avg |
| keeps order | yes | yes | no | yes |

Tuple packing and unpacking (`a, b = b, a`, `for k, v in d.items()`) need equal counts on both sides, otherwise `ValueError`.

## Graded task - a library loan log
About ninety thousand loans `[member, book, day, kept]` are given; a loan is out on days `day` to `day + kept - 1`. The idea in all three parts: walk the log **once**, build a lookup structure, then answer each query by a lookup.

- **(a) Loans out on day $d$:** days form a small fixed range, so use a difference array. Add $+1$ at the start day and $-1$ at the return day, then a running sum gives the count for every day at once. Example: loans (day 2, kept 3) and (day 3, kept 1) give deltas $+1$ at 2, $+1$ at 3, $-1$ at 4, $-1$ at 5; prefix sums for days 2..5 are $1, 2, 1, 0$.
- **(b) Distinct borrowers of a book:** a dict `book -> set of members`; the answer is the size of that set (repeat loans by the same member collapse).
- **(c) Members sharing at least one book with $m$:** also build `member -> set of books`; union the borrower sets of all of $m$'s books, remove $m$ itself, count. This avoids comparing all pairs of members.

## Methods
- Trial division up to $\sqrt{n}$ with odd steps; test with `assert`.
- Filter by building a new list (comprehension), never `pop` in a loop.
- Duplicate or membership checks with a `set`.
- Rotation via modulo plus slicing; palindrome via cleaning plus reversal.
- Dict inversion and grouping with `setdefault(key, set()).add(...)`.
- Difference array plus prefix sum for "how many active on day $d$".
- Two index dicts built in one pass, then set unions for neighbour counts.
