# 02 - Classes, Iterators and Generators

> Summary of exercise sheet 02 of Deep Network Development. Not official material.

## What the sheet is about
Second Python review week. Two ideas carry it: an **object** that remembers something between calls, and a **lazy producer** that hands out one value at a time instead of building a whole list. Both are what libraries (e.g. a data loader that serves batches) are made of.

> **Note (comprehensions).** `[f(x) for x in xs if c(x)]`, `{...}` for sets, `{k: v ...}` for dicts all build the full container at once; `(f(x) for x in xs)` is a generator expression and computes nothing until asked. A comprehension is just a compact loop; use a normal loop when you need several statements, deep nesting or side effects.

> **Definition (instance vs. class attribute).** `self.x = ...` inside `__init__` gives each object its own copy. A name assigned in the class body is one shared copy for all instances.

> **Warning (shared mutable state).** A list as a class attribute, or a mutable default argument `def f(x, acc=[])`, is created once and shared. Every instance or call then sees the others' changes. Create the list in `__init__`, or use `None` as default and build the list inside.

## Exercise 2.1 - Rectangle and Square
**Task:** a `Rectangle` with `area`, `perimeter`, `resize`, a static validity check for dimensions, `__str__`, and `__gt__` comparing areas; a `Square` subclass that keeps the two-argument `resize` signature but rejects unequal sides.

**Method:** inheritance plus overriding.

1. `Square.__init__(self, s)` calls `super().__init__(s, s)`.
2. `@staticmethod is_valid_dimension(v)` returns `v > 0`; it needs no `self`.
3. `__gt__(self, other)` returns `self.area() > other.area()`, so `>` works between any two shapes, including a square vs. a rectangle.
4. `Square.resize(w, h)` raises `ValueError` if `w != h`, otherwise delegates to the parent.

> **Example.** `Square(3) > Rectangle(2, 4)` compares $9 > 8$ and is `True`; `Square(3).resize(2, 5)` raises because the sides differ.

## Exercise 2.2 - Sliding-window iterator
**Task:** a class that is its own iterator and yields windows `[k, ..., k + w - 1]` for $k = 0 \dots n - w$; nothing at all if $w > n$.

**Method:** the iterator protocol by hand.

1. Store `n`, `w` and a cursor `k = 0` in `__init__`.
2. `__iter__` returns `self`.
3. `__next__`: if `k + w > n`, raise `StopIteration`; otherwise build `list(range(k, k + w))`, increment `k`, return it.

> **Example.** $n = 4$, $w = 2$: `[0,1]`, `[1,2]`, `[2,3]`, then stop. Because the object is its own iterator, a second `list(it)` is empty: the cursor is already at the end.

> **Rule (iterable vs. iterator).** `iter(x)` calls `x.__iter__()`, `next(it)` calls `it.__next__()`, and the end is signalled by `StopIteration`. An *iterator* returns itself from `__iter__` and is used up after one pass; an *iterable* (like a list) returns a fresh iterator each time and can be looped over repeatedly.

## Exercise 2.3 - Gradebook (extra)
**Task:** a class storing students (unique code $\to$ name, list of grades) with add/drop/lookup methods that raise custom exceptions, plus statistics: sorted codes and names, substring search, number of students with a grade of 1 or 2, overall and per-student averages, the minimum of each student's last five grades, and students with more 5s than all other grades together.

**Method:** one dict keyed by code, and comprehensions for every query.

- Custom errors: `class Missing(Exception): pass`, raised with the offending code in the message.
- Batch add: first check that the new codes are distinct among themselves (`len(set(codes)) == len(codes)`) and not yet present, then insert; this keeps the book unchanged on failure.
- Statistics: e.g. `{(name, code): min(g[-5:]) for code, (name, g) in book.items() if g}`; averages guard the empty case.

> **Example.** Grades `[5, 5, 2]`: two 5s vs. one other grade, so this student counts as "many 5s"; with `[5, 2, 3]` they do not.

## Exercise 2.4 - Bank accounts (extra)
**Task:** `BankAccount` with validated `deposit`/`withdraw`, a static amount check, `__str__` with two decimals, and `__add__` that merges two accounts into a new one; `SavingsAccount` overrides `withdraw` so the balance never drops below a minimum.

**Method:** operator overloading and overriding. `__add__` returns a *new* object (holders joined with `&`, balances summed) and leaves both operands untouched. The subclass checks `balance - amount < minimum` before delegating.

> **Example.** Savings account with balance 120 and minimum 50: withdrawing 60 leaves 60 (fine); withdrawing 80 would leave 40, so `ValueError`.

## Exercise 2.5 - Linked list with its own iterator (extra)
**Task:** a singly linked list with `append`, whose `__iter__` returns a **new** iterator object each time, so nested loops over the same list work.

**Method:** a `Node(value, next)` class; `append` walks to the tail (or keeps a tail pointer); the iterator class holds a `current` node and in `__next__` returns its value and moves on, raising `StopIteration` at `None`.

> **Example.** List 1 $\to$ 2: the double loop `for a in L: for b in L:` produces $(1,1),(1,2),(2,1),(2,2)$ only because each loop got its own iterator.

## Dunder methods and generators in brief
| Syntax | Python calls |
|---|---|
| `len(x)` | `x.__len__()` |
| `v in x` | `x.__contains__(v)` |
| `x[i]` | `x.__getitem__(i)` |
| `x == y` / `x > y` | `__eq__` / `__gt__` |
| `x + y` | `x.__add__(y)` |
| `print(x)` | `__str__`, falling back to `__repr__` |

> **Warning (`__eq__` removes hashing).** Defining `__eq__` sets `__hash__` to `None`. If objects must go into sets or dict keys, define `__hash__` from the same fields used for equality.

A function with `yield` returns a generator: its body runs only on request, pauses at each `yield` and keeps its local variables. It needs memory for one item, so it can describe huge or endless sequences, but it can be read only once, has no `len` and no indexing.

> **Mistake (recursion without `yield from`).** Inside a recursive generator, calling `walk(child)` alone just creates and discards a generator: nested values vanish silently. Write `yield from walk(child)`.

## Graded task - a shop till
- **(a) Highest subtotal of the open basket, with undo:** sales add, refunds subtract, `void` removes the last line, `settle` starts a new basket. Store a stack of pairs *(subtotal, highest so far)* per line. Void pops one pair and both numbers roll back together; settle clears the stack. Example: +300, +200, $-400$, void $\to$ stack $(300,300),(500,500)$, high 500.
- **(b) Idle minutes in a window, constant time per query:** in `__init__` build prefix counts `before[k]` = number of zero minutes among the first $k$. The answer for $[a, b]$ is `before[b+1] - before[a]`. Example: minutes `[0, 5, 0, 0]` give `before = [0,1,1,2,3]`; window $[1,3]$ has $3 - 1 = 2$ idle minutes.
- **(c) Running price total over a nested catalogue:** a recursive generator yielding prices depth first, left to right with `yield from`; one pass with a running sum answers all queried positions. Example: `[4, [1, [2]], 3]` yields 4, 1, 2, 3, running totals 4, 5, 7, 10.

## Methods
- Inheritance with `super().__init__`, method overriding, `@staticmethod`.
- Operator overloading via dunder methods (`__gt__`, `__add__`, `__str__`).
- Iterator protocol: `__iter__` returning `self` or a fresh iterator, `__next__` with `StopIteration`.
- Dict-based record keeping with custom exceptions and comprehension queries.
- Linked list with node class and separate iterator class.
- Undo via a stack of state snapshots; prefix sums for $O(1)$ range counts.
- Recursive generators with `yield from` for nested structures.
