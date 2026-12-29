"""Exact identification check for two independent writes of one unknown vector."""
from itertools import combinations, combinations_with_replacement, product
from math import gcd


def layout(counts, signs):
    if (len(counts) != 2 or any(not isinstance(n, int) or n < 1 for n in counts)
            or sum(counts) != len(signs) or any(s not in (-1, 1) for s in signs)):
        raise ValueError('two nonempty writes and one sign per reading required')
    return tuple(i for i, n in enumerate(counts) for _ in range(n))


def pair_types(counts, signs):
    groups = layout(counts, signs)
    return {signs[i]*signs[j] for i, j in combinations(range(len(signs)), 2)
            if groups[i] == groups[j]}


def equations(counts, signs, *, cancel):
    """Each covariance entry as four integer coefficients of (w, c, h, r).

    If cancel=True, take s[i]*Y[i] - s[0]*Y[0] before forming the covariance.
    These differences span the entire space that removes the unknown value.
    """
    groups = layout(counts, signs)

    def entry(i, j):
        local = int(groups[i] == groups[j])
        return local*signs[i]*signs[j], 1, local, int(i == j)

    if not cancel:
        return [entry(i, j) for i, j in combinations_with_replacement(range(len(signs)), 2)]
    rows = []
    for i, j in combinations_with_replacement(range(1, len(signs)), 2):
        rows.append(tuple(signs[i]*signs[j]*a - signs[i]*signs[0]*b
                          - signs[j]*signs[0]*c + d
                          for a, b, c, d in zip(entry(i, j), entry(i, 0), entry(0, j),
                                                entry(0, 0), strict=True)))
    return rows


def rank(rows):
    """Integer row reduction, with no floating-point rank tolerance."""
    basis = {}
    for row in rows:
        for col in range(len(row)):
            if not row[col]:
                continue
            if col not in basis:
                basis[col] = row
                break
            pivot = basis[col]
            row = tuple(pivot[col]*a-row[col]*b for a, b in zip(row, pivot, strict=True))
            scale = gcd(*row)
            if scale > 1:
                row = tuple(a//scale for a in row)
    return len(basis)


def check(counts, signs):
    """Test identification both before and after cancelling the unknown signal."""
    both = pair_types(counts, signs) == {-1, 1}
    for cancel in (False, True):
        rows = equations(counts, signs, cancel=cancel)
        dim = rank(rows)
        for target in ((1, 0, 0, 0), (0, 1, 1, 1)):
            if (rank([*rows, target]) == dim) != both:
                raise ArithmeticError((counts, signs, cancel, target))
        if (dim == 4) != both:
            raise ArithmeticError((counts, signs, cancel, dim))
    return both


def enumerate_schedules(reads):
    for left in range(1, reads):
        counts = (left, reads-left)
        identified = sum(check(counts, signs) for signs in product((1, -1), repeat=reads))
        yield counts, identified, 2**reads


if __name__ == '__main__':
    print('reads per write   identified / all sign choices')
    for n in range(2, 5):
        for (a, b), yes, total in enumerate_schedules(n):
            print(f'{a} + {b}             {yes:2} / {total}')
