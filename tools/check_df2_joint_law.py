"""Verify the short DFlash2 prefix sampler using exact rational arithmetic.

Enumerate the drafter tree and the residual draw at each prefix. After the
verifier commits its output, complete it from the target law to a common
length. This test is independent of the GPU reference and the RNG.
"""
from collections import defaultdict
from fractions import Fraction as F


def paths(prefix, limit, stop):
    if len(prefix) == limit or (stop and prefix.endswith("10")):
        yield prefix
    else:
        for token in "01":
            yield from paths(prefix + token, limit, stop)


def check(limit, stop, mode):
    def target(prefix):
        one = F((3 * len(prefix) + 2 * prefix.count("0") + mode) % 7 + 1, 8)
        if mode >= 7:
            one = F((len(prefix) + mode) % 2)
        return (1 - one, one)

    def draft(prefix):
        one = F((5 * len(prefix) + 2 * prefix.count("1") + 2 * mode + 1) % 9, 8)
        if mode == 8:
            return target(prefix)
        if mode == 9:
            return target(prefix)[::-1]
        return (1 - one, one)

    def expand(law, prefix, mass):
        if len(prefix) == limit + 1:
            law[prefix] += mass
            return
        for token, probability in enumerate(target(prefix)):
            if mass and probability:
                expand(law, prefix + str(token), mass * probability)

    expected, observed = defaultdict(F), defaultdict(F)
    expand(expected, "", F(1))
    joint_accept = sequential_accept = F(0)
    for path in paths("", limit, stop):
        carry = weight = F(1)
        branches = []
        for depth in range(len(path) + 1):
            p = target(path[:depth])
            q = draft(path[:depth]) if depth < len(path) else (F(0), F(0))
            residual = [max(F(0), carry * x - y) for x, y in zip(p, q)]
            total = sum(residual) + 1 - carry
            if total:
                branches.append(([x / total for x in residual], (1 - carry) / total))
            else:
                branches.append(([F(0), F(0)], F(1)))
            if depth == len(path):
                break
            token = int(path[depth])
            weight *= q[token]
            if not weight:
                break
            carry = min(F(1), carry * p[token] / q[token])
        if not weight:
            continue
        # Integrate the longest non-null prefix, working backwards.
        remaining = weight
        for depth in reversed(range(len(branches))):
            correction, null = branches[depth]
            for token, prob in enumerate(correction):
                if prob * remaining:
                    assert depth == len(path) or str(token) != path[depth]
                    expand(observed, path[:depth] + str(token), prob * remaining)
                    joint_accept += prob * remaining * depth
            remaining *= null
        assert remaining == 0
        survived = weight
        for depth, token in enumerate(path):
            p = target(path[:depth])[int(token)]
            q = draft(path[:depth])[int(token)]
            survived *= min(F(1), p / q)
            sequential_accept += survived
    assert observed == expected, (limit, stop, mode)
    assert joint_accept >= sequential_accept
    return len(observed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable the assertions")
    sizes = [check(n, short, mode) for n in range(2, 8)
             for short in (False, True) for mode in range(10)]
    print(f"PASS {len(sizes)} exact cases, {sum(sizes)} positive response masses")
