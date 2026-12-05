from tsl.data.corpus import Doc, _lsh_pairs, jaccard, keep, minhash

BASE = "\n".join(f"def function_{i}(a, b):\n    return a * {i} + b - helper(a, {i})" for i in range(40))


def test_minhash_finds_near_duplicates_and_not_strangers():
    near = BASE.replace("function_3(", "function_3x(")
    other = "\n".join(f"class Thing{i}:\n    value = {i} ** 2\n    name = 'x{i}'" for i in range(40))
    a, b, c = (minhash(t, 64, 5) for t in (BASE, near, other))
    assert jaccard(a, b) > 0.8 and jaccard(a, c) < 0.2
    docs = [Doc("s", str(i), t, sig=s) for i, (t, s) in enumerate(((BASE, a), (near, b), (other, c)))]
    assert (0, 1) in _lsh_pairs(docs, 16)


def test_filters():
    c = {"min_bytes": 10, "max_bytes": 1000, "max_line_chars": 50, "max_non_ascii": 0.02}
    assert keep(Doc("s", "p", "x = 1\n" * 5), c)
    assert not keep(Doc("s", "p", "x" * 80 + "\n"), c)
    assert not keep(Doc("s", "p", "ünïcødé ünïcødé ünïcødé\n"), c)
