"""framing.py — the two framings of a window of E int8 elements as 8 words of E bits (work/dsp_study/README.md, the
contract), and hex lines for $readmemh. Elements are ints 0..255 (bytes) here; callers mask signed values."""


def planes(elems: list) -> list:
    """8 plane words: word b has bit b of element k at bit k."""
    E = len(elems)
    return [sum(((elems[k] >> b) & 1) << k for k in range(E)) for b in range(8)]


def values(elems: list) -> list:
    """8 value words: word w has elements w E/8 .. (w+1) E/8 - 1 as bytes, the first at the low end."""
    E = len(elems)
    nb = E // 8
    return [sum((elems[w * nb + j] & 0xff) << (8 * j) for j in range(nb)) for w in range(8)]


def unvalues(words: list, E: int) -> list:
    """The elements of 8 value words."""
    nb = E // 8
    return [(words[w] >> (8 * j)) & 0xff for w in range(8) for j in range(nb)]


def unplanes(words: list, E: int) -> list:
    """The elements of 8 plane words."""
    return [sum(((words[b] >> k) & 1) << b for b in range(8)) for k in range(E)]


def hexline(word: int, bits: int) -> str:
    return f"{word & ((1 << bits) - 1):0{(bits + 3) // 4}x}"
