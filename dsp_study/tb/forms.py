"""forms.py — the two ACAM forms of rtl/spec/xbar.md §1 on an int8 y, the crossbar's exact row sum when its weights are
the identity: EXP trunc8(1 + y + floor(y^2 / 2)), LOG trunc8(y - 1). The reference of check_nl.py and the source of
dsp/gen_nl_table.py (the same functions as check_softmax.py's own copies). MODE is the nl_dpe_control code: 2 EXP,
3 LOG."""

EXP, LOG = 2, 3
NAMES = {EXP: "EXP", LOG: "LOG"}


def s8(v: int) -> int:
    """The int8 of a byte (of any int's low byte)."""
    v &= 0xff
    return v - 256 if v > 127 else v


def exp_acam(y: int) -> int:
    """The ACAM's EXP form on an int8, as an unsigned byte."""
    return (1 + y + ((y * y) >> 1)) & 0xff


def log_acam(y: int) -> int:
    """The ACAM's LOG form on an int8, as an int8."""
    return s8(y - 1)


def form(mode: int, y: int) -> int:
    """The form of MODE on an int8, as an unsigned byte."""
    if mode == EXP:
        return exp_acam(y)
    if mode == LOG:
        return log_acam(y) & 0xff
    raise ValueError(f"MODE {mode}: 2 (EXP) or 3 (LOG)")
