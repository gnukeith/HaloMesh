"""Dev-only activation and rotary tables. Check interval endpoints at rounding."""
from functools import lru_cache
from math import cos, sin
from pathlib import Path
from struct import pack, unpack

from mpmath import iv

iv.dps = 45
OUT = Path("rowops")


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def bf16(x):
    u, = unpack("<I", pack("<f", x))
    return (u + 0x7fff + (u >> 16 & 1)) >> 16


def checked(x):
    a, b = f32(float(x.a)), f32(float(x.b))
    if a != b:
        raise ArithmeticError("undecidable float32 rounding")
    return a


def activations():
    # For BF16 arguments the low 11 bits of the magnitude offset identify
    # every number in [2^-9, 128). The other half contains negative inputs.
    silu, sigmoid = bytearray(), bytearray()
    for sign in (1, -1):
        for code in range(0x3b00, 0x4300):
            x = sign * unpack("<f", pack("<I", code << 16))[0]
            s = 1 / (1 + iv.exp(-iv.mpf(x)))
            sigmoid.extend(pack("<f", checked(s)))
            silu.extend(pack("<H", bf16(checked(x * s))))
    (OUT / "silu.bf16").write_bytes(silu)
    (OUT / "sigmoid.f32").write_bytes(sigmoid)


@lru_cache(maxsize=65536)
def rotation(angle):
    theta = iv.mpf(angle)
    c, s = checked(iv.cos(theta)), checked(iv.sin(theta))
    if c != f32(cos(angle)) or s != f32(sin(angle)):
        raise ArithmeticError("reference cos/sin disagree")
    return bf16(c), bf16(s)


def rotary(d, length):
    # Mirror the FP32 exponent, pow, reciprocal, position product, cos and
    # sin boundaries of modeling_cohere_asr_v2 before the final BF16 cast.
    rates = [f32(1 / checked(iv.mpf(10000) ** iv.mpf(f32(i / d)))) for i in range(0, d, 2)]
    with (OUT / f"rope{d}.bf16").open("wb") as out:
        for pos in range(length):
            c, s = zip(*(rotation(f32(pos * rate)) for rate in rates))
            out.write(pack(f"<{2*d}H", *(c + c + s + s)))


if __name__ == "__main__":
    activations()
    rotary(96, 438)
    rotary(128, 4096)
