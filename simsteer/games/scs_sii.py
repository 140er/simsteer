"""Read SCS `.sii` files as text, including the encrypted `ScsC` form.

ETS2 and ATS save profiles and saves either as plain `SiiNunit` text or
wrapped as `ScsC`: a 56-byte header (magic, HMAC, IV, plain size) and an
AES-256-CBC body holding zlib-compressed text. The key is the same in
every copy of the game and widely published. The game reads plain text
back without complaint, so writing never needs to encrypt.

Only decryption is here, and only what a 20 kB profile needs: this is a
small pure-Python AES so SimSteer takes no dependency for it.
"""

from __future__ import annotations

import struct
import zlib

_KEY = bytes.fromhex("2a5fcb1791d22fb60245b3d8369ed0b2"
                     "c27371563fbf1f3c9edf6b11825a5d0a")
_HEADER = 56


def _xtime(a: int) -> int:
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a


def _mul(a: int, b: int) -> int:
    out = 0
    while b:
        if b & 1:
            out ^= a
        a, b = _xtime(a), b >> 1
    return out


def _tables() -> tuple[list[int], list[int]]:
    # S-box from the multiplicative inverse and the affine transform.
    sbox = [0] * 256
    p = q = 1
    while True:
        p = p ^ _xtime(p)                       # p *= 3
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09                           # q /= 3
        x = q ^ (q << 1 | q >> 7) ^ (q << 2 | q >> 6) ^ (q << 3 | q >> 5) ^ (q << 4 | q >> 4)
        sbox[p] = (x ^ 0x63) & 0xFF
        if p == 1:
            break
    sbox[0] = 0x63
    inverse = [0] * 256
    for i, v in enumerate(sbox):
        inverse[v] = i
    return sbox, inverse


_SBOX, _INV_SBOX = _tables()
_MUL = {n: [_mul(x, n) for x in range(256)] for n in (9, 11, 13, 14)}


def _round_keys(key: bytes) -> list[bytes]:
    words = [key[i:i + 4] for i in range(0, 32, 4)]
    rcon = 1
    while len(words) < 60:
        t = words[-1]
        if len(words) % 8 == 0:
            t = bytes((_SBOX[t[1]] ^ rcon, _SBOX[t[2]], _SBOX[t[3]], _SBOX[t[0]]))
            rcon = _xtime(rcon)
        elif len(words) % 8 == 4:
            t = bytes(_SBOX[b] for b in t)
        words.append(bytes(a ^ b for a, b in zip(words[-8], t)))
    return [b"".join(words[i:i + 4]) for i in range(0, 60, 4)]


_ROUND_KEYS = _round_keys(_KEY)
# Position i of the state after the inverse ShiftRows comes from this index.
_INV_SHIFT = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3]


def _decrypt_block(block: bytes) -> bytes:
    m9, m11, m13, m14 = _MUL[9], _MUL[11], _MUL[13], _MUL[14]
    state = [a ^ b for a, b in zip(block, _ROUND_KEYS[14])]
    for rnd in range(13, -1, -1):
        state = [_INV_SBOX[state[i]] for i in _INV_SHIFT]
        state = [a ^ b for a, b in zip(state, _ROUND_KEYS[rnd])]
        if rnd:
            mixed = []
            for c in range(0, 16, 4):
                a, b, cc, d = state[c:c + 4]
                mixed += [m14[a] ^ m11[b] ^ m13[cc] ^ m9[d],
                          m9[a] ^ m14[b] ^ m11[cc] ^ m13[d],
                          m13[a] ^ m9[b] ^ m14[cc] ^ m11[d],
                          m11[a] ^ m13[b] ^ m9[cc] ^ m14[d]]
            state = mixed
    return bytes(state)


def decode(data: bytes) -> str:
    """Text of an `.sii` file, decrypting it when it is `ScsC`."""
    if data[:4] != b"ScsC":
        return data.decode("utf-8-sig")
    if len(data) < _HEADER or (len(data) - _HEADER) % 16:
        raise ValueError("truncated ScsC file")
    previous = data[36:52]
    size = struct.unpack("<I", data[52:56])[0]
    plain = bytearray()
    for i in range(_HEADER, len(data), 16):
        block = data[i:i + 16]
        plain += bytes(a ^ b for a, b in zip(_decrypt_block(block), previous))
        previous = block
    try:
        text = zlib.decompress(bytes(plain))
    except zlib.error as exc:
        raise ValueError("not a readable ScsC file") from exc
    if len(text) != size:
        raise ValueError("ScsC size mismatch")
    return text.decode("utf-8")
