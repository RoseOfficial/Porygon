"""Low-level memory reading primitives for PyBoy.

All reads go through pyboy.memory[addr] which returns a single byte
from the Game Boy's full 16-bit address space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pyboy import PyBoy


def read_byte(pyboy: PyBoy, addr: int) -> int:
    """Read a single byte from memory."""
    return pyboy.memory[addr]


def read_word(pyboy: PyBoy, addr: int) -> int:
    """Read a 16-bit big-endian word from memory."""
    return (pyboy.memory[addr] << 8) | pyboy.memory[addr + 1]


def read_block(pyboy: PyBoy, addr: int, length: int) -> bytes:
    """Read a contiguous block of bytes from memory."""
    return bytes(pyboy.memory[addr + i] for i in range(length))


def read_bcd(pyboy: PyBoy, addr: int, n_bytes: int) -> int:
    """Read a BCD (binary-coded decimal) encoded value.

    Pokemon Red uses BCD for money (3 bytes = 6 decimal digits).
    Each nibble represents one decimal digit.
    """
    result = 0
    for i in range(n_bytes):
        b = pyboy.memory[addr + i]
        result = result * 100 + (b >> 4) * 10 + (b & 0x0F)
    return result


def read_bit(pyboy: PyBoy, addr: int, bit: int) -> bool:
    """Read a single bit from a byte in memory."""
    return bool(pyboy.memory[addr] & (1 << bit))


def read_triple(pyboy: PyBoy, addr: int) -> int:
    """Read a 24-bit big-endian value (e.g., experience points)."""
    return (pyboy.memory[addr] << 16) | (pyboy.memory[addr + 1] << 8) | pyboy.memory[addr + 2]


def read_event_flags(pyboy: PyBoy, start: int, end: int) -> np.ndarray:
    """Read event flags as a bit array.

    Returns a 1D numpy array of 0s and 1s, one per event bit.
    """
    raw = read_block(pyboy, start, end - start)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
