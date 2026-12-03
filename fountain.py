"""Fountain code for sending a file as an endless stream of QR frames.

The file is split into K blocks. Frame number seq < K carries block seq as is
(a systematic first pass), and every frame after that carries the XOR of a
pseudo-random half of all blocks. The receiver solves the frames it catches as
linear equations over GF(2) and has the file once it holds K independent ones:
usually any K + 2 or so frames, in any order, with any of them missed.

This is a dense random linear fountain code rather than an LT or Raptor code.
It costs O(K^2) block XORs, which is nothing at QR transfer sizes (a few
thousand blocks at most), and it needs no degree distribution to tune.

Frame layout (big-endian):
    "QF"        magic, 2 bytes
    version     1 byte
    file_id     4 bytes, from the SHA-256 of the payload
    length      4 bytes, payload length
    block_size  2 bytes
    seq         4 bytes, frame number
    block       block_size bytes
    crc32       4 bytes, over everything before it

The payload is a small metadata header followed by the file itself:
    name_len (2 bytes), name (UTF-8), SHA-256 of the file (32 bytes), file
"""

import hashlib
import struct
import zlib
from pathlib import PurePath

MAGIC = b"QF"
VERSION = 1
HEADER = struct.Struct(">2sBIIHI")
CRC = struct.Struct(">I")
OVERHEAD = HEADER.size + CRC.size


class FrameError(ValueError):
    pass


def is_frame(data):
    return data[:2] == MAGIC


def _coefficients(file_id, seq, k):
    """Which blocks frame seq mixes, as a K-bit mask (bit i = block i).

    A hash rather than a seeded RNG, so the sender and receiver can't disagree
    across Python versions or machines.
    """
    if seq < k:
        return 1 << seq
    digest = hashlib.shake_128(MAGIC + struct.pack(">II", file_id, seq)).digest((k + 7) // 8)
    mask = int.from_bytes(digest, "little") & ((1 << k) - 1)
    return mask or 1 << (seq % k)  # an all-zero mask would carry nothing


def _bits(mask):
    """Indexes of the set bits of mask, lowest first."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _num_blocks(length, block_size):
    return max(1, -(-length // block_size))


class Encoder:
    def __init__(self, name, content, block_size):
        if not 1 <= block_size <= 0xFFFF:
            raise ValueError("block_size must be 1..65535")
        name = PurePath(name).name.encode("utf-8")
        payload = struct.pack(">H", len(name)) + name + hashlib.sha256(content).digest() + content
        if len(payload) > 0xFFFFFFFF:
            raise ValueError("file too large")
        self.file_id = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
        self.length = len(payload)
        self.block_size = block_size
        self.k = _num_blocks(self.length, block_size)
        payload += bytes(self.k * block_size - len(payload))
        self.blocks = [int.from_bytes(payload[i * block_size:(i + 1) * block_size], "little")
                       for i in range(self.k)]

    def frame(self, seq):
        block = 0
        for i in _bits(_coefficients(self.file_id, seq, self.k)):
            block ^= self.blocks[i]
        body = HEADER.pack(MAGIC, VERSION, self.file_id, self.length, self.block_size, seq)
        body += block.to_bytes(self.block_size, "little")
        return body + CRC.pack(zlib.crc32(body))


def parse_frame(data):
    """Return (file_id, length, block_size, seq, block) or raise FrameError."""
    if len(data) < OVERHEAD:
        raise FrameError("frame too short")
    body, (crc,) = data[:-CRC.size], CRC.unpack(data[-CRC.size:])
    if zlib.crc32(body) != crc:
        raise FrameError("bad checksum")
    magic, version, file_id, length, block_size, seq = HEADER.unpack(body[:HEADER.size])
    if magic != MAGIC or version != VERSION:
        raise FrameError(f"unsupported frame version {version}")
    block = body[HEADER.size:]
    if block_size == 0 or len(block) != block_size:
        raise FrameError("block size mismatch")
    return file_id, length, block_size, seq, block


class Decoder:
    """Collects frames of one file until it can be rebuilt."""

    def __init__(self, file_id, length, block_size):
        self.file_id = file_id
        self.length = length
        self.block_size = block_size
        self.k = _num_blocks(length, block_size)
        # Row echelon form: pivot index -> (mask, block). Each row's lowest set
        # bit is its pivot, so the other bits are all higher.
        self.rows = {}
        self.seen = set()

    @property
    def rank(self):
        return len(self.rows)

    @property
    def done(self):
        return self.rank == self.k

    def matches(self, file_id, length, block_size):
        return (file_id, length, block_size) == (self.file_id, self.length, self.block_size)

    def add(self, seq, block):
        """Add a frame's block; return True if it brought new information."""
        if seq in self.seen or self.done:
            return False
        self.seen.add(seq)
        mask = _coefficients(self.file_id, seq, self.k)
        value = int.from_bytes(block, "little")
        while mask:
            pivot = (mask & -mask).bit_length() - 1
            row = self.rows.get(pivot)
            if row is None:
                self.rows[pivot] = (mask, value)
                return True
            mask ^= row[0]
            value ^= row[1]
        return False  # a combination of frames we already have

    def payload(self):
        if not self.done:
            raise RuntimeError("not enough frames yet")
        # Back-substitute from the highest pivot down
        solved = [0] * self.k
        for i in range(self.k - 1, -1, -1):
            mask, value = self.rows[i]
            for j in _bits(mask ^ (1 << i)):
                value ^= solved[j]
            solved[i] = value
        data = b"".join(v.to_bytes(self.block_size, "little") for v in solved)
        return data[:self.length]

    def result(self):
        """Return (name, content), checking the file's SHA-256."""
        payload = self.payload()
        try:
            (name_len,) = struct.unpack(">H", payload[:2])
            name = payload[2:2 + name_len].decode("utf-8")
            digest = payload[2 + name_len:34 + name_len]
            content = payload[34 + name_len:]
        except (struct.error, UnicodeDecodeError) as e:
            raise FrameError(f"bad metadata: {e}") from None
        if len(digest) != 32 or hashlib.sha256(content).digest() != digest:
            raise FrameError("file hash mismatch")
        return name, content
