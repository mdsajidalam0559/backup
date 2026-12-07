# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026 for parameterized address layouts (this module is new; it only
# names the address-layout constants that were literals in the original code).
"""One address layout for the loader planner, emitter and prover.

An address a < num_addresses is split as a = 16*high + low: four low bits
(sixteen low slots) and NHBITS high bits taking NHIGH = ceil(A/16) values.
The completed (padded) table has NSLOTS = 16*NHIGH rows; rows A..NSLOTS-1 are
off-domain padding, all in the last high block.

Public table: A=1220 -> NHIGH=77, NSLOTS=1232, NHBITS=7, NSEL=11 (the original
literals 77, 1232, 7, 11, 69 high computes, workspace base q51).
A=791 -> NHIGH=50, NSLOTS=800, NHBITS=6, NSEL=10.  A=934 -> 59, 944, 6, 10.

Everything is derived from a row count, so a layout can be recovered either
from the raw word table (A rows) or from its completion (NSLOTS rows): both
give the same NHIGH, NSLOTS, NHBITS and NSEL.
"""
from dataclasses import dataclass

NLBITS = 4            # low address bits
NLOW = 1 << NLBITS    # low slots per high value
J = 5                 # words per circuit
BROT = 8              # bits per word register
FREE = 7              # free payload bits per word (top bit is gauge-tied)
NOUT = J * FREE       # 35 payload bits per circuit


@dataclass(frozen=True)
class Layout:
    num_addresses: int

    def __post_init__(self):
        if self.num_addresses <= NLOW:
            raise ValueError('The high/low split needs more than sixteen addresses.')
        # The verifier demands exactly ceil(log2(A)) selection qubits.
        assert self.NSEL == (self.num_addresses - 1).bit_length()

    @property
    def NLOW(self): return NLOW
    @property
    def NLBITS(self): return NLBITS
    @property
    def NHIGH(self): return -(-self.num_addresses // NLOW)
    @property
    def NSLOTS(self): return self.NHIGH * NLOW
    @property
    def NHBITS(self): return (self.NHIGH - 1).bit_length()
    @property
    def NSEL(self): return NLBITS + self.NHBITS
    @property
    def NPAD(self): return self.NSLOTS - self.num_addresses
    @property
    def LAST_HIGH(self): return self.NHIGH - 1
    @property
    def LAST_REAL_LOW(self):
        """Number of real low slots in the last high block (16 when A % 16 == 0)."""
        return self.num_addresses - NLOW * (self.NHIGH - 1)
    @property
    def HIGH_COMPUTES(self):
        """ANDs of the full high-monomial cache: every nonzero, non-single-bit high value."""
        return self.NHIGH - 1 - self.NHBITS
    # Physical qubit map of the emitted circuits.
    @property
    def WORD_BASE(self): return self.NSEL
    @property
    def WORK_BASE(self): return self.NSEL + J * BROT
    def high_qubit(self, b): return NLBITS + b
    def word_qubit(self, j, b): return self.NSEL + BROT * j + b
    def top_qubit(self, j): return self.word_qubit(j, BROT - 1)       # gauge bit 7
    def tie_qubit(self, j): return self.word_qubit(j, BROT - 2)       # bit 6 it is tied to
    def payload_qubit(self, i): return self.word_qubit(i // FREE, i % FREE)

    def describe(self):
        return {'num_addresses': self.num_addresses, 'NHIGH': self.NHIGH, 'NLOW': NLOW, 'NSLOTS': self.NSLOTS,
                'NHBITS': self.NHBITS, 'selection_qubits': self.NSEL, 'padding_rows': self.NPAD,
                'high_computes': self.HIGH_COMPUTES}


def for_addresses(num_addresses):
    return Layout(int(num_addresses))


def for_rows(rows):
    """Layout of a raw (A rows) or completed (NSLOTS rows) table.

    num_addresses is exact only for a raw table; the derived NHIGH, NSLOTS,
    NHBITS and NSEL are the same for both."""
    return Layout(int(rows))
