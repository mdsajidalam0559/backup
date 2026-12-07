import numpy as np
def pack(M):
    """rows of bool matrix -> python ints (bitsets over columns)"""
    return [int.from_bytes(np.packbits(r[::-1].astype(np.uint8)).tobytes(),'big') if len(r) else 0 for r in M]

class Basis:
    """incremental GF(2) basis over python-int bitsets (columns as bits). track combination masks."""
    def __init__(self): self.piv={}  # pivot bit -> (vec, combo)
    def reduce(self, v, combo=0):
        while v:
            p=v.bit_length()-1
            if p in self.piv:
                bv,bc=self.piv[p]; v^=bv; combo^=bc
            else: return v,combo
        return 0,combo
    def add(self, v, combo):
        r,c=self.reduce(v,combo)
        if r: self.piv[r.bit_length()-1]=(r,c); return True
        return False
