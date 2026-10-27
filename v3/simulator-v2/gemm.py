from __future__ import annotations

import numpy as np
import math, utils
from core import Core, CorePass


class GEMM:
    def __init__(self, core: Core, M, K, N):
        self.core = core
        self.M = M
        self.K = K
        self.N = N
        # perform spatial tiling 
        self.v = math.ceil(self.K / self.core.rows)
        self.h = math.ceil(self.N / self.core.cols)
        self.num_tiles = self.v * self.h
        self.add_tree_depth = utils.clog2(self.v) if self.v > 1 else 0
    
    @property
    def gemm_pass(self) -> int:
        """ get the GEMM pass per DPE tile"""
        return self.M