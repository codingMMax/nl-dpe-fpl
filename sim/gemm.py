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
        self.xbar = CorePass(core)
    
    @property
    def interval(self) -> int:
        """ get the GEMM pass per DPE tile"""
        return self.xbar.pass_cycles["interval"]
    @property 
    def latency(self) -> int:
        return self.xbar.pass_cycles["latency"] + self.add_tree_depth + 1
    
    @property
    def cycles(self, M: int | None) -> int:
        """ Pipelined cycles for M passes"""
        if M is None:
            M = self.M
        return self.latency + (M - 1) * self.interval
    
    def energy_pj(self, M: int | None) -> dict:
        if M is None:
            M = self.M
        clb, bram = self.core.fabric["clb"], self.core.fabric["bram"]
        return {
            "crossbar": M * self.num_tiles * self.xbar.pass_energy_pj["total"],
            "adder_tree": M * self.N * (self.v - 1) * clb['add_pj'],
            "output": math.ceil(M * self. N * self.core.input_bit_slices 
                                / bram["port_width_bits"]) * bram["energy_pj_per_access"]
        }