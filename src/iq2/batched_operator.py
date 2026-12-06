"""Reuse the validated compute graph; replace only the DMA runtime schedule."""

from aie.iron import TaskGroup
from aie.utils.compile.jit.params import param

from .batched import batched_taps, validate_batched
from .tiled_operator import IQ2TiledProjection


class IQ2BatchedProjection(IQ2TiledProjection):
    rows: int = param(default=256, array=True)

    def validate(self):
        super().validate()
        validate_batched(self.M, self.K, self.N, self.rows, self.mode)

    def sequence(self, rt):
        group = TaskGroup()
        for lane in range(8):
            a, q, c = batched_taps(self.M, self.K, self.N, lane, self.rows)
            self.packed.fill(q, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        self.A.fill(a, group=group, wait=True)
        group.finish()
