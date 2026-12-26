"""The C++ player for Python. Build it first: cmake -B build && cmake --build build"""

import ctypes as c
from pathlib import Path

import numpy as np

from .table import PIXELS

_library = c.CDLL(str(Path(__file__).parent.parent / "build" / "libplay.so"))
_library.world_open.restype = c.c_void_p
_library.world_reward.restype = _library.mind_reward.restype = c.c_double


def _pointer(array):
    return array.ctypes.data_as(c.c_void_p)


class Play:
    def __init__(self, weights):
        weights = np.ascontiguousarray(weights, np.float16)
        self._play = _library.world_open(_pointer(weights), len(weights))
        if not self._play:
            raise ValueError("the weights do not fit")

    def __del__(self):
        if getattr(self, "_play", None):
            _library.world_close(c.c_void_p(self._play))

    def __getattr__(self, name):
        """Every other function of src/api.h. Arrays are handed over as they are."""
        function = getattr(_library, name)

        def call(*arguments):
            given = [_pointer(a) if isinstance(a, np.ndarray) else a for a in arguments]
            return function(c.c_void_p(self._play), *given)

        return call

    @property
    def table(self):
        state = np.empty(10)
        self.world_get_table(state)
        return state

    @table.setter
    def table(self, state):
        self.world_set_table(np.ascontiguousarray(state, np.float64))

    def picture(self, of="world_draw"):
        pixels = np.empty((PIXELS, PIXELS, 3), np.uint8)
        getattr(self, of)(pixels)
        return pixels
