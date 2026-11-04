import numpy as np


class Specification:
    def __init__(self, params):
        self.depth = 1
        for key, value in params.items():
            self.__setattr__(key, value)

    def __str__(self):
        spec = '{\n'
        for key, value in self.__dict__.items():
            spec += '%s%s: ' % (self.depth * '    ', key)
            if isinstance(value, list):
                spec += ', '.join([self._indented(i) for i in value]) + '\n'
            else:
                spec += self._indented(value) + '\n'
        return '%s%s}' % (spec, (self.depth - 1) * '    ')

    def _indented(self, item):
        if isinstance(item, Specification):
            item.depth = self.depth + 1
        return str(item)


def requireNumpyArray(np_array):
    return np.require(np_array, requirements=['F_CONTIGUOUS', 'ALIGNED'])
