from bisect import bisect_right

import numpy as np


class AnimationCurve:
    def __init__(self, rows):
        self._keys = sorted(tuple(map(float, row)) for row in rows)
        if not self._keys:
            raise ValueError("animation curve requires at least one key")
        self._times = np.asarray([key[0] for key in self._keys])
        self._coefficients = []
        for first, second in zip(self._keys, self._keys[1:]):
            t0, value0, _in0, out0 = first
            t1, value1, in1, _out1 = second
            duration = t1 - t0
            m0, m1 = out0 * duration, in1 * duration
            self._coefficients.append(
                (
                    2 * value0 + m0 - 2 * value1 + m1,
                    -3 * value0 - 2 * m0 + 3 * value1 - m1,
                    m0,
                    value0,
                )
            )

    def Evaluate(self, time):
        keys = self._keys
        if isinstance(time, np.ndarray):
            if len(keys) == 1:
                return np.full(time.shape, keys[0][1], dtype=np.float64)
            clipped = np.clip(time, self._times[0], self._times[-1])
            index = np.clip(
                np.searchsorted(self._times, clipped, side="right") - 1,
                0,
                len(keys) - 2,
            )
            t0 = self._times[index]
            t1 = self._times[index + 1]
            amount = (clipped - t0) / (t1 - t0)
            coefficients = np.asarray(self._coefficients)[index]
            value = (
                (coefficients[..., 0] * amount + coefficients[..., 1]) * amount
                + coefficients[..., 2]
            ) * amount + coefficients[..., 3]
            return np.where(
                time <= self._times[0],
                keys[0][1],
                np.where(time >= self._times[-1], keys[-1][1], value),
            )
        if time <= keys[0][0]:
            return keys[0][1]
        if time >= keys[-1][0]:
            return keys[-1][1]
        index = bisect_right([key[0] for key in keys], time) - 1
        t0, value0, _in0, out0 = keys[index]
        t1, value1, in1, _out1 = keys[index + 1]
        duration = t1 - t0
        t = (time - t0) / duration
        m0 = out0 * duration
        m1 = in1 * duration
        a = 2 * value0 + m0 - 2 * value1 + m1
        b = -3 * value0 - 2 * m0 + 3 * value1 - m1
        return ((a * t + b) * t + m0) * t + value0


iceGenCurve = AnimationCurve(
    [
        (0, 0.04369995, -0.05734595, -0.05734595),
        (0.2, 0.03223076, -0.02508016, -0.02508016),
        (0.5213115, 0.03974618, -0.003112201, -0.003112201),
        (1, 0.0437015, 0.05906005, 0.05906005),
    ]
)

iceMinGenCurve = AnimationCurve(
    [
        (0, 0.001006186, 0.04270955, 0.04270955),
        (0.04285895, 0.001102524, 0.07020532, 3.843779),
        (0.4812723, 0.1877913, -0.6817608, -0.6817608),
        (0.8474102, 0.005548154, -0.1337805, -0.1337805),
        (0.9992933, 0.002213031, -0.001644637, -0.001644637),
    ]
)
