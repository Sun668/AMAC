"""Synthetic interface demo. No dataset or sensor installation required."""

from pathlib import Path
import sys
import numpy as np
from models import AMAC


def demo(path):
    model = AMAC(path)
    rng = np.random.default_rng(42)
    for i, channel in enumerate(model.channels):
        item = model.observe_logits(
            channel,
            rng.normal(size=len(model.labels)),
            np.zeros(3),
            np.zeros(int(model.w["widths"][i])),
        )
        label = int(item["reported"])
        print(
            channel,
            np.round(item["scores"], 4),
            "waiting" if label < 0 else model.labels[label],
        )


if __name__ == "__main__":
    demo(Path(sys.argv[1]))
