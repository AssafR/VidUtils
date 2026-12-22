"""Preview or delete duplicate reference images before scanning videos."""

import math

import numpy as np
from tqdm import tqdm

from vidutils.breaks.locate_breaks import PreparedReference


def find_duplicates(
    prepared: list[PreparedReference], threshold: float, normalize: bool,
    *, show_progress: bool = False,
) -> list[tuple[int, int]]:
    """Return (duplicate, retained) indices, without chaining near matches."""
    retained: set[int] = set()
    duplicates: list[tuple[int, int]] = []
    boxes = [item.boxes[len(item.boxes) // 2] for item in prepared]
    with tqdm(total=math.comb(len(prepared), 2), desc="Comparing references",
              unit="pair", disable=not show_progress) as progress:
        for index, candidate in enumerate(prepared):
            representative = None
            for earlier in range(index):
                similar = np.array_equal(boxes[index], boxes[earlier]) or (
                    prepared[earlier].minimum_mse(boxes[index], normalize) <= threshold
                    and candidate.minimum_mse(boxes[earlier], normalize) <= threshold
                )
                if similar and earlier in retained and representative is None:
                    representative = earlier
                progress.update()
            if representative is None:
                retained.add(index)
            else:
                duplicates.append((index, representative))
    return duplicates
