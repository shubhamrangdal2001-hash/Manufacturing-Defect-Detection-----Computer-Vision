from pathlib import Path

from defect_detection.data.splitter import Sample, split_samples


def test_split_is_reproducible_and_disjoint():
    samples = [
        Sample(Path(f"{label}_{index}.jpg"), Path(f"{label}_{index}.xml"), label)
        for label in ["a", "b"]
        for index in range(20)
    ]
    first = split_samples(samples, seed=42)
    second = split_samples(samples, seed=42)
    assert first == second
    train, val, test = first
    assert len(train) == 28
    assert len(val) == 6
    assert len(test) == 6
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
