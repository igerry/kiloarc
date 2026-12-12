"""The history view an MTP step passes to verification: the same IDs as the joined list, without the copy."""
import pytest

from qwen4_speculative import Extended


@pytest.mark.parametrize("base_size", [0, 1, 3, 7, 50])
@pytest.mark.parametrize("extra_size", [1, 2, 4])
def test_matches_joined_list(base_size, extra_size):
    base = list(range(100, 100 + base_size))
    extra = list(range(900, 900 + extra_size))
    view, joined = Extended(base, extra), base + extra
    assert len(view) == len(joined)
    assert list(view) == joined
    for index in range(-len(joined), len(joined)):
        assert view[index] == joined[index]
    size = len(joined)
    for start in range(-size - 2, size + 3):
        for stop in range(-size - 2, size + 3):
            assert view[start:stop] == joined[start:stop]
        assert view[start:] == joined[start:]
        assert view[:start] == joined[:start]
    for n in range(1, 6):
        assert view[-n:] == joined[-n:]


def test_out_of_range_and_steps():
    view = Extended([1, 2], [3])
    with pytest.raises(IndexError):
        view[3]
    with pytest.raises(IndexError):
        view[-4]
    with pytest.raises(ValueError):
        view[::2]


def test_does_not_copy_the_base():
    base = [1, 2, 3]
    view = Extended(base, [4])
    base.append(5)
    assert len(view) == 5 and view[-2:] == [5, 4]
