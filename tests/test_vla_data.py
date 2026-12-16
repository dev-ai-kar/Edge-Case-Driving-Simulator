"""Splits and label smoothing in vla/data.py (synthetic frames, no downloads)."""
import numpy as np

from vla import data as D


def _frames(n_eps=20, per=10, source="fork_clean"):
    n = n_eps * per
    keys = np.zeros((n, 4), np.float32)
    keys[:, 0] = 1
    keys[::2, 2] = 1                                   # tap left every other frame
    return D.Frames(images=np.zeros((n, 64, 64, 3), np.uint8), keys=keys, intent=np.zeros(n, np.int32),
                    episode=np.repeat([f"e{i}" for i in range(n_eps)], per), source=np.array([source] * n),
                    perturbed=np.zeros(n, np.uint8), xz=np.zeros((n, 2), np.float32), soft=keys.copy())


def test_episode_split_never_shares_an_episode():
    f = D.Frames.concat([_frames(source="fork_clean"), _frames(source="fork_dart")])
    f.episode = np.char.add(f.source.astype(str), f.episode.astype(str))
    tr, va, te = D.episode_split(f)
    assert (tr.astype(int) + va + te == 1).all()
    for a, b in [(tr, va), (tr, te), (va, te)]:
        assert not set(f.episode[a]) & set(f.episode[b])
    for src in ("fork_clean", "fork_dart"):             # every source appears in every split
        assert all((m & (f.source == src)).any() for m in (tr, va, te))


def test_smoothing_averages_taps_within_an_episode_only():
    f = _frames(n_eps=2, per=10)
    soft = D.smooth_keys(f.keys, f.episode)
    assert np.allclose(soft[2:8, 2], [0.6, 0.4, 0.6, 0.4, 0.6, 0.4])   # tapping 50% of the time -> ~0.5
    assert np.allclose(soft[:, 0], 1)                                   # constant keys stay constant
    assert soft[9, 2] == D.smooth_keys(f.keys[:10], f.episode[:10])[9, 2]   # nothing leaks across episodes


def test_fork_instructions_come_from_text_not_id():
    assert D._intent("fork", "Always take left") == 0
    assert D._intent("fork", "Always take right") == 1
    assert D._intent("track", "Drive") == 0
