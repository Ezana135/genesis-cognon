"""Learnable gesture DTW — unfamiliar labels, episode gating."""

from cognon_v1.core.gesture import (
    GestureEpisodeTracker,
    GestureLibrary,
    dtw_distance,
    normalize_landmarks,
)


def _wave_seq(n=12, amp=1.0):
    # synthetic horizontal oscillation of a 2-d feature
    out = []
    for i in range(n):
        x = amp * ((i % 4) - 1.5)
        out.append([x, 0.1 * i, 0.5])
    return out


def _still_seq(n=12):
    return [[0.0, 0.0, 0.5] for _ in range(n)]


def test_dtw_identical_near_zero():
    s = _wave_seq()
    d, align = dtw_distance(s, s)
    assert d < 0.05
    assert align > 0


def test_learn_unfamiliar_label_and_reject_still():
    lib = GestureLibrary(accept_threshold=0.25, reject_threshold=0.5)
    lib.add("zorble", _wave_seq(), positive=True)
    lib.add("zorble", _wave_seq(amp=0.9), positive=True)
    lib.add("zorble", _still_seq(), positive=False)

    hit = lib.classify(_wave_seq(amp=1.05))
    assert hit["status"] == "recognized"
    assert hit["label"] == "zorble"

    miss = lib.classify(_still_seq())
    assert miss["status"] in ("rejected", "uncertain")
    assert miss.get("label") is None


def test_correction_via_negative_example():
    lib = GestureLibrary(accept_threshold=0.3, reject_threshold=0.55)
    lib.add("wave", _wave_seq(), positive=True)
    # mistaken still labeled wave — correct by adding negative
    lib.add("wave", _still_seq(), positive=False)
    still = lib.classify(_still_seq())
    assert still.get("label") is None


def test_episode_emits_once():
    tracker = GestureEpisodeTracker(end_after_quiet_frames=2)
    rec = {"status": "recognized", "label": "wave", "distance": 0.1}
    e1 = tracker.update(rec)
    assert e1 and e1["phase"] == "START"
    e2 = tracker.update(rec)
    assert e2 is None  # ONGOING — no spam
    quiet = {"status": "rejected", "label": None}
    assert tracker.update(quiet) is None
    end = tracker.update(quiet)
    assert end and end["phase"] == "END"


def test_normalize_landmarks():
    pts = [[10.0, 20.0], [12.0, 20.0]]
    rel = normalize_landmarks(pts, wrist=[10.0, 20.0], scale=2.0)
    assert rel[0] == [0.0, 0.0]
    assert abs(rel[1][0] - 1.0) < 1e-9


def test_runtime_teach_unfamiliar_gesture():
    from pathlib import Path
    import tempfile
    from cognon_v1.core.runtime import CognonRuntime

    def seq(amp):
        return [[amp * ((i % 4) - 1.5), 0.1 * i, 0.5] for i in range(12)]

    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "g.sqlite")
        rt.teach_gesture("zorble", seq(1.0), positive=True)
        rt.teach_gesture("zorble", seq(0.9), positive=True)
        rt.teach_gesture("zorble", [[0, 0, 0.5]] * 12, positive=False)
        hit = rt.recognize_gesture(seq(1.05))
        assert hit["recognition"]["status"] == "recognized"
        assert hit["recognition"]["label"] == "zorble"
        # correction: still as negative of zorble
        rt.teach_gesture("zorble", [[0, 0, 0.5]] * 12, positive=False)
        miss = rt.recognize_gesture([[0, 0, 0.5]] * 12)
        assert miss["recognition"].get("label") is None
        rt.store.close()
