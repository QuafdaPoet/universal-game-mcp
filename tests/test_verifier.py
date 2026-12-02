"""
Unit tests for UGM action verifier (visual diffing, selection verification).
"""

import cv2
import numpy as np
import pytest

from ugm.core.verifier import ActionVerifier
from ugm.core.capture import CaptureManager, FixtureBackend
from ugm.core.ocr import RapidOCREngine
from ugm.core.input import InputController
from ugm.core.window import WindowManager
from ugm.core.types import WindowInfo, NormalizedRect


def test_visual_diff_verification():
    frame1 = np.zeros((200, 200, 3), dtype=np.uint8)
    frame2 = frame1.copy()

    # Create a small changed patch
    cv2.rectangle(frame2, (50, 50), (100, 100), (255, 255, 255), -1)

    wm = WindowManager()
    cap = CaptureManager(backend_override=FixtureBackend(frame1))
    ocr = RapidOCREngine(use_cls=False)
    inp = InputController(wm, dry_run_default=True)

    verifier = ActionVerifier(cap, ocr, inp)

    res = verifier.verify_selection(frame1, frame2)
    assert res.verified is True
    assert res.diff_ratio > 0.05


def test_visual_diff_no_change_fails():
    frame1 = np.ones((200, 200, 3), dtype=np.uint8) * 100
    frame2 = frame1.copy()

    wm = WindowManager()
    cap = CaptureManager(backend_override=FixtureBackend(frame1))
    ocr = RapidOCREngine(use_cls=False)
    inp = InputController(wm, dry_run_default=True)

    verifier = ActionVerifier(cap, ocr, inp)

    res = verifier.verify_selection(frame1, frame2, min_diff_ratio=0.01)
    assert res.verified is False
    assert res.diff_ratio == 0.0


def test_unrelated_background_change_does_not_verify_target_region():
    before = np.zeros((460, 850, 3), dtype=np.uint8)
    after = before.copy()
    after[30:110, 650:770] = 255
    wm = WindowManager()
    verifier = ActionVerifier(CaptureManager(backend_override=FixtureBackend(before)),
                              None, InputController(wm, dry_run_default=True))

    # Legacy unscoped verification indicates only a visible change.
    global_change = verifier.verify_selection(before, after)
    assert global_change.verified
    assert global_change.diff_ratio == pytest.approx(9600 / (850 * 460))
    target = NormalizedRect(.1, .3, .2, .2)
    localized = verifier.verify_selection(before, after, roi=target)
    assert not localized.verified and localized.diff_ratio == 0


@pytest.mark.parametrize(("pre", "post", "status"), [
    (["Running"], [" Paused "], "transition_observed"),
    (["PAUSED"], ["PAUSED"], "already_satisfied"),
    (["Running"], ["Fast Forward"], "not_observed"),
    (["Running"], ["Unpaused"], "not_observed"),
    ([], ["Paused"], "unreadable"),
    (["Running"], [], "unreadable"),
    (["Running", "Paused"], ["Paused"], "ambiguous"),
    (["Running"], ["Paused", "PAUSED"], "ambiguous"),
    (["Running"], ["Running", "Paused"], "ambiguous"),
    (["Uncertain"], ["Paused"], "unexpected_baseline"),
])
def test_text_transition_needs_two_distinct_unambiguous_states(pre, post, status):
    from types import SimpleNamespace

    target = NormalizedRect(.10, .80, .50, .15)
    before = np.zeros((100, 100, 3), dtype=np.uint8)
    after = before.copy()
    after[80:95, 10:60] = 255

    def read_text(frame, *, roi, event_tag):
        assert roi == target
        return SimpleNamespace(items=[
            SimpleNamespace(text=label) for label in (pre if frame is before else post)
        ])

    verifier = ActionVerifier(None, SimpleNamespace(read_text=read_text), None)
    result = verifier.verify_selection(
        before, after, roi=target, expected_text="Paused", expected_pre_text="Running"
    )
    assert result.verified is (status == "transition_observed")
    assert result.details["transition_status"] == status
