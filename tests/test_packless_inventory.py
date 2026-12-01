"""Pack-free cold start on distinct synthetic layouts with real OCR."""
import cv2
import numpy as np
import pytest

from ugm.core.explorer import UIElementCandidate
from ugm.core.types import NormalizedRect
from ugm.server import UGMContext, create_server


def forbidden(*args, **kwargs):
    pytest.fail("Read-only inventory must not dispatch input or record knowledge")


async def call(server, **kwargs):
    result = await server.call_tool("explore_interactive_elements", {"scan_mode": "inventory", **kwargs})
    assert not result.is_error
    return result.structured_content.get("result", result.structured_content)


@pytest.mark.asyncio
@pytest.mark.parametrize("layout,labels,positions", [
    ("vertical", ["Launch", "Hangar", "Settings"], [(50, 120), (50, 245), (50, 370)]),
    ("bottom", ["Shuffle", "Rules", "Resume"], [(50, 405), (340, 405), (615, 405)]),
    ("symbols", [], []),
])
async def test_real_ocr_without_goal_or_pack(tmp_path, monkeypatch, layout, labels, positions):
    pytest.importorskip("rapidocr_onnxruntime")
    path = tmp_path / f"{layout}.png"
    frame = np.full((460, 850, 3), 25, dtype=np.uint8)
    for label, (x, y) in zip(labels, positions):
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    if not labels:
        cv2.circle(frame, (420, 225), 50, (200, 200, 200), -1)
    assert cv2.imwrite(str(path), frame)
    ctx = UGMContext(db_path=tmp_path / "empty.db", skills_pack_dir=None,
                     offline_fixture=str(path), ocr_intra_op_threads=2)
    try:
        for method in ("click", "hover", "press_keys"):
            monkeypatch.setattr(ctx.input_controller, method, forbidden)
        monkeypatch.setattr(ctx.storage, "record_ui_state", forbidden)
        changes = tuple(ctx.storage.db.get_connection().iterdump())
        server = create_server(ctx)
        out = await call(server, max_results=6)
        assert out["observation_source"] == "offline_fixture"
        assert out["status"] == ("observed_labels" if labels else "no_readable_labels")
        assert {row["label"].casefold() for row in out["candidates"]} == set(map(str.casefold, labels))
        assert not out["action_suggested"]
        assert all(not row["interactivity_verified"] and row["bbox_normalized"] for row in out["candidates"])
        assert tuple(ctx.storage.db.get_connection().iterdump()) == changes
    finally:
        ctx.storage.db.close()


@pytest.mark.asyncio
async def test_duplicate_and_limit_are_based_on_all_readings(tmp_path, monkeypatch):
    ctx = UGMContext(db_path=tmp_path / "mock.db", ocr_backend="mock", skills_pack_dir=None,
                     offline_fixture="tests/fixtures/sim_fixture.png")
    try:
        def candidate(text, y, score=.95, source="ocr"):
            bbox = NormalizedRect(.1, y, .2, .05)
            return UIElementCandidate(text, "button", bbox, bbox.center, text,
                                      details={"source": source, "raw_score": score})

        monkeypatch.setattr(ctx.explorer, "discover_interactive_elements", lambda *a, **kw: [
            candidate("Continue", .05),
            candidate("Settings", .90),
            candidate("ＣＯＮＴＩＮＵＥ", .60),
            candidate("Click Central", .02, source="contour"),
            candidate("Outside", .99),
            candidate("Invalid confidence", .03, score=float("nan")),
        ])
        out = await call(create_server(ctx), max_results=1)
        assert out["count"] == 1 and out["total_labels"] == 2 and out["truncated"]
        row, = out["candidates"]
        assert row["label"] == "Continue" and row["occurrences_in_scan"] == 2
        assert row["bbox_normalized"] is None and not row["interactivity_verified"]
        assert "suggested_action" not in row and "observation_id" not in row
    finally:
        ctx.storage.db.close()


@pytest.mark.asyncio
async def test_inventory_and_goal_share_budget(tmp_path, monkeypatch):
    ctx = UGMContext(db_path=tmp_path / "budget.db", ocr_backend="mock", skills_pack_dir=None,
                     offline_fixture="tests/fixtures/sim_fixture.png")
    try:
        calls = []
        def scan(frame, *, roi, scan_mode):
            calls.append(scan_mode)
            return []

        monkeypatch.setattr(ctx.explorer, "discover_interactive_elements", scan)
        server = create_server(ctx)
        with pytest.raises(ValueError, match="does not accept a goal"):
            await call(server, goal="Start", session_scan_budget=2)
        first = await call(server, session_scan_budget=2)
        sid = first["session"]["id"]
        assert first["session"]["scans_remaining"] == 1
        assert first["status"] == "no_readable_labels"
        result = await server.call_tool("explore_interactive_elements", {
            "goal": "Start", "exploration_session_id": sid,
        })
        out = result.structured_content.get("result", result.structured_content)
        assert out["session"]["scans_remaining"] == 0
        with pytest.raises(ValueError, match="exhausted"):
            await call(server, exploration_session_id=sid)
        assert calls == ["text", "text"]
    finally:
        ctx.storage.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scale", [1, 2])
async def test_visual_inventory_is_anonymous_and_handles_small_shapes(tmp_path, monkeypatch, scale):
    image = np.full((460, 850, 3), 24, dtype=np.uint8)
    cv2.circle(image, (70, 120), 11, (255, 255, 255), -1)
    cv2.circle(image, (115, 120), 11, (255, 255, 255), -1)
    cv2.rectangle(image, (400, 280), (468, 320), (255, 255, 255), 2)
    cv2.rectangle(image, (610, 50), (670, 85), (0, 0, 0), -1)
    path = tmp_path / "visual.png"
    assert cv2.imwrite(str(path), cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
    ctx = UGMContext(db_path=tmp_path / "visual.db", skills_pack_dir=None,
                     offline_fixture=str(path), ocr_backend="mock")
    try:
        for method in ("click", "hover", "press_keys"):
            monkeypatch.setattr(ctx.input_controller, method, forbidden)
        monkeypatch.setattr(ctx.ocr_engine, "read_text", forbidden)
        before = tuple(ctx.storage.db.get_connection().iterdump())
        server = create_server(ctx)
        out = await call(server, scan_mode="visual_inventory", session_scan_budget=2)
        assert out["status"] == "observed_regions" and not out["action_suggested"]
        regions = out["candidates"]
        assert len(regions) == 4
        assert sum(r["bbox_normalized"]["width"] < 0.04 for r in regions) == 2
        assert all(set(r) == {"bbox_normalized", "interactivity_verified", "region_kind"}
                   and not r["interactivity_verified"] and r["region_kind"] == "unclassified"
                   for r in regions)
        cropped = await call(server, scan_mode="visual_inventory", roi=[0, .1, .25, .4],
                             exploration_session_id=out["session"]["id"], max_results=1)
        assert cropped["total_regions"] == 2 and cropped["truncated"]
        assert cropped["candidates"][0]["bbox_normalized"]["y"] > .2
        assert cropped["session"]["scans_remaining"] == 0
        assert tuple(ctx.storage.db.get_connection().iterdump()) == before
    finally:
        ctx.storage.db.close()


@pytest.mark.asyncio
async def test_empty_visual_inventory_does_not_guess_and_rejects_scope_changes(tmp_path, monkeypatch):
    from dataclasses import replace

    from ugm.core.safety import SafetyViolationError
    from ugm import server as server_module

    path = tmp_path / "blank.png"
    assert cv2.imwrite(str(path), np.full((200, 400, 3), 75, dtype=np.uint8))
    ctx = UGMContext(db_path=tmp_path / "blank.db", offline_fixture=str(path),
                     skills_pack_dir=None, ocr_backend="mock")
    try:
        server = create_server(ctx)
        empty = await call(server, scan_mode="visual_inventory")
        assert empty["status"] == "no_distinct_regions"
        assert empty["candidates"] == [] and empty["total_regions"] == 0
        assert not empty["action_suggested"]

        original = server_module.observe_regions

        def replace_scope(*args):
            result = original(*args)
            ctx.window_manager.set_mock_window(replace(ctx.window_manager.current_window))
            return result

        monkeypatch.setattr(server_module, "observe_regions", replace_scope)
        with pytest.raises(SafetyViolationError, match="changed"):
            await call(server, scan_mode="visual_inventory")
    finally:
        ctx.storage.db.close()
