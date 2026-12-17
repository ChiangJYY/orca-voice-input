"""Comprehensive regression tests for UI positioning, disconnected/error status, and HUD/mic hardening.

Covers:
1. [P1-1] Floating mic positioning with multi-line chat `control_rect` (Orca / WeChat / browser):
   zero overlap with input box, bottom-left '+' button, bottom toolbar, and Send button;
   dual-monitor & negative-coordinate work-area clamping; fallback to caret offset without `control_rect`.
2. [P2-1] HUD horizontal centering via `control_rect` (never thrown off the left edge when caret is
   at far left of chat box), plus `EditableFocusResult.to_anchor_result()` propagation & dual-monitor bounds.
3. [P0-3 UI] `disconnected` and `error` recording capsule rendering in `FloatingHUD` and passthrough
   from `VoiceInputApp._on_cloud_status` (red/amber alert pill, hidden fake waveform bars, zero
   misleading "正在聆听", zero "Esc"/"取消" text across all states, plus audio duration-limit warning).
4. [P2-1] `FloatingHUD` high-frequency `preview` queue coalescing, optimized `_wrap_all_lines`
   pixel-exactness & low Tcl measure call count, atomic upward resize, and `ButtonRelease-1`
   pointer-inside-capsule validation (drag-outside release does NOT stop recording).
5. [P2-1] `FloatingMicButton` x64 `GetForegroundWindow.restype == wintypes.HWND` and 20fps
   recording/polishing animation frame caching.
6. [P2-1] `VoiceInputApp` lock protection against start + rapid stop / rapid cancel races.
"""

from __future__ import annotations

import copy
import json
import tempfile
import threading
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from src.app import VoiceInputApp
from src.caret_locator import (
    AnchorResult,
    EditableFocusResult,
    compute_floating_mic_pos,
    compute_hud_window_pos,
)
from src.config import DEFAULT_CONFIG
from src.floating_mic import FloatingMicButton, _user32 as mic_user32
from src.hud import FloatingHUD, _normalize_recording_status, _wrap_all_lines
from src.tray import AppState


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


class PositioningUnitTests(unittest.TestCase):
    def test_multiline_chat_control_rect_avoids_plus_toolbar_and_send(self) -> None:
        left_wa = (0, 0, 2560, 1400)
        right_wa = (2560, 0, 5120, 1400)
        btn = 46

        # Case 1: Orca bottom-docked multi-line chat box on right 2K monitor, caret at top-left!
        ctrl_orca = (3000, 1250, 4400, 1380)
        caret_top_left = (3016, 1264, 3018, 1286)
        plus_btn = (3010, 1336, 3050, 1372)
        bottom_toolbar = (3008, 1332, 3450, 1376)
        send_btn = (4340, 1336, 4390, 1374)

        x, y = compute_floating_mic_pos(
            anchor_rect=caret_top_left,
            work_area=right_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="uia_caret",
            control_rect=ctrl_orca,
        )
        mic_rect = (x, y, x + btn, y + btn)
        self.assertFalse(_rects_overlap(mic_rect, ctrl_orca), f"悬浮麦不应压盖多行输入框: {mic_rect} vs {ctrl_orca}")
        self.assertFalse(_rects_overlap(mic_rect, plus_btn), f"悬浮麦压盖左下角 '+': {mic_rect}")
        self.assertFalse(_rects_overlap(mic_rect, bottom_toolbar), f"悬浮麦压盖底部工具栏: {mic_rect}")
        self.assertFalse(_rects_overlap(mic_rect, send_btn), f"悬浮麦压盖发送键: {mic_rect}")
        # Flipped cleanly above top-right safe zone
        self.assertLessEqual(y + btn, ctrl_orca[1])
        self.assertGreaterEqual(x, right_wa[0] + 8)
        self.assertLessEqual(x + btn, right_wa[2] - 8)
        self.assertGreaterEqual(y, right_wa[1] + 8)
        self.assertLessEqual(y + btn, right_wa[3] - 8)

        # Case 2: Mid-screen WeChat / browser multi-line chat box with caret at top-left
        ctrl_wechat = (500, 520, 1280, 680)
        caret_wc = (516, 534, 518, 556)
        wc_plus = (510, 636, 550, 672)
        x2, y2 = compute_floating_mic_pos(
            anchor_rect=caret_wc,
            work_area=left_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="caret",
            control_rect=ctrl_wechat,
        )
        mic_rect2 = (x2, y2, x2 + btn, y2 + btn)
        self.assertFalse(_rects_overlap(mic_rect2, ctrl_wechat), f"微信多行框不应被压盖: {mic_rect2}")
        self.assertFalse(_rects_overlap(mic_rect2, wc_plus))
        self.assertGreaterEqual(x2, ctrl_wechat[2], "应停靠在输入框外侧右/右下安全区")

        # Case 3: Multi-line chat box flush against right edge of monitor (no room to right)
        ctrl_flush_right = (1920, 520, 2552, 680)
        x3, y3 = compute_floating_mic_pos(
            anchor_rect=(1936, 534, 1938, 556),
            work_area=left_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="uia_caret",
            control_rect=ctrl_flush_right,
        )
        mic_rect3 = (x3, y3, x3 + btn, y3 + btn)
        self.assertFalse(_rects_overlap(mic_rect3, ctrl_flush_right))
        self.assertGreaterEqual(y3, ctrl_flush_right[3])
        self.assertLessEqual(x3 + btn, left_wa[2] - 8)

        # Case 4: Bottom-right corner flush chat box on negative-X secondary monitor (left of primary)
        neg_wa = (-1920, 0, 0, 1040)
        ctrl_neg = (-620, 910, -8, 1030)
        xn, yn = compute_floating_mic_pos(
            anchor_rect=(-604, 924, -602, 946),
            work_area=neg_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="uia_caret",
            control_rect=ctrl_neg,
        )
        mic_rect_n = (xn, yn, xn + btn, yn + btn)
        self.assertFalse(_rects_overlap(mic_rect_n, ctrl_neg))
        self.assertGreaterEqual(xn, neg_wa[0] + 8)
        self.assertLessEqual(xn + btn, neg_wa[2] - 8)
        self.assertGreaterEqual(yn, neg_wa[1] + 8)
        self.assertLessEqual(yn + btn, neg_wa[3] - 8)

        # Case 5: Narrow bottom-docked chat box (< 620px wide) shifts right outside to avoid HUD collision
        ctrl_narrow = (3100, 1250, 3560, 1380)
        x_nar, y_nar = compute_floating_mic_pos(
            anchor_rect=(3116, 1264, 3118, 1286),
            work_area=right_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="uia_caret",
            control_rect=ctrl_narrow,
        )
        self.assertGreaterEqual(x_nar, ctrl_narrow[2])
        self.assertLessEqual(y_nar + btn, ctrl_narrow[1])

        # Case 6: No control_rect -> falls back cleanly to caret offset
        xf, yf = compute_floating_mic_pos(
            anchor_rect=(600, 400, 602, 422),
            work_area=left_wa,
            btn_w=btn,
            btn_h=btn,
            anchor_kind="caret",
            control_rect=None,
        )
        self.assertEqual((xf, yf), (612, 430))

    def test_hud_centers_on_control_rect_not_far_left_caret(self) -> None:
        right_wa = (2560, 0, 5120, 1400)
        win_w, win_h, pill_y, pill_h = 560, 182, 122, 56

        # Wide Orca chat box on right monitor; caret is at far left (x=3016)
        ctrl = (3000, 1200, 4200, 1340)
        caret = (3016, 1214, 3018, 1236)

        hx, hy = compute_hud_window_pos(
            anchor_rect=caret,
            work_area=right_wa,
            win_w=win_w,
            win_h=win_h,
            pill_y=pill_y,
            pill_h=pill_h,
            gap_px=12,
            prefer_mode="above",
            control_rect=ctrl,
        )
        expected_cx = (ctrl[0] + ctrl[2]) // 2  # 3600
        self.assertEqual(hx, expected_cx - win_w // 2, f"HUD 应基于 control_rect 居中于 {expected_cx}, 实际 hx={hx}")
        self.assertGreaterEqual(hx, ctrl[0], "HUD 不应因光标在最左侧而被甩出输入框左侧！")
        self.assertLessEqual(hx + win_w, ctrl[2])
        # Pill bottom sits gap_px above control top (1200 - 12 = 1188)
        self.assertEqual(hy + pill_y + pill_h, ctrl[1] - 12)

        # EditableFocusResult.to_anchor_result() preserves control_rect automatically
        focus = EditableFocusResult(
            anchor_rect=caret,
            anchor_kind="uia_caret",
            control_rect=ctrl,
            work_area=right_wa,
            fg_hwnd=100,
            focus_hwnd=101,
            process_id=1234,
            source="uia_caret",
        )
        anchor = focus.to_anchor_result()
        self.assertEqual(anchor.control_rect, ctrl)

        # Dual-monitor clamping when control_rect is near left edge of left monitor
        left_wa = (0, 0, 2560, 1400)
        lx, ly = compute_hud_window_pos(
            anchor_rect=(20, 1200, 22, 1222),
            work_area=left_wa,
            win_w=win_w,
            win_h=win_h,
            pill_y=pill_y,
            pill_h=pill_h,
            control_rect=(10, 1180, 260, 1320),
        )
        self.assertGreaterEqual(lx, left_wa[0] + 8)
        self.assertLessEqual(lx + win_w, left_wa[2] - 8)
        self.assertGreaterEqual(ly, left_wa[1] + 8)
        self.assertLessEqual(ly + win_h, left_wa[3] - 8)


class HudStatusWrapAndClickTests(unittest.TestCase):
    def test_status_normalization_never_fakes_listening(self) -> None:
        self.assertEqual(_normalize_recording_status("connecting"), ("connecting", "连接云端中…"))
        self.assertEqual(_normalize_recording_status("reconnecting"), ("reconnecting", "重连云端中…"))
        self.assertEqual(_normalize_recording_status("listening"), ("listening", "正在聆听"))
        self.assertEqual(_normalize_recording_status("connected"), ("listening", "正在聆听"))

        dk, dt = _normalize_recording_status("disconnected")
        self.assertEqual(dk, "disconnected")
        self.assertNotIn("正在聆听", dt)
        self.assertIn("断开", dt)
        self.assertNotIn("ESC", dt.upper())
        self.assertNotIn("取消", dt)

        ek, et = _normalize_recording_status("error")
        self.assertEqual(ek, "error")
        self.assertNotIn("正在聆听", et)
        self.assertNotIn("ESC", et.upper())
        self.assertNotIn("取消", et)

    def test_fast_wrap_all_lines_matches_char_by_char_and_reduces_measure_calls(self) -> None:
        class _ProportionalMockFont:
            def __init__(self) -> None:
                self.calls = 0

            def _char_w(self, ch: str) -> int:
                if ch == " ":
                    return 4
                if ch in "ilI.,;:!|":
                    return 5
                if ch in "WMm@":
                    return 11
                if ord(ch) < 128:
                    return 8
                return 14

            def measure(self, s: str) -> int:
                self.calls += 1
                return sum(self._char_w(c) for c in s)

        long_text = (
            "这是一段用于验证长文本换行性能与像素精确一致性的中英混合字幕，"
            "包含 Orca、Gemini Live、DashScope WebSocket、control_rect 以及 1234567890。"
        ) * 8
        max_w = 460

        ref_font = _ProportionalMockFont()
        ref_lines: list[str] = []
        cur = ""
        for ch in " ".join(long_text.split()):
            cand = cur + ch
            if cur and ref_font.measure(cand) > max_w:
                ref_lines.append(cur)
                cur = ch.lstrip()
            else:
                cur = cand
        if cur:
            ref_lines.append(cur)

        fast_font = _ProportionalMockFont()
        fast_lines = _wrap_all_lines(long_text, fast_font, max_w)  # type: ignore[arg-type]
        self.assertEqual(fast_lines, ref_lines, "优化后的换行结果必须与逐字测宽 100% 一致")
        self.assertLess(
            fast_font.calls,
            len(long_text) // 4,
            f"测宽调用次数应大幅下降 (calls={fast_font.calls}, chars={len(long_text)})",
        )

    def test_hud_disconnected_error_styles_preview_coalesce_and_release_bounds(self) -> None:
        stop_ev = threading.Event()
        stop_calls = {"n": 0}

        def _on_stop() -> None:
            stop_calls["n"] += 1
            stop_ev.set()

        hud = FloatingHUD(
            {"enabled": True, "follow_caret": True, "done_flash_ms": 250, "error_flash_ms": 250},
            on_stop_click=_on_stop,
        )
        self.assertTrue(hud.start(timeout_sec=4.0))
        try:
            anchor = AnchorResult(
                rect=(220, 420, 222, 442),
                source="test_ctrl",
                work_area=(0, 0, 1920, 1040),
                prefer_mode="above",
                control_rect=(200, 400, 1000, 520),
            )
            hud.show_recording(
                start_monotonic=time.monotonic(),
                get_levels=lambda: ([0.35] * 20, 0.03),
                hotkey_label="右 Alt",
                anchor=anchor,
                initial_status="正在聆听",
            )
            time.sleep(0.18)
            self.assertTrue(hud.is_visible())

            # Verify HUD centered horizontally on control_rect (cx = 600), not caret (x = 221)
            hx, _ = hud.get_last_position()
            st_sub = hud.get_subtitle_render_state()
            win_w = int(st_sub.get("win_w", 560))
            self.assertLess(abs((hx + win_w // 2) - 600), 12, f"HUD 未按 control_rect 居中: hx={hx}, win_w={win_w}")

            # 1. Switch to `disconnected`: must render alert pill, hide waveform bars, zero "正在聆听", zero Esc/取消
            hud.set_recording_status("disconnected")
            time.sleep(0.14)
            rec_st = hud.get_recording_status_state()
            self.assertEqual(rec_st["status_kind"], "disconnected")
            self.assertIn("pill_rec_disconnected", rec_st["pill_key"])
            self.assertFalse(rec_st["bars_visible"], "断连态不应继续显示假装聆听的波形条")
            rendered_dis = " | ".join(hud.get_rendered_texts())
            self.assertNotIn("正在聆听", rendered_dis)
            self.assertIn("断开", rendered_dis)
            self.assertNotIn("ESC", rendered_dis.upper())
            self.assertNotIn("取消", rendered_dis)

            # 2. Switch to `error`: red alert pill, zero "正在聆听", zero Esc/取消
            hud.set_recording_status("error")
            time.sleep(0.14)
            rec_err = hud.get_recording_status_state()
            self.assertEqual(rec_err["status_kind"], "error")
            self.assertIn("pill_rec_error", rec_err["pill_key"])
            self.assertFalse(rec_err["bars_visible"])
            rendered_err = " | ".join(hud.get_rendered_texts())
            self.assertNotIn("正在聆听", rendered_err)
            self.assertNotIn("ESC", rendered_err.upper())
            self.assertNotIn("取消", rendered_err)

            # 3. Switch back to `reconnecting` -> `listening`: bars restored
            hud.set_recording_status("reconnecting")
            time.sleep(0.10)
            self.assertEqual(hud.get_recording_status_state()["status_kind"], "reconnecting")
            hud.set_recording_status("listening")
            time.sleep(0.10)
            rec_ok = hud.get_recording_status_state()
            self.assertEqual(rec_ok["status_kind"], "listening")
            self.assertTrue(rec_ok["bars_visible"])

            # 4. High-frequency preview burst -> coalesced to latest frame & bottom pill stays anchored
            pill_before = hud.get_pill_screen_rect()
            for i in range(60):
                hud.update_preview(f"高频字幕第{i}帧：" + ("实时字幕自动扩高测试内容，" * ((i % 6) + 2)))
            time.sleep(0.20)
            sub_after = hud.get_subtitle_render_state()
            self.assertTrue(sub_after["full_text"].startswith("高频字幕第59帧："))
            pill_after = hud.get_pill_screen_rect()
            self.assertEqual(pill_after[1], pill_before[1], "字幕扩高时底部胶囊屏幕 Y 坐标应保持锚定不跳动")

            # 5. Audio limit warning shown even alongside active subtitles
            hud.set_mic_warning("已达单次录音上限 (300s)，请点击结束")
            time.sleep(0.12)
            rendered_warn = " | ".join(hud.get_rendered_texts())
            self.assertIn("录音上限", rendered_warn)
            self.assertNotIn("ESC", rendered_warn.upper())
            self.assertNotIn("取消", rendered_warn)

            # 6. ButtonRelease-1 boundary validation:
            #    Press inside pill, drag OUTSIDE capsule, release -> MUST NOT trigger stop!
            pl, pt, pr, pb = hud.get_pill_screen_rect()
            cx, cy = (pl + pr) // 2, (pt + pb) // 2
            self.assertTrue(hud.is_point_in_capsule(cx, cy))
            self.assertFalse(hud.is_point_in_capsule(pl - 120, pt - 120))

            ev_done = threading.Event()

            def _sim_drag_out_then_click_in() -> None:
                hud._on_tk_press(SimpleNamespace(x_root=cx, y_root=cy))
                hud._on_tk_release(SimpleNamespace(x_root=pl - 150, y_root=pt - 150))
                ev_done.set()

            assert hud._root is not None
            hud._root.after(0, _sim_drag_out_then_click_in)
            self.assertTrue(ev_done.wait(timeout=2.0))
            time.sleep(0.12)
            self.assertEqual(stop_calls["n"], 0, "拖出胶囊外释放鼠标不应触发结束录音！")

            #    Now press inside pill and release INSIDE pill -> MUST trigger stop!
            ev_done2 = threading.Event()

            def _sim_click_inside() -> None:
                hud._on_tk_press(SimpleNamespace(x_root=cx, y_root=cy))
                hud._on_tk_release(SimpleNamespace(x_root=cx, y_root=cy))
                ev_done2.set()

            hud._root.after(0, _sim_click_inside)
            self.assertTrue(ev_done2.wait(timeout=2.0))
            self.assertTrue(stop_ev.wait(timeout=2.0), "在胶囊内释放鼠标应触发结束录音！")
            self.assertEqual(stop_calls["n"], 1)
        finally:
            hud.stop()


class FloatingMicHardeningTests(unittest.TestCase):
    def test_x64_get_foreground_window_restype_and_anim_cache(self) -> None:
        self.assertIs(
            mic_user32.GetForegroundWindow.restype,
            wintypes.HWND,
            "floating_mic._user32.GetForegroundWindow.restype 必须显式声明为 wintypes.HWND",
        )

        btn = FloatingMicButton(on_toggle=lambda: None, enabled=True, auto_poll=False)
        btn._app_state = AppState.RECORDING
        btn._size_px = 46
        btn._anim_start_mono = 100.0

        render_calls = {"n": 0}
        from src import floating_mic as fm_mod

        orig_render = fm_mod.render_floating_mic_bgra

        def _counting_render(*args: Any, **kwargs: Any) -> bytes:
            render_calls["n"] += 1
            return orig_render(*args, **kwargs)

        with patch.object(fm_mod, "render_floating_mic_bgra", side_effect=_counting_render):
            # Simulate 3 full seconds at 20fps (60 ticks) -> must hit cache after 1 cycle (<= 24 renders!)
            for tick in range(60):
                fake_now = 100.0 + tick * 0.05
                with patch.object(fm_mod.time, "monotonic", return_value=fake_now):
                    frame = btn._get_bgra_frame()
                    self.assertEqual(len(frame), 46 * 46 * 4)

        self.assertLessEqual(
            render_calls["n"],
            btn._anim_cache_steps,
            f"20fps 动画帧应复用缓存，60 帧内渲染次数不应超过 {btn._anim_cache_steps}，实际={render_calls['n']}",
        )


class AppStatusPassthroughAndRaceTests(unittest.TestCase):
    def test_app_status_passthrough_audio_limit_and_start_stop_cancel_races(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["mode"] = "dashscope_live"
            cfg["gemini"]["standby_enabled"] = False
            cfg["sound"]["enabled"] = False
            cfg["audio"]["max_duration_sec"] = 30.0
            cfg["hud"]["floating_mic_enabled"] = False
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
            try:
                self.assertTrue(app.hud.start(timeout_sec=4.0))

                # 1. Verify status passthrough (connecting -> listening -> disconnected -> error) + audio limit warning
                captured_cbs: dict[str, Any] = {}
                rec_started_ev = threading.Event()
                allow_rec_finish = threading.Event()

                def _fake_start_session(on_subtitle: Any = None, on_status: Any = None) -> int:
                    captured_cbs["on_subtitle"] = on_subtitle
                    captured_cbs["on_status"] = on_status
                    if on_status:
                        on_status("connecting")
                    return 42

                def _fake_recorder_start(
                    on_pcm_chunk: Any = None,
                    on_max_duration: Any = None,
                ) -> None:
                    captured_cbs["on_pcm_chunk"] = on_pcm_chunk
                    captured_cbs["on_max_duration"] = on_max_duration
                    rec_started_ev.set()

                with (
                    patch.object(app.dashscope_live, "refresh_api_key", return_value=None),
                    patch.object(app.dashscope_live, "is_active", return_value=True),
                    patch.object(app.dashscope_live, "start_session", side_effect=_fake_start_session),
                    patch.object(app.dashscope_live, "push_pcm", return_value=None),
                    patch.object(app.dashscope_live, "cancel_session", return_value=None),
                    patch.object(app.recorder, "start", new=_fake_recorder_start),
                    patch.object(app.recorder, "abort", return_value=None),
                    patch.object(app.recorder, "get_visual_levels", return_value=([0.2] * 20, 0.02)),
                ):
                    app.toggle_recording()
                    self.assertEqual(app.state, AppState.RECORDING)
                    self.assertIsNotNone(
                        captured_cbs.get("on_max_duration"),
                        "VoiceInputApp 应将 on_max_duration 回调透传给 AudioRecorder.start",
                    )
                    time.sleep(0.14)
                    self.assertEqual(app.hud.get_recording_status_state()["status_kind"], "connecting")

                    captured_cbs["on_status"]("listening")
                    time.sleep(0.10)
                    self.assertEqual(app.hud.get_recording_status_state()["status_kind"], "listening")

                    captured_cbs["on_status"]("disconnected")
                    time.sleep(0.12)
                    dis_st = app.hud.get_recording_status_state()
                    self.assertEqual(dis_st["status_kind"], "disconnected")
                    self.assertNotIn("正在聆听", dis_st["status_text"])
                    self.assertFalse(dis_st["bars_visible"])

                    captured_cbs["on_status"]("error")
                    time.sleep(0.12)
                    err_st = app.hud.get_recording_status_state()
                    self.assertEqual(err_st["status_kind"], "error")
                    self.assertNotIn("正在聆听", err_st["status_text"])

                    # Simulate reaching max_duration_sec via Stream A's on_max_duration(float) callback
                    # AND read-only max_duration_reached property -> HUD shows audio limit warning!
                    app.recorder._max_duration_reached = True
                    captured_cbs["on_max_duration"](30.0)
                    captured_cbs["on_pcm_chunk"](b"\x00\x00" * 160, 0.01)
                    time.sleep(0.12)
                    self.assertIn("上限", app.hud.get_recording_status_state()["warning_text"])
                    app.recorder._max_duration_reached = False

                    app.cancel_recording()
                    time.sleep(0.12)
                    self.assertEqual(app.state, AppState.IDLE)
                    self.assertFalse(app.hud.is_visible())

                # 2. Race test A: slow recorder.start() interrupted by rapid cancel_recording()!
                #    Must NOT leave zombie HUD visible, leaked stream, or RECORDING state!
                in_start = threading.Event()
                release_start = threading.Event()
                aborts = {"n": 0}
                cancels: list[int] = []

                def _slow_rec_start(on_pcm_chunk: Any = None) -> None:
                    in_start.set()
                    release_start.wait(timeout=2.0)

                def _track_abort() -> None:
                    aborts["n"] += 1

                def _track_cancel(sid: int = 0) -> None:
                    cancels.append(sid)

                with (
                    patch.object(app.dashscope_live, "refresh_api_key", return_value=None),
                    patch.object(app.dashscope_live, "is_active", return_value=True),
                    patch.object(app.dashscope_live, "start_session", return_value=77),
                    patch.object(app.dashscope_live, "cancel_session", side_effect=_track_cancel),
                    patch.object(app.recorder, "start", side_effect=_slow_rec_start),
                    patch.object(app.recorder, "abort", side_effect=_track_abort),
                ):
                    t_start = threading.Thread(target=app.toggle_recording)
                    t_start.start()
                    self.assertTrue(in_start.wait(timeout=2.0))

                    t_cancel = threading.Thread(target=app.cancel_recording)
                    t_cancel.start()
                    time.sleep(0.05)
                    release_start.set()

                    t_start.join(timeout=2.5)
                    t_cancel.join(timeout=2.5)
                    time.sleep(0.15)

                    self.assertEqual(app.state, AppState.IDLE)
                    self.assertFalse(app.is_recording())
                    self.assertFalse(app.hud.is_visible(), "竞态取消后绝不能残留学僵尸录音 HUD！")
                    self.assertGreaterEqual(aborts["n"], 1)
                    self.assertIn(77, cancels)

                # 3. Race test B: slow recorder.start() interrupted by rapid stop_recording()!
                in_start2 = threading.Event()
                release_start2 = threading.Event()
                cancels2: list[int] = []

                def _slow_rec_start2(on_pcm_chunk: Any = None) -> None:
                    in_start2.set()
                    release_start2.wait(timeout=2.0)

                with (
                    patch.object(app.dashscope_live, "refresh_api_key", return_value=None),
                    patch.object(app.dashscope_live, "is_active", return_value=True),
                    patch.object(app.dashscope_live, "start_session", return_value=88),
                    patch.object(app.dashscope_live, "cancel_session", side_effect=lambda s=0: cancels2.append(s)),
                    patch.object(app.recorder, "start", side_effect=_slow_rec_start2),
                    patch.object(app.recorder, "abort", return_value=None),
                    patch.object(app.recorder, "stop", return_value=(np.empty(0, dtype=np.float32), 0.0)),
                ):
                    t_s2 = threading.Thread(target=app.toggle_recording)
                    t_s2.start()
                    self.assertTrue(in_start2.wait(timeout=2.0))

                    t_stop2 = threading.Thread(target=app.stop_recording)
                    t_stop2.start()
                    time.sleep(0.05)
                    release_start2.set()

                    t_s2.join(timeout=2.5)
                    t_stop2.join(timeout=2.5)
                    time.sleep(0.15)

                    self.assertEqual(app.state, AppState.IDLE)
                    self.assertFalse(app.is_recording())
                    self.assertFalse(app.hud.is_visible(), "竞态快速停录后 HUD 应干净隐藏！")
                    self.assertIn(88, cancels2)
            finally:
                app._cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
