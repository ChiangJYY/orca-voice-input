"""Automated self-tests for VoiceControlPanel (src/control_panel.py).

Verifies:
1. Pure helpers: hotkey VK/keysym mapping, proxy validation, Windows Startup .lnk
   create/delete (in an isolated temporary directory — never touches real Startup!).
2. Dedicated daemon thread mode:
   - Open, read default config into all 4 tabs.
   - Modify every parameter across all 4 tabs (engine, API key show/hide, proxy,
     hotkey capture + Esc cancel, sound, autostart, polish level/timeout/custom
     prompt, phonetic_aliases add/update/delete, mic device refresh/select,
     live level meter start/tick/stop, acoustic presets, AGC/min_band_rms sliders,
     HUD follow_caret, subtitle_show_all, subtitle_font_size).
   - Save -> verify exact config_saver dict structure & preservation of extra keys,
     autostart_setter callback, and success toast.
   - Validation guardrails & restore_recommended_defaults().
   - Repeated open() / bring_to_front() singleton behavior (no duplicate windows/threads).
   - Clean close() with zero leaked UI threads, mic streams, or hotkey hooks, plus reopen.
3. Shared Tk master mode (`master=tk.Tk()`): Toplevel lifecycle without killing master.
"""

from __future__ import annotations

import copy
import gc
import tempfile
import threading
import time
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.config import DEFAULT_CONFIG
from src.control_panel import (
    DEFAULT_POLISH_PROMPT,
    RECOMMENDED_VALUES,
    VoiceControlPanel,
    get_autostart_enabled,
    normalize_device_list,
    set_autostart_enabled,
    tk_keysym_to_hotkey_name,
    validate_proxy_address,
    vk_to_hotkey_name,
)


def _make_sample_config() -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["paste"]["restore_delay_ms"] = 456  # Sentinel unrelated key to confirm preservation
    cfg["gemini"]["live_model"] = "gemini-3.5-transcribe-live"
    return cfg


class ControlPanelHelperTests(unittest.TestCase):
    def test_hotkey_mappings(self) -> None:
        self.assertEqual(vk_to_hotkey_name(0xA5), "right_alt")
        self.assertEqual(vk_to_hotkey_name(0x77), "f8")
        self.assertEqual(vk_to_hotkey_name(0x14), "caps_lock")
        self.assertEqual(vk_to_hotkey_name(0x13), "pause")
        self.assertEqual(vk_to_hotkey_name(0xB3), "media_play_pause")
        # Arbitrary external mic HID key falls back cleanly to vk:0x..
        self.assertEqual(vk_to_hotkey_name(0xE9), "vk:0xe9")
        self.assertIsNone(vk_to_hotkey_name(0x1B))  # Esc cancels capture

        self.assertEqual(tk_keysym_to_hotkey_name("Alt_R", 0xA5), "right_alt")
        self.assertEqual(tk_keysym_to_hotkey_name("F8", 0x77), "f8")
        self.assertEqual(tk_keysym_to_hotkey_name("Caps_Lock", 0x14), "caps_lock")
        self.assertEqual(tk_keysym_to_hotkey_name("Pause", 0x13), "pause")
        self.assertIsNone(tk_keysym_to_hotkey_name("Escape", 0x1B))

    def test_validate_proxy_address(self) -> None:
        self.assertEqual(validate_proxy_address("")[:2], (True, "auto"))
        self.assertEqual(validate_proxy_address("auto")[:2], (True, "auto"))
        self.assertEqual(validate_proxy_address("127.0.0.1:7897")[:2], (True, "127.0.0.1:7897"))
        self.assertEqual(
            validate_proxy_address("http://127.0.0.1:7897")[:2],
            (True, "http://127.0.0.1:7897"),
        )
        self.assertEqual(
            validate_proxy_address("socks5://127.0.0.1:1080")[:2],
            (True, "socks5://127.0.0.1:1080"),
        )
        self.assertFalse(validate_proxy_address("http://127.0.0.1:99999")[0])
        self.assertFalse(validate_proxy_address("bad proxy address")[0])
        self.assertFalse(validate_proxy_address("ftp://127.0.0.1:21")[0])

    def test_normalize_device_list(self) -> None:
        devs = normalize_device_list([(1, "USB Boom Mic"), (2, "Headset Mic")])
        self.assertIsNone(devs[0][0])
        self.assertEqual(devs[1], (1, "USB Boom Mic"))
        self.assertEqual(devs[2], (2, "Headset Mic"))

    def test_autostart_shortcut_create_and_remove_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lnk = Path(tmpdir) / "OrcaVoiceInput.lnk"
            self.assertFalse(get_autostart_enabled(lnk))

            created = set_autostart_enabled(True, shortcut_path=lnk)
            self.assertTrue(created)
            self.assertTrue(get_autostart_enabled(lnk))
            self.assertTrue(lnk.is_file())

            removed = set_autostart_enabled(False, shortcut_path=lnk)
            self.assertTrue(removed)
            self.assertFalse(get_autostart_enabled(lnk))
            self.assertFalse(lnk.exists())

            # Removing again is idempotent
            self.assertTrue(set_autostart_enabled(False, shortcut_path=lnk))


class ControlPanelDedicatedThreadTests(unittest.TestCase):
    def test_full_4_tab_roundtrip_singleton_and_cleanup(self) -> None:
        state: dict[str, Any] = {
            "config": _make_sample_config(),
            "autostart": False,
            "saved_calls": [],
            "autostart_calls": [],
            "device_refresh_calls": 0,
            "live_rms": 0.0045,
        }

        def _get_cfg() -> dict[str, Any]:
            return copy.deepcopy(state["config"])

        def _save_cfg(new_cfg: dict[str, Any]) -> bool:
            state["config"] = copy.deepcopy(new_cfg)
            state["saved_calls"].append(copy.deepcopy(new_cfg))
            return True

        def _get_devices() -> list[tuple[int | None, str]]:
            state["device_refresh_calls"] += 1
            return [
                (None, "跟随系统默认麦克风（测试）"),
                (1, "[1] USB 桌面支架麦"),
                (2, "[2] 无线领夹麦"),
            ]

        def _get_live_level() -> float:
            return float(state["live_rms"])

        def _get_autostart() -> bool:
            return bool(state["autostart"])

        def _set_autostart(enabled: bool) -> bool:
            state["autostart"] = bool(enabled)
            state["autostart_calls"].append(bool(enabled))
            return True

        threads_before = {t.ident for t in threading.enumerate()}

        panel = VoiceControlPanel(
            config_getter=_get_cfg,
            config_saver=_save_cfg,
            devices_getter=_get_devices,
            live_level_getter=_get_live_level,
            autostart_getter=_get_autostart,
            autostart_setter=_set_autostart,
            use_global_hotkey_capture=False,
        )

        try:
            # 1. Open and verify singleton bring_to_front behavior
            panel.open()
            self.assertTrue(panel.wait_until_ready(timeout=5.0))
            self.assertTrue(panel.is_open)
            first_thread = panel.ui_thread
            self.assertIsNotNone(first_thread)
            self.assertEqual(panel.open_count, 1)

            # Repeated open() & bring_to_front() must NOT spawn duplicate windows/threads
            panel.open()
            panel.bring_to_front()
            self.assertEqual(panel.open_count, 1)
            self.assertGreaterEqual(panel.bring_to_front_count, 2)
            self.assertIs(panel.ui_thread, first_thread)

            # 2. Verify defaults loaded accurately across all 4 tabs
            def _check_defaults() -> dict[str, Any]:
                assert panel._var_mode is not None
                assert panel._var_transcription_mode is not None
                assert panel._var_proxy is not None
                assert panel._var_hotkey is not None
                assert panel._var_sound is not None
                assert panel._var_autostart is not None
                assert panel._var_polish_level is not None
                assert panel._var_voice_summary is not None
                assert panel._var_polish_timeout is not None
                assert panel._var_agc_gain is not None
                assert panel._var_min_band_rms is not None
                assert panel._var_follow_caret is not None
                assert panel._var_floating_mic is not None
                assert panel._var_subtitle_show_all is not None
                assert panel._var_subtitle_font_size is not None
                return {
                    "mode": panel._var_mode.get(),
                    "transcription_mode": panel._var_transcription_mode.get(),
                    "proxy": panel._var_proxy.get(),
                    "hotkey": panel._var_hotkey.get(),
                    "sound": panel._var_sound.get(),
                    "autostart": panel._var_autostart.get(),
                    "polish_level": panel._var_polish_level.get(),
                    "voice_summary_enabled": panel._var_voice_summary.get(),
                    "polish_timeout": round(panel._var_polish_timeout.get(), 1),
                    "agc": panel._var_agc_gain.get(),
                    "min_band_rms": round(panel._var_min_band_rms.get(), 4),
                    "follow_caret": panel._var_follow_caret.get(),
                    "floating_mic_enabled": panel._var_floating_mic.get(),
                    "subtitle_show_all": panel._var_subtitle_show_all.get(),
                    "subtitle_font_size": panel._var_subtitle_font_size.get(),
                    "aliases": panel._collect_aliases_from_tree(),
                }

            defaults = panel.run_on_ui(_check_defaults)
            self.assertEqual(defaults["mode"], "gemini_live")
            self.assertEqual(defaults["transcription_mode"], "VERBATIM")
            self.assertEqual(defaults["proxy"], "auto")
            self.assertEqual(defaults["hotkey"], "right_alt")
            self.assertTrue(defaults["sound"])
            self.assertFalse(defaults["autostart"])
            self.assertEqual(defaults["polish_level"], "light")
            self.assertTrue(defaults["voice_summary_enabled"])
            self.assertEqual(defaults["polish_timeout"], 2.2)
            self.assertEqual(defaults["agc"], 32.0)
            self.assertEqual(defaults["min_band_rms"], 0.0012)
            self.assertTrue(defaults["follow_caret"])
            self.assertTrue(defaults["floating_mic_enabled"])
            self.assertTrue(defaults["subtitle_show_all"])
            self.assertEqual(defaults["subtitle_font_size"], 13)
            self.assertEqual(defaults["aliases"].get("欧卡"), "Orca")

            # 3. Modify all 4 tabs through UI widgets & methods
            def _modify_all_tabs() -> dict[str, Any]:
                # --- Tab 1: Basic ---
                panel.select_tab("basic")
                assert panel._var_mode is not None
                assert panel._var_api_key is not None
                assert panel._var_proxy is not None
                assert panel._var_sound is not None
                assert panel._var_autostart is not None
                assert panel._entry_api_key is not None

                panel._var_mode.set("dashscope_live")
                assert panel._var_transcription_mode is not None
                panel._var_transcription_mode.set("SMART")
                panel._var_api_key.set("demo-test-bailian-1234567890")
                # Verify show/hide password toggle
                self.assertEqual(panel._entry_api_key.cget("show"), "•")
                panel._toggle_api_key_visibility()
                self.assertEqual(panel._entry_api_key.cget("show"), "")
                panel._toggle_api_key_visibility()
                self.assertEqual(panel._entry_api_key.cget("show"), "•")

                panel._var_proxy.set("127.0.0.1:7897")

                # Hotkey recording: test Esc cancel first, then capture F8
                panel.toggle_hotkey_recording()
                self.assertTrue(panel._capturing_hotkey)
                panel._on_window_keypress(SimpleNamespace(keysym="Escape", keycode=0x1B))  # type: ignore[arg-type]
                self.assertFalse(panel._capturing_hotkey)
                self.assertEqual(panel._var_hotkey.get(), "right_alt")  # type: ignore[union-attr]

                panel.toggle_hotkey_recording()
                self.assertTrue(panel._capturing_hotkey)
                panel._on_window_keypress(SimpleNamespace(keysym="F8", keycode=0x77))  # type: ignore[arg-type]
                self.assertFalse(panel._capturing_hotkey)
                self.assertEqual(panel._var_hotkey.get(), "f8")  # type: ignore[union-attr]

                panel._var_sound.set(False)
                panel._var_autostart.set(True)

                # --- Tab 2: Polish & Aliases ---
                panel.select_tab("polish")
                assert panel._var_polish_level is not None
                assert panel._var_polish_timeout is not None
                assert panel._txt_custom_prompt is not None
                assert panel._tree_aliases is not None

                panel._var_polish_level.set("custom")
                panel._on_polish_level_changed()
                assert panel._var_voice_summary is not None
                panel._var_voice_summary.set(False)
                panel._var_polish_timeout.set(3.1)
                panel._on_polish_timeout_changed()

                panel._txt_custom_prompt.delete("1.0", "end")
                panel._txt_custom_prompt.insert("1.0", "只做极简标点修正，保留专业术语。")

                # Add a new alias and delete an existing alias ("奥卡")
                self.assertTrue(panel.add_or_update_alias("系统拖板", "系统托盘"))
                for iid in panel._tree_aliases.get_children():
                    if panel._tree_aliases.item(iid, "values")[0] == "奥卡":
                        panel._tree_aliases.selection_set(iid)
                        break
                deleted_cnt = panel.delete_selected_aliases()
                self.assertEqual(deleted_cnt, 1)

                # --- Tab 3: Audio & Live Meter ---
                panel.select_tab("audio")
                assert panel._var_device_label is not None
                assert panel._var_agc_gain is not None
                assert panel._var_min_band_rms is not None

                panel.refresh_devices(user_triggered=True)
                # Select device index 2
                panel._var_device_label.set("[2] 无线领夹麦")

                # Test presets
                panel.apply_mic_preset("near_lav")
                self.assertEqual(panel._var_agc_gain.get(), 10.0)
                self.assertAlmostEqual(panel._var_min_band_rms.get(), 0.0032, places=4)

                # Set custom slider values
                panel._var_agc_gain.set(24.0)
                panel._on_agc_changed()
                panel._var_min_band_rms.set(0.0025)
                panel._on_min_band_rms_changed()

                # Start live mic test and pump one tick
                panel.toggle_mic_test()
                self.assertTrue(panel._mic_test_active)
                mic_label_text = panel._lbl_mic_rms.cget("text") if panel._lbl_mic_rms else ""
                panel.toggle_mic_test()
                self.assertFalse(panel._mic_test_active)

                # --- Tab 4: HUD ---
                panel.select_tab("hud")
                assert panel._var_follow_caret is not None
                assert panel._var_floating_mic is not None
                assert panel._var_subtitle_show_all is not None
                assert panel._var_subtitle_font_size is not None

                panel._var_follow_caret.set(False)
                assert panel._var_floating_mic is not None
                panel._var_floating_mic.set(False)
                assert panel._var_floating_mode is not None
                assert panel._var_cursor_follow_offset_x is not None
                assert panel._var_cursor_follow_offset_y is not None
                panel._var_floating_mode.set("cursor_follow")
                panel._on_floating_mode_selected()
                panel._var_cursor_follow_offset_x.set(144)
                panel._var_cursor_follow_offset_y.set(-48)
                panel._on_cursor_offset_slider_changed()
                panel._var_subtitle_show_all.set(False)
                panel._update_hud_preview()
                panel._var_subtitle_font_size.set(16)
                panel._on_font_size_changed()

                # Save!
                save_ok = panel.save_settings()
                status_txt = panel._lbl_status.cget("text") if panel._lbl_status else ""
                return {
                    "save_ok": save_ok,
                    "status_txt": status_txt,
                    "mic_label_text": mic_label_text,
                }

            res = panel.run_on_ui(_modify_all_tabs)
            self.assertTrue(res["save_ok"])
            self.assertIn("已保存并实时生效", res["status_txt"])
            self.assertIn("0.0045", res["mic_label_text"])
            self.assertIn("人声触发", res["mic_label_text"])

            # 4. Assert exact saved dict structure & autostart callback
            self.assertEqual(len(state["saved_calls"]), 1)
            saved = state["saved_calls"][0]
            self.assertEqual(saved["mode"], "dashscope_live")
            self.assertEqual(saved["gemini"]["transcription_mode"], "SMART")
            self.assertEqual(saved["dashscope"]["api_key"], "demo-test-bailian-1234567890")
            self.assertEqual(saved["gemini"]["proxy"], "127.0.0.1:7897")
            self.assertEqual(saved["hotkey"]["key"], "f8")
            self.assertFalse(saved["sound"]["enabled"])

            self.assertEqual(saved["polish"]["level"], "custom")
            self.assertTrue(saved["polish"]["enabled"])
            self.assertFalse(saved["polish"]["voice_summary_enabled"])
            self.assertEqual(saved["polish"]["timeout_sec"], 3.1)
            self.assertEqual(saved["polish"]["custom_prompt"], "只做极简标点修正，保留专业术语。")
            self.assertTrue(saved["dashscope"]["dashscope_polish_enabled"])
            self.assertEqual(saved["dashscope"]["polish_timeout_sec"], 3.1)

            for alias_map in (
                saved["phonetic_aliases"],
                saved["gemini"]["phonetic_aliases"],
                saved["dashscope"]["phonetic_aliases"],
            ):
                self.assertEqual(alias_map.get("系统拖板"), "系统托盘")
                self.assertEqual(alias_map.get("欧卡"), "Orca")
                self.assertNotIn("奥卡", alias_map)

            self.assertEqual(saved["audio"]["device"], 2)
            self.assertEqual(saved["gemini"]["agc_max_gain"], 24.0)
            self.assertEqual(saved["dashscope"]["agc_max_gain"], 24.0)
            self.assertTrue(saved["gemini"]["agc_enabled"])
            self.assertEqual(saved["gemini"]["client_vad_min_band_rms"], 0.0025)
            self.assertEqual(saved["dashscope"]["client_vad_min_band_rms"], 0.0025)
            self.assertEqual(saved["gemini"]["client_vad_max_onset_rms"], 0.005)

            self.assertFalse(saved["hud"]["follow_caret"])
            self.assertFalse(saved["hud"]["floating_mic_enabled"])
            self.assertEqual(saved["hud"]["floating_mode"], "cursor_follow")
            self.assertEqual(saved["hud"]["cursor_follow_offset_x"], 144)
            self.assertEqual(saved["hud"]["cursor_follow_offset_y"], -48)
            self.assertFalse(saved["hud"]["subtitle_show_all"])
            self.assertEqual(saved["hud"]["subtitle_font_size"], 16)

            # Unrelated keys preserved (including new polish/hud subkeys from config.py)
            self.assertEqual(saved["paste"]["restore_delay_ms"], 456)
            self.assertEqual(saved["gemini"]["live_model"], "gemini-3.5-transcribe-live")
            if "gemini_model" in DEFAULT_CONFIG.get("polish", {}):
                self.assertEqual(
                    saved["polish"]["gemini_model"],
                    DEFAULT_CONFIG["polish"]["gemini_model"],
                )
            if "subtitle_max_height" in DEFAULT_CONFIG.get("hud", {}):
                self.assertEqual(
                    saved["hud"]["subtitle_max_height"],
                    DEFAULT_CONFIG["hud"]["subtitle_max_height"],
                )

            # Autostart setter called with True
            self.assertEqual(state["autostart_calls"], [True])
            self.assertTrue(state["autostart"])

            # 5. Test validation rejection (invalid proxy & empty custom prompt)
            def _test_validation_and_restore() -> tuple[bool, bool, dict[str, Any]]:
                assert panel._var_proxy is not None
                assert panel._txt_custom_prompt is not None
                panel._var_proxy.set("http://127.0.0.1:99999")
                bad_proxy_ok = panel.save_settings()

                panel._var_proxy.set("auto")
                panel._txt_custom_prompt.delete("1.0", "end")
                empty_prompt_ok = panel.save_settings()

                # Restore recommended defaults (keeps API key intact!)
                panel.restore_recommended_defaults()
                panel.restore_default_polish_prompt()
                ok_after, cfg_after, _ = panel.build_config_payload()
                self.assertTrue(ok_after)
                assert cfg_after is not None
                return bad_proxy_ok, empty_prompt_ok, cfg_after

            bad_proxy_ok, empty_prompt_ok, rec_cfg = panel.run_on_ui(_test_validation_and_restore)
            self.assertFalse(bad_proxy_ok)
            self.assertFalse(empty_prompt_ok)
            self.assertEqual(len(state["saved_calls"]), 1)  # Rejected saves did not invoke callback
            self.assertEqual(rec_cfg["mode"], RECOMMENDED_VALUES["mode"])
            self.assertEqual(rec_cfg["gemini"]["transcription_mode"], "VERBATIM")
            self.assertEqual(rec_cfg["hotkey"]["key"], RECOMMENDED_VALUES["hotkey"])
            self.assertEqual(rec_cfg["dashscope"]["api_key"], "demo-test-bailian-1234567890")
            self.assertEqual(rec_cfg["polish"]["level"], "light")
            self.assertTrue(rec_cfg["polish"]["voice_summary_enabled"])
            self.assertEqual(rec_cfg["polish"]["timeout_sec"], 2.2)
            self.assertEqual(rec_cfg["polish"]["custom_prompt"], DEFAULT_POLISH_PROMPT)
            self.assertEqual(rec_cfg["gemini"]["agc_max_gain"], 30.0)
            self.assertEqual(rec_cfg["gemini"]["client_vad_min_band_rms"], 0.0012)
            self.assertTrue(rec_cfg["hud"]["follow_caret"])
            self.assertTrue(rec_cfg["hud"]["floating_mic_enabled"])
            self.assertTrue(rec_cfg["hud"]["subtitle_show_all"])
            self.assertEqual(rec_cfg["hud"]["subtitle_font_size"], 13)

            # 6. Close panel cleanly and verify zero leaked threads
            panel.close(wait=True)
            self.assertFalse(panel.is_open)
            self.assertIsNone(panel.ui_thread)
            self.assertFalse(first_thread.is_alive())

            # Reopen after close -> reads latest saved state cleanly!
            panel.open()
            self.assertTrue(panel.wait_until_ready(timeout=5.0))
            self.assertEqual(panel.open_count, 2)
            reloaded_mode = panel.run_on_ui(
                lambda: panel._var_mode.get() if panel._var_mode else ""
            )
            reloaded_autostart = panel.run_on_ui(
                lambda: panel._var_autostart.get() if panel._var_autostart else False
            )
            self.assertEqual(reloaded_mode, "dashscope_live")
            self.assertTrue(reloaded_autostart)
        finally:
            panel.close(wait=True)

        gc.collect()
        time.sleep(0.05)
        leaked = [
            t.name
            for t in threading.enumerate()
            if t.ident not in threads_before and t.name == "voice-control-panel"
        ]
        self.assertEqual(leaked, [], f"检测到残留控制面板线程: {leaked}")


class ControlPanelSharedMasterTests(unittest.TestCase):
    def test_shared_tk_master_toplevel_lifecycle(self) -> None:
        master = tk.Tk()
        master.withdraw()
        saved_holder: list[dict[str, Any]] = []
        try:
            panel = VoiceControlPanel(
                config_getter=_make_sample_config,
                config_saver=lambda cfg: saved_holder.append(cfg) or True,
                devices_getter=lambda: [(None, "默认麦")],
                autostart_getter=lambda: False,
                autostart_setter=lambda _v: True,
                master=master,
                use_global_hotkey_capture=False,
            )
            panel.open()
            master.update()
            self.assertTrue(panel.is_open)
            self.assertEqual(panel.open_count, 1)

            # Second open reuses existing Toplevel
            panel.open()
            master.update()
            self.assertEqual(panel.open_count, 1)
            self.assertEqual(panel.bring_to_front_count, 1)

            # Toggle subtitle_show_all and save
            assert panel._var_subtitle_show_all is not None
            panel._var_subtitle_show_all.set(True)
            self.assertTrue(panel.save_settings())
            self.assertEqual(len(saved_holder), 1)
            self.assertTrue(saved_holder[0]["hud"]["subtitle_show_all"])

            # Closing destroys Toplevel only, leaving master intact
            panel.close()
            master.update()
            self.assertFalse(panel.is_open)
            self.assertTrue(bool(master.winfo_exists()))
        finally:
            master.destroy()


class AppTrayControlPanelIntegrationTests(unittest.TestCase):
    def test_tray_default_action_hot_reload_and_dual_tk_safety(self) -> None:
        import json
        from src.app import VoiceInputApp
        from src.config import load_config
        from src.tray import AppState

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg = _make_sample_config()
            cfg["gemini"]["standby_enabled"] = False
            cfg["sound"]["enabled"] = False
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
            fake_autostart = {"enabled": False}
            app.control_panel._autostart_getter = lambda: fake_autostart["enabled"]
            app.control_panel._autostart_setter = lambda val: (
                fake_autostart.__setitem__("enabled", bool(val)) or True
            )

            try:
                self.assertTrue(app.hud.start(timeout_sec=4.0))
                self.assertNotEqual(app.hud.get_hwnd(), 0)

                menu_items = list(app.tray._tray.menu.items)
                first_item = menu_items[0]
                self.assertIn("打开控制面板", str(first_item.text))
                self.assertTrue(first_item.default)

                app.tray._handle_open_panel(app.tray._tray, first_item)
                self.assertTrue(app.control_panel._ready_event.wait(timeout=4.0))
                self.assertTrue(app.control_panel.is_open)

                devs = app.get_input_devices()
                self.assertGreaterEqual(len(devs), 1)
                self.assertIsNone(devs[0][0])

                bars, rms = app.get_live_mic_level()
                self.assertEqual(len(bars), 20)
                self.assertGreaterEqual(rms, 0.0)

                save_done = {"ok": False}
                done_ev = threading.Event()

                def _run_on_ui() -> None:
                    try:
                        p = app.control_panel
                        assert p._var_mode is not None
                        assert p._var_hotkey is not None
                        assert p._var_polish_level is not None
                        assert p._var_polish_timeout is not None
                        assert p._var_agc_gain is not None
                        assert p._var_min_band_rms is not None
                        assert p._var_follow_caret is not None
                        assert p._var_subtitle_show_all is not None
                        assert p._var_subtitle_font_size is not None
                        assert p._var_autostart is not None
                        p._var_mode.set("dashscope_live")
                        assert p._var_transcription_mode is not None
                        p._var_transcription_mode.set("SMART")
                        p._var_hotkey.set("f8")
                        p._var_polish_level.set("light")
                        assert p._var_voice_summary is not None
                        p._var_voice_summary.set(False)
                        p._var_polish_timeout.set(1.8)
                        p._var_agc_gain.set(22.0)
                        p._var_min_band_rms.set(0.0020)
                        p._var_follow_caret.set(False)
                        assert p._var_floating_mic is not None
                        p._var_floating_mic.set(False)
                        p._var_subtitle_show_all.set(False)
                        p._var_subtitle_font_size.set(15)
                        p._var_autostart.set(True)
                        p.add_or_update_alias("系统拖板", "系统托盘")
                        save_done["ok"] = p.save_settings()
                    finally:
                        done_ev.set()

                assert app.control_panel._win is not None
                app.control_panel._win.after(10, _run_on_ui)
                self.assertTrue(done_ev.wait(timeout=4.0))
                self.assertTrue(save_done["ok"])

                disk_cfg = load_config(cfg_path)
                self.assertEqual(disk_cfg["mode"], "dashscope_live")
                self.assertEqual(disk_cfg["gemini"]["transcription_mode"], "SMART")
                self.assertEqual(disk_cfg["hotkey"]["key"], "f8")
                self.assertEqual(disk_cfg["polish"]["level"], "light")
                self.assertFalse(disk_cfg["polish"]["voice_summary_enabled"])
                self.assertEqual(disk_cfg["polish"]["timeout_sec"], 1.8)
                self.assertEqual(app.gemini_live.transcription_mode, "SMART")
                self.assertEqual(disk_cfg["gemini"]["agc_max_gain"], 22.0)
                self.assertEqual(disk_cfg["gemini"]["client_vad_min_band_rms"], 0.0020)
                self.assertEqual(disk_cfg["gemini"]["phonetic_aliases"].get("系统拖板"), "系统托盘")
                self.assertFalse(disk_cfg["hud"]["follow_caret"])
                self.assertFalse(disk_cfg["hud"]["floating_mic_enabled"])
                self.assertFalse(disk_cfg["hud"]["subtitle_show_all"])
                self.assertEqual(disk_cfg["hud"]["subtitle_font_size"], 15)
                self.assertTrue(fake_autostart["enabled"])

                self.assertEqual(app.mode, "dashscope_live")
                self.assertEqual(app.hotkey.key_name, "f8")
                self.assertEqual(app.hud.get_engine_badge_name(), "百炼")
                self.assertFalse(app.hud._subtitle_show_all)
                self.assertEqual(app.hud._subtitle_font_size, 15)
                self.assertFalse(app.hud._follow_caret)
                self.assertFalse(app.floating_mic.enabled)
                app.toggle_floating_mic()
                self.assertTrue(app.floating_mic.enabled)

                app.control_panel.close(wait=True, timeout=4.0)
                self.assertFalse(app.control_panel.is_open)
                self.assertFalse(app._stopping)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertTrue(app.hud._thread is not None and app.hud._thread.is_alive())

                app.open_control_panel()
                self.assertTrue(app.control_panel._ready_event.wait(timeout=4.0))
                self.assertTrue(app.control_panel.is_open)
                app.control_panel.close(wait=True, timeout=4.0)
            finally:
                app._cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
