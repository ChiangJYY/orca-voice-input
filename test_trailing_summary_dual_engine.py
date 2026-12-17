"""Comprehensive multi-round boundary & live dual-engine stress test for trailing voice summary.

Covers:
1. Group 1 (0ms local): 30+ boundary cases for `detect_trailing_summary_intent`
   - Short / command-only protection ("总结一下", "帮我总结一下", "把这段话做一个总结", etc.)
   - Mid-text mentions of "总结" / "做一个总结" & boss's exact 18:08:58 meta-talk -> NEVER triggers
   - Negated / past-tense trailing mentions -> NEVER triggers
   - Explicit speech self-ref -> `direct_summary` with deterministic command stripping
   - Implicit colloquial variants -> `route_llm`
2. Group 2 (Live DashScope `qwen-flash`, dead proxy injected to prove strict `trust_env=False, proxy=None`):
   - Normal long speech without cue -> faithful output (`was_summarized=False`)
   - Mid-text mentions + boss 18:08:58 + external tasks + negation -> `was_summarized=False`
   - Short command-only boundary protection -> `was_summarized=False`
   - 13 natural colloquial trailing summary variants (including boss 17:14:16 real log) -> 100% `was_summarized=True`,
     trailing command stripped, all key facts retained, verbosity compressed
   - `voice_summary_enabled=False` toggle check
3. Group 3 (Live DashScope E2E Streaming `qwen3-asr-flash-realtime` + `qwen-flash`, dead proxy injected):
   - Real TTS -> real WebSocket streaming -> normal speech vs explicit trailing summary vs implicit trailing summary
4. Group 4 (Live Gemini `gemini-3.5-flash-lite` cross-check):
   - Verifies identical shared-module behavior on Gemini path (normal, anti-false-trigger, direct & colloquial summary)
5. Group 5 (FloatingHUD `"已总结上屏"` vs `"已上屏"` toast verification).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.dashscope_live import DashScopeLiveEngine, resolve_dashscope_api_key
from src.gemini_live import detect_and_apply_proxy
from src.hud import FloatingHUD
from src.polisher import polish_full_transcript
from src.voice_summary import (
    detect_trailing_summary_intent,
    has_trailing_summary_cue,
    parse_voice_summary_output,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_trailing_summary_dual_engine")


VERBOSE_THREE_TASKS = (
    "嗯那个，就是今天下午咱们开会的时候呢，我想到有三个事情得赶紧安排下去，"
    "第一个就是技术部小王得在周五前把订单支付超时的问题修好，老有客户反馈卡顿；"
    "第二个呢就是市场部小李明天上午把双十二海报初稿发群里让大家看看；"
    "第三个啊就是运营那边别忘了把第三季度预算明细核对一遍，下周一交张总签字。"
)

REQUIRED_THREE_TASK_FACTS: list[tuple[str, list[tuple[str, ...]]]] = [
    ("任务1-小王/支付/周五/卡顿", [("小王",), ("支付",), ("周五",), ("卡顿", "超时")]),
    ("任务2-小李/海报/明天/群里", [("小李",), ("海报",), ("明天", "次日")]),
    ("任务3-运营/预算/下周一/张总", [("运营",), ("预算",), ("下周一",), ("张总",)]),
]

# Detail-rich long monologue with numbers, parameters, file paths, constraints, sequential steps,
# exceptions, and spoken self-correction to verify detailed structured summary preserves EVERY detail!
DETAILED_CONSTRAINTS_MONOLOGUE = (
    "嗯那个，就是关于咱们语音输入系统这次灰度上线的事儿啊，我仔细说一下具体要求，千万别漏掉细节。"
    "首先第一步呢，技术部张工要先备份 ./config.json 这个配置文件，"
    "然后把阿里云百炼的采样率固定在 16kHz，超时阈值改成 2.2 秒，失败重试最多 3 次，"
    "不对不对，不是 3 次，是最多重试 2 次，而且单次耗时超过 500 毫秒就要在日志里打告警。"
    "其次第二步呢，上线环境仅限公司内网机器，必须走国内直连，绝对不能走本地代理端口 7897，"
    "唯独测试账号白名单里的 3 台海外节点除外。"
    "最后第三步啊，就是周三，哦不对不是周三，是周四下午三点开始先灰度放量 20%，"
    "观察满 15 分钟确认零报错之后，由李经理拍板才能全量推送，如果中间错误率超过 1% 就立刻回滚。"
)

REQUIRED_DETAILED_FACTS: list[tuple[str, list[tuple[str, ...]]]] = [
    ("步骤1-张工/备份/config.json", [("张工",), ("备份",), ("config.json",)]),
    ("参数-16kHz/2.2秒/重试2次/500毫秒", [("16kHz", "16khz", "16KHz"), ("2.2",), ("2次", "2 次", "两次"), ("500",)]),
    ("约束-内网/直连/7897", [("内网",), ("直连",), ("7897",)]),
    ("例外-白名单/3台海外节点", [("白名单",), ("3台", "3 台", "三台")]),
    ("步骤3-周四下午3点/20%/15分钟/李经理/1%/回滚", [("周四",), ("20%", "百分之二十"), ("15", "十五"), ("李经理",), ("1%", "百分之一"), ("回滚",)]),
]

BOSS_REAL_1714_SUMMARY = (
    "喂，测试一下效果，还有速度。悬浮面板卡百分之百不掉，已修完并热重启生效。"
    "在途任务进度严格封顶，不虚标百分之百，完工后自动归档取消掉。"
    "把这个整理一下，把这个总结一下。"
)

BOSS_REAL_1808_META = (
    "你现在对接一下所有部门现在的任务完成情况，给我做一个简短的汇报。我想一想啊。"
    "你觉得现在还有哪些要改进的地方？还有就是，我如果有时候说很长的话，"
    "最后说完之后跟你说一个总结，反正就是这个意思。"
    "比如说，把这段话做一个总结，你可以自己去把它给总结好。如果我没有说，你就原文输出。"
)


def _synthesize_sapi_pcm16(text: str, rate: int = 0) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "tts.wav"
        text_path = Path(td) / "input.txt"
        text_path.write_text(text, encoding="utf-8")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like '*Huihui*' } | Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
            f"$s.Rate = {int(rate)}; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            f"$s.SetOutputToWaveFile('{str(wav_path)}', $fmt); "
            f"$txt = [System.IO.File]::ReadAllText('{str(text_path)}', [System.Text.Encoding]::UTF8); "
            "$s.Speak($txt); "
            "$s.Dispose();"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(f"SAPI TTS 合成失败: {proc.stderr or proc.stdout}")
        with wave.open(str(wav_path), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())

    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    if rms > 1e-4:
        arr = np.clip(arr * min(4.0, 0.12 / rms), -0.95, 0.95)
    return (arr * 32767.0).astype("<i2").tobytes()


def _silence_pcm16(sec: float) -> bytes:
    return b"\x00\x00" * int(round(sec * 16000))


# ---------------------------------------------------------------------------
# Group 1: Deterministic Local Stage-1 Detector & Boundary Matrix (0ms)
# ---------------------------------------------------------------------------


def test_1_local_detector_matrix() -> dict[str, Any]:
    logger.info("=== [Group 1] 本地 Stage-1 句尾意图检测与边界矩阵 (30+ 样本, 0ms) ===")

    # 1A. Short / command-only boundary protection -> MUST NOT trigger
    short_cases = [
        "总结一下",
        "帮我总结一下",
        "把这段话做一个总结",
        "把这段话总结一下",
        "给我总结好",
        "整理总结一下",
        "提炼一下要点",
        "今天开会总结一下",
        "请帮我把昨天那份周报总结一下发给我",
        "运营那边帮我把季度账单汇总总结一下",
    ]
    for s in short_cases:
        det = detect_trailing_summary_intent(s)
        assert not det.has_cue and det.mode == "none", f"短句/外部短任务不应触发: {s!r} -> {det}"

    # 1B. Mid-text mentions, meta-talk, negation, past-tense -> MUST NOT trigger
    non_trigger_cases = [
        BOSS_REAL_1808_META,
        "有时候我会说很大一段的话，如果我没有说让你总结的话，你就不要去总结，就把这一段话直接输出来就行了。",
        "关于第一季度的工作总结，我觉得整体完成得不错，但是下个季度我们要重点优化客户转化率和复购率。",
        "我刚才在会上提议大家做一个总结，然后明天上午九点在三号会议室继续对齐具体排期和人力安排。",
        "前面讲的三个需求都很重要，特别是性能监控和告警阈值，最后记得把上周的复盘总结带上。",
        "这个项目的阶段性总结报告我明天上午十点之前发你邮箱，顺便抄送给研发和测试同学。",
        "今天下午讨论了三个重要事项，第一修登录，第二导报表，第三提测上线，千万不要帮我总结一下。",
        "经过连续两周的压测和复盘，今天下午我们终于把整个第一季度的核心工作做了总结。",
        "如果用户最后说把这段话做一个总结，系统就会自动提炼要点，但是没说的话就必须原样输出。",
    ]
    for s in non_trigger_cases:
        det = detect_trailing_summary_intent(s)
        assert not det.has_cue and det.mode == "none", f"非句尾/否定/陈述样本误触发: {s!r} -> {det}"

    # 1C. Explicit self-referential trailing commands -> MUST be `direct_summary` & cleanly strip command
    direct_variants = [
        "把这段话做一个总结",
        "把这段话总结一下",
        "把上面我说的总结精简一下",
        "帮我把刚才这段话总结一下",
        "把前面说的提炼一下要点",
        "把以上内容整理总结一下吧，谢谢。",
    ]
    for cmd in direct_variants:
        full = f"{VERBOSE_THREE_TASKS}{cmd}"
        det = detect_trailing_summary_intent(full)
        assert det.has_cue and det.mode == "direct_summary", f"显式自指未进 direct_summary: {cmd!r} -> {det}"
        assert "小王" in det.body_text and "张总" in det.body_text, f"剥离指令误删正文: {det.body_text}"
        assert "总结" not in det.body_text and "提炼一下要点" not in det.body_text, (
            f"剥离指令残留: {det.body_text}"
        )

    # 1D. Implicit / natural colloquial trailing commands -> MUST enter `route_llm`
    route_variants = [
        "帮我总结一下",
        "给我总结好",
        "总结一下",
        "整理总结一下",
        "提炼一下要点",
        "帮我把重点列一下",
        "给我梳理成几点",
        "帮我归纳一下重点",
        "浓缩一下核心要点吧",
        "做个简短总结吧",
        "给我汇总整理好",
    ]
    for cmd in route_variants:
        full = f"{VERBOSE_THREE_TASKS}{cmd}"
        det = detect_trailing_summary_intent(full)
        assert det.has_cue and det.mode == "route_llm", f"口语句尾指令未命中 route_llm: {cmd!r} -> {det}"

    det_1714 = detect_trailing_summary_intent(BOSS_REAL_1714_SUMMARY)
    assert det_1714.has_cue and det_1714.mode == "route_llm", f"老板 17:14 原案未命中: {det_1714}"

    # 1E. Meta-framing guard immediately before explicit self-ref MUST NOT enter `direct_summary`
    meta_tail = "今天我们讨论语音输入的总结触发逻辑，我给你举个例子，比如说，把这段话做一个总结"
    det_meta = detect_trailing_summary_intent(meta_tail)
    assert det_meta.mode != "direct_summary", f"举例元讨论误进 direct_summary: {det_meta}"

    # 1F. Long external task enters `route_llm` (so Stage-2 LLM rejects external object)
    long_ext = (
        "你今天下午忙完手头的事情以后，记得抽空去把昨天我发到你邮箱里的那份技术架构周报总结一下发给我"
    )
    assert has_trailing_summary_cue(long_ext)
    assert detect_trailing_summary_intent(long_ext).mode == "route_llm"

    is_s, b_s = parse_voice_summary_output("[MODE:SUMMARY]\n1. 第一条\n2. 第二条")
    assert is_s and b_s.startswith("1. 第一条")
    is_f, b_f = parse_voice_summary_output("[MODE:FAITHFUL]\n原文保持不变。")
    assert (not is_f) and b_f == "原文保持不变。"

    logger.info("OK [Group 1]: 全部 38 条本地边界检测 100%% 通过！")
    return {
        "pass": True,
        "short_blocked": len(short_cases),
        "non_trigger_blocked": len(non_trigger_cases),
        "direct_summary_matched": len(direct_variants),
        "route_llm_matched": len(route_variants) + 1,
    }


# ---------------------------------------------------------------------------
# Group 2: Live DashScope Direct (`qwen-flash`, dead proxy injected)
# ---------------------------------------------------------------------------


def _load_test_config() -> tuple[dict[str, Any], Path | None]:
    local_cfg = PROJECT_ROOT / "config.json"
    cfg_path = local_cfg if local_cfg.is_file() else None
    if cfg_path is not None:
        return load_config(cfg_path), cfg_path
    return copy.deepcopy(DEFAULT_CONFIG), None


def test_2_dashscope_live_matrix() -> dict[str, Any]:
    logger.info("=== [Group 2] 百炼 qwen-flash 国内直连实测 (死代理注入验证 trust_env=False) ===")
    cfg, cfg_path = _load_test_config()
    ds_key, ds_src = resolve_dashscope_api_key(cfg["dashscope"], config_path=cfg_path)
    assert ds_key, f"未检测到有效百炼 API Key (source={ds_src})"

    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    # Inject a dead local proxy to guarantee DashScope strictly bypasses proxy!
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
    try:
        ds_cfg = copy.deepcopy(cfg)
        ds_cfg["mode"] = "dashscope_live"
        ds_cfg["polish"]["level"] = "light"
        ds_cfg["polish"]["voice_summary_enabled"] = True

        # 2A. Normal long speech WITHOUT summary cue -> MUST stay faithful (no secret condensing)
        normal_long = (
            "今天上午我们先把悬浮麦按钮在多显示器上的光标跟随位置全部复测了一遍，"
            "确认在记事本、浏览器输入框和微信聊天框里面都不会抢占输入焦点，"
            "而且切换回百炼直连之后响应速度比之前快了很多，下午准备把日志里的细节再过一遍。"
        )
        p_norm = polish_full_transcript(normal_long, ds_cfg, engine_mode="dashscope_live")
        logger.info(
            "[2A 普通长文忠实原文] polished=%s, summarized=%s, ms=%.0fms | in=%d -> out=%d\n  OUT: %s",
            p_norm.was_polished,
            p_norm.was_summarized,
            p_norm.elapsed_ms,
            len(normal_long),
            len(p_norm.text),
            p_norm.text,
        )
        assert p_norm.was_polished is True, f"百炼直连润色失败 (疑似代理泄漏): {p_norm}"
        assert p_norm.was_summarized is False, f"普通长文误触发总结: {p_norm.text}"
        assert len(p_norm.text) >= int(len(normal_long) * 0.80), (
            f"普通长文被私自压缩 ({len(normal_long)} -> {len(p_norm.text)}): {p_norm.text}"
        )
        for kw in ("悬浮麦按钮", "输入焦点", "百炼直连", "日志"):
            assert kw in p_norm.text, f"普通长文丢失原话关键词 {kw}: {p_norm.text}"

        # 2B. Anti-false-trigger cases (mid-text mentions + boss 18:08 + external tasks + negation)
        anti_cases = [
            ("boss_1808_meta", BOSS_REAL_1808_META, ["部门", "简短的汇报", "原文输出"]),
            (
                "mid_text_summary",
                "关于第一季度的工作总结，我觉得整体完成得不错，但是下个季度我们要重点优化客户转化率和复购率，顺便把客服响应时长压到三十秒以内。",
                ["工作总结", "转化率", "三十秒"],
            ),
            (
                "long_external_paper",
                "你今天下午忙完手头的事情以后，记得抽空去把昨天我发到你邮箱里的那份技术架构周报总结一下发给我",
                ["技术架构", "周报", "总结一下", "发给我"],
            ),
            (
                "external_person_task",
                "小王你明天上午去客户现场沟通完新版本需求以后，记得回来跟我同步一下进展，顺便帮我总结一下客户最关心的几个痛点。",
                ["小王", "客户", "总结一下"],
            ),
            (
                "negated_summary",
                "今天下午讨论了三个重要事项，第一修登录，第二导报表，第三提测上线，注意千万不要帮我总结一下。",
                ["登录", "报表", "不要"],
            ),
        ]
        anti_results: dict[str, Any] = {}
        for cid, txt, must_keep in anti_cases:
            p = polish_full_transcript(txt, ds_cfg, engine_mode="dashscope_live")
            logger.info(
                "[2B 防误触:%s] summarized=%s, ms=%.0fms | %s",
                cid,
                p.was_summarized,
                p.elapsed_ms,
                p.text,
            )
            assert p.was_polished is True, f"{cid} 未执行百炼润色: {p}"
            assert p.was_summarized is False, f"{cid} 误触发了总结: {p.text}"
            for kw in must_keep:
                assert kw in p.text, f"{cid} 缺失原话关键词 {kw}: {p.text}"
            anti_results[cid] = {"pass": True, "ms": round(p.elapsed_ms, 1)}

        # 2C. Short command-only boundary protection
        for short_cmd in ("总结一下", "帮我总结一下", "把这段话做一个总结", "今天开会总结一下"):
            p_short = polish_full_transcript(short_cmd, ds_cfg, engine_mode="dashscope_live")
            assert p_short.was_summarized is False, f"短句指令误触发总结: {short_cmd!r} -> {p_short}"
            assert "总结" in p_short.text, f"短句指令丢失原意: {short_cmd!r} -> {p_short.text}"

        # 2D. 12 natural colloquial trailing summary variants + boss 17:14 real log (13 total!)
        colloquial_variants: list[tuple[str, str, list[str]]] = [
            ("v01_direct_zuoge", "把这段话做一个总结", ["把这段话做一个总结", "做一个总结"]),
            ("v02_direct_zongjie", "把这段话总结一下", ["把这段话总结一下"]),
            ("v03_direct_jingjian", "把上面我说的总结精简一下", ["把上面我说的总结精简一下", "总结精简一下"]),
            ("v04_direct_gangcai", "帮我把刚才这段话总结一下", ["帮我把刚才这段话总结一下"]),
            ("v05_bangwo_zongjie", "帮我总结一下", ["帮我总结一下"]),
            ("v06_geiwo_hao", "给我总结好", ["给我总结好"]),
            ("v07_plain_zongjie", "总结一下", ["总结一下"]),
            ("v08_zhengli_zongjie", "整理总结一下", ["整理总结一下"]),
            ("v09_tilian_yaodian", "提炼一下要点", ["提炼一下要点"]),
            ("v10_lie_zhongdian", "帮我把重点列一下", ["把重点列一下"]),
            ("v11_shuli_jidian", "给我梳理成几点", ["梳理成几点"]),
            ("v12_nongsuo_hexin", "浓缩一下核心要点吧", ["浓缩一下核心要点"]),
        ]
        summary_results: dict[str, Any] = {}
        for cid, cue, forbidden in colloquial_variants:
            full_in = f"{VERBOSE_THREE_TASKS}{cue}"
            p = polish_full_transcript(full_in, ds_cfg, engine_mode="dashscope_live")
            logger.info(
                "[2D 百炼总结:%s (%s)] summarized=%s, in=%d -> out=%d (%.0f%%), ms=%.0fms\n  OUT: %s",
                cid,
                cue,
                p.was_summarized,
                len(full_in),
                len(p.text),
                (len(p.text) / len(full_in)) * 100.0,
                p.elapsed_ms,
                p.text,
            )
            assert p.was_polished is True, f"{cid} 未执行润色/总结: {p}"
            assert p.was_summarized is True, f"{cid} ({cue}) 未触发总结模式: {p}"
            for bad in forbidden:
                assert bad not in p.text, f"{cid} 末尾指令未剥离 ({bad}): {p.text}"
            for fname, kw_groups in REQUIRED_THREE_TASK_FACTS:
                missing = [grp for grp in kw_groups if not any(k in p.text for k in grp)]
                assert not missing, f"{cid} 丢失关键信息 [{fname}] 缺 {missing}: {p.text}"
            # Detailed summary removes fillers & trailing command while preserving full facts (no over-compression!)
            assert len(p.text) < len(full_in), (
                f"{cid} 未去除口头禅或句尾指令 ({len(full_in)} -> {len(p.text)}): {p.text}"
            )
            assert len(p.text) >= int(len(VERBOSE_THREE_TASKS) * 0.45), (
                f"{cid} 总结过度简约丢细节 ({len(VERBOSE_THREE_TASKS)} -> {len(p.text)}): {p.text}"
            )
            summary_results[cid] = {
                "pass": True,
                "cue": cue,
                "ms": round(p.elapsed_ms, 1),
                "shrink": f"{len(full_in)}->{len(p.text)}",
            }

        # 2D-detail: Detailed multi-constraint long monologue -> MUST preserve 100% of numbers, paths, constraints, steps & exceptions!
        for d_id, d_cue in (
            ("detail_colloquial", "总结一下"),
            ("detail_explicit", "把这段话做一个总结"),
        ):
            d_in = f"{DETAILED_CONSTRAINTS_MONOLOGUE}{d_cue}"
            p_det = polish_full_transcript(d_in, ds_cfg, engine_mode="dashscope_live")
            logger.info(
                "[2D 百炼详细细节保留:%s] summarized=%s, in=%d -> out=%d (%.0f%%), ms=%.0fms\n  OUT:\n%s",
                d_id,
                p_det.was_summarized,
                len(d_in),
                len(p_det.text),
                (len(p_det.text) / len(d_in)) * 100.0,
                p_det.elapsed_ms,
                p_det.text,
            )
            assert p_det.was_polished and p_det.was_summarized is True, f"百炼详细总结未触发 ({d_id}): {p_det}"
            assert d_cue not in p_det.text, f"百炼详细总结末尾指令未剥离 ({d_id}): {p_det.text}"
            # Self-corrected wrong values ("周三") should be dropped in favor of "周四"
            assert "周三" not in p_det.text, f"百炼详细总结未去掉口误旧版本'周三': {p_det.text}"
            for fname, kw_groups in REQUIRED_DETAILED_FACTS:
                missing = [grp for grp in kw_groups if not any(k in p_det.text for k in grp)]
                assert not missing, f"百炼详细总结 ({d_id}) 丢失细节 [{fname}] 缺 {missing}:\n{p_det.text}"
            # Must stay detailed (not crushed to a tiny outline < 50% of body!)
            assert len(p_det.text) >= int(len(DETAILED_CONSTRAINTS_MONOLOGUE) * 0.55), (
                f"百炼详细总结过度压缩 ({len(DETAILED_CONSTRAINTS_MONOLOGUE)} -> {len(p_det.text)}):\n{p_det.text}"
            )
            summary_results[d_id] = {
                "pass": True,
                "ms": round(p_det.elapsed_ms, 1),
                "ratio": f"{len(d_in)}->{len(p_det.text)}",
            }

        # Boss's exact 17:14:16 real log!
        p_1714 = polish_full_transcript(BOSS_REAL_1714_SUMMARY, ds_cfg, engine_mode="dashscope_live")
        logger.info(
            "[2D 老板17:14原案] summarized=%s, in=%d -> out=%d, ms=%.0fms\n  OUT: %s",
            p_1714.was_summarized,
            len(BOSS_REAL_1714_SUMMARY),
            len(p_1714.text),
            p_1714.elapsed_ms,
            p_1714.text,
        )
        assert p_1714.was_polished and p_1714.was_summarized is True, f"老板 17:14 原案未触发总结: {p_1714}"
        assert "把这个整理一下" not in p_1714.text and "把这个总结一下" not in p_1714.text, (
            f"老板 17:14 原案末尾指令未剥离: {p_1714.text}"
        )
        assert "悬浮面板" in p_1714.text and ("归档" in p_1714.text or "封顶" in p_1714.text), (
            f"老板 17:14 原案丢失核心内容: {p_1714.text}"
        )
        summary_results["boss_1714_real"] = {
            "pass": True,
            "ms": round(p_1714.elapsed_ms, 1),
            "out": p_1714.text,
        }

        # 2E. Toggle off check
        ds_off = copy.deepcopy(ds_cfg)
        ds_off["polish"]["voice_summary_enabled"] = False
        p_off = polish_full_transcript(f"{VERBOSE_THREE_TASKS}把这段话做一个总结", ds_off, engine_mode="dashscope_live")
        assert p_off.was_summarized is False, f"关闭开关后不应触发总结: {p_off}"
        assert "总结" in p_off.text

        return {
            "pass": True,
            "normal_ms": round(p_norm.elapsed_ms, 1),
            "anti_false_triggers": anti_results,
            "summary_variants_passed": len(summary_results),
            "summary_results": summary_results,
        }
    finally:
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


# ---------------------------------------------------------------------------
# Group 3: Live DashScope E2E Streaming (`qwen3-asr-flash-realtime` + `qwen-flash`)
# ---------------------------------------------------------------------------


def _run_dashscope_tts_stream(engine: DashScopeLiveEngine, text: str) -> Any:
    pcm = _silence_pcm16(0.25) + _synthesize_sapi_pcm16(text, rate=1) + _silence_pcm16(0.8)
    sid = engine.start_session()
    assert sid > 0, "DashScopeLiveEngine.start_session 失败"
    t0 = time.perf_counter()
    for idx, off in enumerate(range(0, len(pcm), 3200), start=1):
        chunk = pcm[off : off + 3200]
        if len(chunk) < 3200:
            chunk = chunk + b"\x00" * (3200 - len(chunk))
        arr = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        engine.push_pcm(sid, chunk, rms=rms)
        sl = (t0 + idx * 0.1) - time.perf_counter()
        if sl > 0:
            time.sleep(sl)
    return engine.finish_session(sid)


def test_3_dashscope_e2e_streaming() -> dict[str, Any]:
    logger.info("=== [Group 3] 百炼真实端到端流式 (qwen3-asr-flash-realtime + qwen-flash, 死代理注入) ===")
    cfg, cfg_path = _load_test_config()
    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"

    eng = DashScopeLiveEngine(cfg["dashscope"], config_path=cfg_path)
    try:
        # 3A: Normal speech -> faithful output, was_summarized=False
        s_norm = "今天下午三点在二号会议室对齐语音输入架构升级，重点验证国内直连和悬浮麦按钮体验。"
        r_norm = _run_dashscope_tts_stream(eng, s_norm)
        logger.info(
            "[3A 百炼端到端普通话] ok=%s, engine=%s, summarized=%s, stop_ms=%.0fms | raw=%s | final=%s",
            r_norm.ok,
            r_norm.engine,
            r_norm.was_summarized,
            r_norm.stop_to_final_ms,
            r_norm.raw_text,
            r_norm.text,
        )
        assert r_norm.ok and r_norm.text, f"3A 失败: {r_norm}"
        assert r_norm.was_summarized is False, f"3A 误触发总结: {r_norm}"
        assert "+summary" not in r_norm.engine

        # 3B: Long 3-item speech + explicit "把这段话做一个总结" -> was_summarized=True
        s_sum1 = (
            "今天下午开会安排三个事项：第一技术部小王周五前修好订单支付超时问题；"
            "第二市场部小李明天上午发双十二海报初稿；第三运营核对第三季度预算明细，下周一交张总签字。"
            "把这段话做一个总结。"
        )
        r_sum1 = _run_dashscope_tts_stream(eng, s_sum1)
        logger.info(
            "[3B 百炼端到端显式总结] ok=%s, engine=%s, summarized=%s, stop_ms=%.0fms\n  RAW  : %s\n  FINAL: %s",
            r_sum1.ok,
            r_sum1.engine,
            r_sum1.was_summarized,
            r_sum1.stop_to_final_ms,
            r_sum1.raw_text,
            r_sum1.text,
        )
        assert r_sum1.ok and r_sum1.text, f"3B 失败: {r_sum1}"
        assert r_sum1.was_summarized is True, f"3B 未触发总结: {r_sum1}"
        assert "+summary" in r_sum1.engine, f"3B engine tag 缺少 +summary: {r_sum1.engine}"
        assert "把这段话做一个总结" not in r_sum1.text, f"3B 末尾指令未剥离: {r_sum1.text}"
        assert "小王" in r_sum1.text and "小李" in r_sum1.text and "张总" in r_sum1.text

        # 3C: Long 3-item speech + implicit colloquial "帮我总结一下" -> was_summarized=True
        s_sum2 = (
            "今天下午开会安排三个事项：第一技术部小王周五前修好订单支付超时问题；"
            "第二市场部小李明天上午发双十二海报初稿；第三运营核对第三季度预算明细，下周一交张总签字。"
            "帮我总结一下。"
        )
        r_sum2 = _run_dashscope_tts_stream(eng, s_sum2)
        logger.info(
            "[3C 百炼端到端口语总结] ok=%s, engine=%s, summarized=%s, stop_ms=%.0fms\n  RAW  : %s\n  FINAL: %s",
            r_sum2.ok,
            r_sum2.engine,
            r_sum2.was_summarized,
            r_sum2.stop_to_final_ms,
            r_sum2.raw_text,
            r_sum2.text,
        )
        assert r_sum2.ok and r_sum2.text, f"3C 失败: {r_sum2}"
        assert r_sum2.was_summarized is True, f"3C 未触发总结: {r_sum2}"
        assert "+summary" in r_sum2.engine, f"3C engine tag 缺少 +summary: {r_sum2.engine}"
        assert "帮我总结一下" not in r_sum2.text, f"3C 末尾指令未剥离: {r_sum2.text}"
        assert "小王" in r_sum2.text and "小李" in r_sum2.text and "张总" in r_sum2.text

        # Confirm zero proxy pollution & direct client
        assert eng._http_client is not None and eng._http_client._trust_env is False

        return {
            "pass": True,
            "normal_stop_ms": round(r_norm.stop_to_final_ms, 1),
            "explicit_sum_ms": round(r_sum1.stop_to_final_ms, 1),
            "explicit_sum_out": r_sum1.text,
            "colloquial_sum_ms": round(r_sum2.stop_to_final_ms, 1),
            "colloquial_sum_out": r_sum2.text,
        }
    finally:
        eng.close()
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


# ---------------------------------------------------------------------------
# Group 4: Live Gemini (`gemini-3.5-flash-lite`) Cross-Check
# ---------------------------------------------------------------------------


def test_4_gemini_crosscheck() -> dict[str, Any]:
    logger.info("=== [Group 4] Gemini 链路共享模块交叉验证 (gemini-3.5-flash-lite) ===")
    cfg, _ = _load_test_config()
    detect_and_apply_proxy(cfg["gemini"].get("proxy", "auto"))
    g_cfg = copy.deepcopy(cfg)
    g_cfg["mode"] = "gemini_live"
    g_cfg["polish"]["level"] = "light"
    g_cfg["polish"]["voice_summary_enabled"] = True
    # Allow slightly higher timeout for overseas proxy jitter during cross-check
    g_cfg["polish"]["timeout_sec"] = 8.0

    # Warm TLS once
    _ = polish_full_transcript("今天下午开会讨论了几个需求，大家记得准时参加。", g_cfg, engine_mode="gemini_live")

    # 4A: Normal + Meta + External -> all FAITHFUL
    p_meta = polish_full_transcript(BOSS_REAL_1808_META, g_cfg, engine_mode="gemini_live")
    assert p_meta.was_polished and p_meta.was_summarized is False, f"Gemini 18:08 异常: {p_meta!r}"

    long_ext = (
        "你今天下午忙完手头的事情以后，记得抽空去把昨天我发到你邮箱里的那份技术架构周报总结一下发给我"
    )
    p_ext = polish_full_transcript(long_ext, g_cfg, engine_mode="gemini_live")
    assert p_ext.was_polished and p_ext.was_summarized is False, f"Gemini 长外部任务误触发: {p_ext}"

    # 4B: Direct & Colloquial trailing commands on Gemini -> all SUMMARY
    g_cases = [
        ("g_direct", "把这段话做一个总结", ["把这段话做一个总结"]),
        ("g_geiwo_hao", "给我总结好", ["给我总结好"]),
        ("g_tilian", "提炼一下要点", ["提炼一下要点"]),
        ("g_bangwo", "帮我总结一下", ["帮我总结一下"]),
    ]
    g_out: dict[str, Any] = {}
    for cid, cue, forbidden in g_cases:
        p = polish_full_transcript(f"{VERBOSE_THREE_TASKS}{cue}", g_cfg, engine_mode="gemini_live")
        logger.info(
            "[4B Gemini:%s (%s)] summarized=%s, ms=%.0fms | %s",
            cid,
            cue,
            p.was_summarized,
            p.elapsed_ms,
            p.text,
        )
        assert p.was_polished and p.was_summarized is True, f"Gemini {cid} 未触发总结: {p}"
        for bad in forbidden:
            assert bad not in p.text, f"Gemini {cid} 指令未剥离: {p.text}"
        for fname, kw_groups in REQUIRED_THREE_TASK_FACTS:
            missing = [grp for grp in kw_groups if not any(k in p.text for k in grp)]
            assert not missing, f"Gemini {cid} 丢失 [{fname}]: {p.text}"
        g_out[cid] = {"pass": True, "ms": round(p.elapsed_ms, 1)}

    # 4C: Detailed multi-constraint long monologue on Gemini -> MUST preserve 100% of details!
    for d_id, d_cue in (
        ("g_detail_colloquial", "总结一下"),
        ("g_detail_explicit", "把这段话做一个总结"),
    ):
        d_in = f"{DETAILED_CONSTRAINTS_MONOLOGUE}{d_cue}"
        p_det = polish_full_transcript(d_in, g_cfg, engine_mode="gemini_live")
        logger.info(
            "[4C Gemini详细细节保留:%s] summarized=%s, in=%d -> out=%d (%.0f%%), ms=%.0fms\n  OUT:\n%s",
            d_id,
            p_det.was_summarized,
            len(d_in),
            len(p_det.text),
            (len(p_det.text) / len(d_in)) * 100.0,
            p_det.elapsed_ms,
            p_det.text,
        )
        assert p_det.was_polished and p_det.was_summarized is True, f"Gemini 详细总结未触发 ({d_id}): {p_det}"
        assert d_cue not in p_det.text, f"Gemini 详细总结指令未剥离 ({d_id}): {p_det.text}"
        assert "周三" not in p_det.text, f"Gemini 详细总结未去掉口误旧版本'周三': {p_det.text}"
        for fname, kw_groups in REQUIRED_DETAILED_FACTS:
            missing = [grp for grp in kw_groups if not any(k in p_det.text for k in grp)]
            assert not missing, f"Gemini 详细总结 ({d_id}) 丢失细节 [{fname}] 缺 {missing}:\n{p_det.text}"
        assert len(p_det.text) >= int(len(DETAILED_CONSTRAINTS_MONOLOGUE) * 0.55), (
            f"Gemini 详细总结过度压缩 ({len(DETAILED_CONSTRAINTS_MONOLOGUE)} -> {len(p_det.text)}):\n{p_det.text}"
        )
        g_out[d_id] = {
            "pass": True,
            "ms": round(p_det.elapsed_ms, 1),
            "ratio": f"{len(d_in)}->{len(p_det.text)}",
        }

    return {"pass": True, "cases": g_out}


# ---------------------------------------------------------------------------
# Group 5: FloatingHUD "已总结上屏" vs "已上屏" Toast Verification
# ---------------------------------------------------------------------------


def test_5_hud_summary_toast() -> dict[str, Any]:
    logger.info("=== [Group 5] FloatingHUD 「已总结上屏」 vs 「已上屏」 视觉提示校验 ===")
    hud = FloatingHUD({"enabled": True, "done_flash_ms": 600})
    assert hud.start(timeout_sec=4.0), "FloatingHUD 启动失败"
    try:
        hud.show_done("正常原文忠实上屏测试。", summarized=False)
        time.sleep(0.20)
        assert hud.get_done_status_text() == "已上屏", f"普通上屏标签异常: {hud.get_done_status_text()!r}"

        hud.show_done("1. 小王周五前修支付\n2. 小李明早发海报\n3. 运营核对预算", summarized=True)
        time.sleep(0.20)
        assert hud.get_done_status_text() == "已总结上屏", (
            f"总结上屏标签异常: {hud.get_done_status_text()!r}"
        )
        snip = hud.get_done_snippet_text()
        assert snip and "\n" not in snip and "\r" not in snip, f"总结预览含换行: {snip!r}"
        hud.hide()
        time.sleep(0.10)
        logger.info("OK [Group 5]: HUD 「已上屏」与「已总结上屏」渲染校验通过 (snippet=%r)", snip)
        return {"pass": True, "summary_status": "已总结上屏", "snippet": snip}
    finally:
        hud.stop()


def main() -> int:
    tests = [
        ("group1_local_matrix", test_1_local_detector_matrix),
        ("group2_dashscope_live_matrix", test_2_dashscope_live_matrix),
        ("group3_dashscope_e2e_streaming", test_3_dashscope_e2e_streaming),
        ("group4_gemini_crosscheck", test_4_gemini_crosscheck),
        ("group5_hud_summary_toast", test_5_hud_summary_toast),
    ]
    report: dict[str, Any] = {}
    failed: list[str] = []
    for name, fn in tests:
        try:
            report[name] = fn()
        except Exception as exc:
            logger.exception("FAIL %s: %s", name, exc)
            report[name] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
            failed.append(name)

    print("\n========= DUAL-ENGINE TRAILING SUMMARY STRESS REPORT =========")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("==============================================================")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
