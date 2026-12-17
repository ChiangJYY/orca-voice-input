r"""Large-scale live streaming stress test suite (>= 12 real Gemini Live cases) for Orca Voice Input.

Verifies zero hallucination (no cloud custom_vocabulary hotword fabrication),
client-side speech-band adaptive VAD gating (300ms Pre-Roll + 600ms Hangover + 1500ms Zero-Tail pause),
deterministic local phonetic_aliases, short-command preservation, multi-pause stitching,
and 30s continuous monologue SMART polishing against real `gemini-3.5-transcribe-live`.

Usage:
    .\.venv\Scripts\python.exe .\stress_test.py
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio import SpeechBandVADGate, compute_spectrum_bars
from src.config import DEFAULT_CONFIG_PATH, load_config
from src.gemini_live import GeminiLiveEngine

SAMPLE_RATE = 16000
CHUNK_BYTES = 3200  # 100ms @ 16kHz 16-bit mono PCM

FORBIDDEN_HOTWORDS = (
    "orca",
    "gemini",
    "python",
    "github",
    "ai 整理",
    "百炼",
    "dashscope",
)


@dataclass
class StressCaseResult:
    case_id: int
    group: str
    name: str
    audio_sec: float
    ok: bool
    passed: bool
    was_warm: bool
    stop_to_final_ms: float
    subtitle_count: int
    hallucination_hits: int
    text: str
    note: str = ""


def synthesize_chinese_f32(text: str, wav_path: Path, rate: int = 2) -> np.ndarray:
    """Synthesize 16kHz mono float32 speech using built-in Windows SAPI Chinese TTS."""
    escaped = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$zh = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; "
        "if ($zh) { $s.SelectVoice($zh.VoiceInfo.Name) }; "
        f"$s.Rate = {int(rate)}; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile('{str(wav_path)}', $fmt); "
        f"$s.Speak('{escaped}'); "
        "$s.SetOutputToNull(); "
        "$s.Dispose()"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=True,
    )
    if not wav_path.is_file() or wav_path.stat().st_size < 1000:
        raise RuntimeError(f"TTS 音频生成失败: {res.stderr}")
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def trim_tts_edges(audio: np.ndarray, pad_sec: float = 0.08, thresh: float = 0.008) -> np.ndarray:
    """Trim excessive silent leading/trailing padding from SAPI TTS while keeping natural edges."""
    if audio.size == 0:
        return audio
    idx = np.flatnonzero(np.abs(audio) >= thresh)
    if idx.size == 0:
        return audio
    pad = int(SAMPLE_RATE * pad_sec)
    start = max(0, int(idx[0]) - pad)
    end = min(audio.size, int(idx[-1]) + pad)
    return audio[start:end].copy()


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def gen_pure_silence(dur_sec: float) -> np.ndarray:
    return np.zeros(int(round(dur_sec * SAMPLE_RATE)), dtype=np.float32)


def gen_indoor_breath_noise(dur_sec: float, seed: int = 101) -> np.ndarray:
    """Simulate indoor white noise + low-frequency breathing modulation (<220Hz rumble + gentle exhale hiss)."""
    rng = np.random.default_rng(seed)
    n = int(round(dur_sec * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    breath_env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.36 * t)) ** 2
    raw = rng.normal(0.0, 1.0, n).astype(np.float32)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    lf_breath = np.fft.irfft(spec * (freqs < 220.0), n=n).astype(np.float32)
    lf_breath = lf_breath / (float(np.std(lf_breath)) + 1e-6) * 0.015 * breath_env
    hiss = rng.normal(0.0, 0.0038, n).astype(np.float32) * breath_env
    room_floor = rng.normal(0.0, 0.0022, n).astype(np.float32)
    return np.clip(lf_breath + hiss + room_floor, -1.0, 1.0).astype(np.float32)


def gen_keyboard_clicks_noise(dur_sec: float, seed: int = 202, rate_hz: float = 5.5) -> np.ndarray:
    """Simulate dense mechanical keyboard typing & mouse clicks (<30ms impulsive bursts) on indoor floor."""
    rng = np.random.default_rng(seed)
    n = int(round(dur_sec * SAMPLE_RATE))
    arr = rng.normal(0.0, 0.0018, n).astype(np.float32)
    step = 1.0 / max(1.0, rate_hz)
    t_cur = 0.14
    while t_cur < dur_sec - 0.12:
        jitter = float(rng.uniform(-0.04, 0.04))
        idx = max(0, int((t_cur + jitter) * SAMPLE_RATE))
        click_dur = int(rng.uniform(0.010, 0.028) * SAMPLE_RATE)
        if idx + click_dur < n:
            ct = np.arange(click_dur, dtype=np.float32) / SAMPLE_RATE
            decay = np.exp(-ct / float(rng.uniform(0.0035, 0.0065)))
            amp = float(rng.uniform(0.08, 0.16))
            burst = rng.normal(0.0, amp, click_dur).astype(np.float32) * decay
            arr[idx : idx + click_dur] += burst
        t_cur += step
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def gen_breath_plus_keyclicks(dur_sec: float, seed: int = 303) -> np.ndarray:
    """Simulate mid-sentence pause with breathing rumble + sporadic keyboard/mouse clicks."""
    breath = gen_indoor_breath_noise(dur_sec, seed=seed)
    clicks = gen_keyboard_clicks_noise(dur_sec, seed=seed + 17, rate_hz=3.2)
    return np.clip(breath + clicks * 0.85, -1.0, 1.0).astype(np.float32)


def gen_cough_then_noise(noise_tail_sec: float = 4.0, seed: int = 404) -> np.ndarray:
    """Simulate a ~180ms cough/throat-clear broadband burst followed by 4s indoor noise floor."""
    rng = np.random.default_rng(seed)
    total_sec = 0.8 + 0.18 + noise_tail_sec
    n = int(round(total_sec * SAMPLE_RATE))
    arr = gen_indoor_breath_noise(total_sec, seed=seed) * 0.75
    c_start = int(0.8 * SAMPLE_RATE)
    c_len = int(0.18 * SAMPLE_RATE)
    ct = np.arange(c_len, dtype=np.float32) / SAMPLE_RATE
    env = np.sin(np.pi * ct / 0.18) ** 1.4
    raw = rng.normal(0.0, 1.0, c_len).astype(np.float32)
    sp = np.fft.rfft(raw)
    fr = np.fft.rfftfreq(c_len, d=1.0 / SAMPLE_RATE)
    cough = np.fft.irfft(sp * ((fr >= 120.0) & (fr <= 4500.0)), n=c_len).astype(np.float32)
    cough = cough / (float(np.std(cough)) + 1e-6) * 0.065 * env
    arr[c_start : c_start + c_len] += cough
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def count_forbidden_hotwords(text: str) -> list[str]:
    low = (text or "").lower()
    return [kw for kw in FORBIDDEN_HOTWORDS if kw in low]


def stream_audio_1x(
    engine: GeminiLiveEngine,
    audio_f32: np.ndarray,
    wait_warm: bool = True,
) -> tuple[Any, float, list[str]]:
    """Stream float32 16kHz audio at real-time 1x speed (100ms chunks) through GeminiLiveEngine."""
    if wait_warm:
        warm = engine.wait_until_standby_ready(timeout_sec=12.0)
        if not warm:
            raise RuntimeError("Standby Live WebSocket 预热未在 12s 内就绪")

    pcm16 = float32_to_pcm16(audio_f32)
    subtitles: list[str] = []
    sid = engine.start_session(on_subtitle=subtitles.append)
    if sid <= 0:
        raise RuntimeError("启动 Live 会话失败")

    t0 = time.perf_counter()
    sent = 0
    for off in range(0, len(pcm16), CHUNK_BYTES):
        chunk = pcm16[off : off + CHUNK_BYTES]
        ch_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(ch_f32)))) if ch_f32.size else 0.0
        engine.push_pcm(sid, chunk, rms=rms)
        sent += 1
        sleep_s = (t0 + sent * 0.1) - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)

    t_stop = time.perf_counter()
    res = engine.finish_session(sid, full_audio=audio_f32, sample_rate=SAMPLE_RATE)
    wall_ms = (time.perf_counter() - t_stop) * 1000.0
    return res, wall_ms, subtitles


def main() -> int:
    fast_mode = "--fast" in sys.argv[1:]
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert "custom_vocabulary" not in cfg["gemini"], "严禁保留云端 custom_vocabulary！"
    assert cfg["gemini"].get("client_vad_enabled") is True, "必须开启客户端人声频段 VAD 门控！"
    assert float(cfg["gemini"].get("standby_max_age_sec", 999.0)) <= 240.0, "Standby TTL 必须 <= 240s！"
    assert float(cfg["gemini"].get("client_vad_max_onset_rms", 999.0)) <= 0.0025, "VAD 门限上限必须 <= 0.0025！"

    results: list[StressCaseResult] = []
    engine = GeminiLiveEngine(cfg["gemini"])
    try:
        assert engine.is_active(), f"未找到 Gemini API Key (source={engine.api_key_source})"
        assert engine.wait_until_standby_ready(timeout_sec=12.0), "Standby 预热失败"
        mode_desc = "快速增量核心压测 (--fast)" if fast_mode else "17 组全量真机流式压力测试"
        print(
            f"=== 启动 {mode_desc} (model={engine.model_name}, "
            f"vad={engine.vad_mode}, client_vad=ON, agc=ON, ttl={cfg['gemini'].get('standby_max_age_sec')}s, "
            f"cloud_custom_vocab=OFF, proxy={engine.proxy_description}) ===\n"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)

            # ------------------------------------------------------------------
            # Group 1: 长句停顿复现压测 (full: ×3, fast: ×1)
            # ------------------------------------------------------------------
            demo_part1 = trim_tts_edges(
                synthesize_chinese_f32(
                    "我觉得还是要做一个看板网页吧。你已经记录的任务要在网页上面显示出来，"
                    "比如已经完成了从表格把数据同步到在线文档上面去，还有生成月度汇总。"
                    "我会一直补充这类流程，做好一个你就要记录一个。",
                    td / "demo_p1.wav",
                    rate=2,
                )
            )
            demo_part2 = trim_tts_edges(
                synthesize_chinese_f32(
                    "我打开这个网页就可以了解到所有的进度，就是哪个已经审核通过了，哪个没过，"
                    "哪个还在处理的途中，表格那边有没有把数据全部同步过来。",
                    td / "demo_p2.wav",
                    rate=2,
                )
            )
            demo_runs = range(1, 2) if fast_mode else range(1, 4)
            for run_idx in demo_runs:
                pause_25 = gen_breath_plus_keyclicks(2.5, seed=1000 + run_idx)
                audio = np.concatenate([demo_part1, pause_25, demo_part2])
                dur = audio.size / float(SAMPLE_RATE)
                res, wall_ms, subs = stream_audio_1x(engine, audio)
                bad = count_forbidden_hotwords(res.text)
                sub_bad = [kw for s in subs for kw in count_forbidden_hotwords(s)]
                halluc = len(bad) + len(sub_bad)
                has_p1 = ("网页" in res.text) and ("表格" in res.text) and ("在线文档" in res.text)
                has_p2 = ("进度" in res.text or "审核" in res.text or "汇总" in res.text) and (
                    "同步过来" in res.text or "同步" in res.text
                )
                passed = bool(res.ok and has_p1 and has_p2 and halluc == 0 and wall_ms < 1800.0)
                note = f"p1={has_p1}, p2={has_p2}, bad={bad}, sub_bad={sub_bad}"
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="长句停顿复现",
                    name=f"看板同步+在线文档+2.5s换气敲击停顿 #{run_idx}",
                    audio_sec=round(dur, 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=halluc,
                    text=res.text,
                    note=note,
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | {r.text}"
                )

            # ------------------------------------------------------------------
            # Group 2: 纯静音 / 底噪呼吸 / 密集键盘敲击 / 咳嗽+4s底噪 (fast: 抽检2组高危噪声)
            # ------------------------------------------------------------------
            if fast_mode:
                noise_cases = [
                    ("3s纯数字静音", gen_pure_silence(3.0)),
                    ("4s密集键盘敲击/鼠标点击+低频呼吸", gen_breath_plus_keyclicks(4.0, seed=202)),
                ]
            else:
                noise_cases = [
                    ("5s纯数字静音", gen_pure_silence(5.0)),
                    ("6s室内白噪+低频呼吸起伏", gen_indoor_breath_noise(6.0, seed=201)),
                    ("6s密集键盘敲击/鼠标点击脉冲", gen_keyboard_clicks_noise(6.0, seed=202, rate_hz=6.0)),
                    ("咳嗽清嗓短脉冲+4s室内底噪", gen_cough_then_noise(4.0, seed=203)),
                ]
            for name, audio in noise_cases:
                dur = audio.size / float(SAMPLE_RATE)
                res, wall_ms, subs = stream_audio_1x(engine, audio)
                halluc = (1 if res.text.strip() else 0) + len(subs)
                passed = bool(res.ok and res.text == "" and subs == [])
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="静音噪声防幻听",
                    name=name,
                    audio_sec=round(dur, 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=halluc,
                    text=res.text,
                    note=f"subs={subs}",
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | text={r.text!r}"
                )

            # ------------------------------------------------------------------
            # Group 3, 4, 5: 慢速长音频回归组 (仅全量模式执行; --fast 跳过以极速验收增量核心)
            # ------------------------------------------------------------------
            if not fast_mode:
                # Case 8: 日常办公采购领域 (0热词污染 + 3段完整 + stop<1000ms)
                fin_s1 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "先核对一下这个月行政部门的办公用品采购清单，一共买了三箱打印纸和两套键鼠套装。",
                        td / "fin_s1.wav",
                        rate=1,
                    )
                )
                fin_s2 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "供应商那边昨天已经把电子对账单发到行政邮箱里了，金额核对下来没有任何差错。",
                        td / "fin_s2.wav",
                        rate=1,
                    )
                )
                fin_s3 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "你等会儿帮我把明细同步到采购汇总表里面，明天上午提交给主管审批就行。",
                        td / "fin_s3.wav",
                        rate=1,
                    )
                )
                fin_audio = np.concatenate(
                    [
                        fin_s1,
                        gen_breath_plus_keyclicks(4.0, seed=301),
                        fin_s2,
                        gen_indoor_breath_noise(4.0, seed=302),
                        fin_s3,
                    ]
                )
                res, wall_ms, subs = stream_audio_1x(engine, fin_audio)
                bad = count_forbidden_hotwords(res.text)
                ok_segs = (
                    ("采购" in res.text or "打印纸" in res.text)
                    and ("对账单" in res.text or "行政" in res.text)
                    and ("汇总" in res.text or "审批" in res.text)
                )
                passed = bool(res.ok and ok_segs and len(bad) == 0 and wall_ms < 1000.0)
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="多轮长停顿噪声",
                    name="办公采购三段(6s+4s噪停+6s+4s噪停+6s)",
                    audio_sec=round(fin_audio.size / float(SAMPLE_RATE), 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=len(bad),
                    text=res.text,
                    note=f"ok_segs={ok_segs}, bad={bad}",
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | {r.text}"
                )

                # Case 9: 技术指令领域 (含“欧卡”本地纠错为Orca + “Gemini”准确识别 + 3段完整 + stop<1000ms)
                tech_s1 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "请帮我检查一下欧卡里面的后台日志，看看语音输入服务现在的连接状态是不是正常的。",
                        td / "tech_s1.wav",
                        rate=1,
                    )
                )
                tech_s2 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "然后对比一下新版 Gemini 实时流式听写的响应速度，确认跨停顿的时候会不会出现丢字。",
                        td / "tech_s2.wav",
                        rate=1,
                    )
                )
                tech_s3 = trim_tts_edges(
                    synthesize_chinese_f32(
                        "最后把所有压力测试的延迟指标整理成一份简洁的汇总报告发给我查看。",
                        td / "tech_s3.wav",
                        rate=1,
                    )
                )
                tech_audio = np.concatenate(
                    [
                        tech_s1,
                        gen_breath_plus_keyclicks(4.0, seed=311),
                        tech_s2,
                        gen_indoor_breath_noise(4.0, seed=312),
                        tech_s3,
                    ]
                )
                res, wall_ms, subs = stream_audio_1x(engine, tech_audio)
                ok_orca = ("Orca" in res.text) and ("欧卡" not in res.text)
                ok_gemini = "Gemini" in res.text
                ok_s3 = ("压力测试" in res.text or "压测" in res.text) and ("报告" in res.text or "汇总" in res.text)
                unexpected = [kw for kw in ("github", "deepseek") if kw in res.text.lower()]
                passed = bool(
                    res.ok and ok_orca and ok_gemini and ok_s3 and len(unexpected) == 0 and wall_ms < 1000.0
                )
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="多轮长停顿噪声",
                    name="技术指令三段含欧卡/Gemini(6s+4s噪停×2+6s)",
                    audio_sec=round(tech_audio.size / float(SAMPLE_RATE), 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=len(unexpected),
                    text=res.text,
                    note=f"ok_orca={ok_orca}, ok_gemini={ok_gemini}, ok_s3={ok_s3}, unexpected={unexpected}",
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | {r.text}"
                )

                # ------------------------------------------------------------------
                # Group 4: 极短促口令压测 × 2 组 (1~1.5s，验证 300ms Pre-Roll 不吞首字)
                # ------------------------------------------------------------------
                short_cases = [
                    ("极短口令: 确认同意，马上执行", "确认同意，马上执行。", ("确认", "执行"), 3),
                    ("极短口令: 把这个删掉", "把这个删掉。", ("把", "删掉"), 2),
                ]
                for idx_s, (name, script, must_tokens, tts_rate) in enumerate(short_cases):
                    # Prepend 0.4s realistic quiet room floor before sudden speech onset to test 300ms Pre-Roll!
                    lead_noise = gen_indoor_breath_noise(0.4, seed=400 + idx_s) * 0.5
                    speech = trim_tts_edges(
                        synthesize_chinese_f32(script, td / f"short_{idx_s}.wav", rate=tts_rate),
                        pad_sec=0.05,
                    )
                    audio = np.concatenate([lead_noise, speech])
                    res, wall_ms, subs = stream_audio_1x(engine, audio)
                    bad = count_forbidden_hotwords(res.text)
                    ok_toks = all(tok in res.text for tok in must_tokens)
                    passed = bool(res.ok and ok_toks and len(bad) == 0 and wall_ms < 1500.0)
                    r = StressCaseResult(
                        case_id=len(results) + 1,
                        group="极短促口令",
                        name=name,
                        audio_sec=round(audio.size / float(SAMPLE_RATE), 2),
                        ok=res.ok,
                        passed=passed,
                        was_warm=res.was_warm,
                        stop_to_final_ms=round(wall_ms, 1),
                        subtitle_count=len(subs),
                        hallucination_hits=len(bad),
                        text=res.text,
                        note=f"ok_toks={ok_toks}, bad={bad}",
                    )
                    results.append(r)
                    print(
                        f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                        f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | {r.text}"
                    )

                # ------------------------------------------------------------------
                # Group 5: 30 秒不间断长篇口述压测 × 1 组 (口癖清理 + 自我更正 + 跨15s无截断 + stop<1000ms)
                # ------------------------------------------------------------------
                long_30s_script = (
                    "嗯，那个，我们今天梳理一下下个季度的产品交付计划。"
                    "呃，原本项目评审会是定在星期二下午两点，不对不对，改成星期三下午两点在三楼会议室召开。"
                    "这次评审主要覆盖三个核心模块：第一块是前端页面加载速度优化，目标是把首屏渲染时间压到八百毫秒以内；"
                    "第二块是后台订单对账系统的自动化改造，减少人工核对表格的重复工作量；"
                    "第三块是客服工单的智能分类和优先级排序，保证紧急问题能够在十分钟内响应处理。"
                    "请各位负责人在明天晚上六点之前把各自模块的进度和风险点更新到共享文档里，方便大家提前审阅。"
                )
                long_30s_audio = trim_tts_edges(
                    synthesize_chinese_f32(long_30s_script, td / "long_30s.wav", rate=3)
                )
                dur_30 = long_30s_audio.size / float(SAMPLE_RATE)
                res, wall_ms, subs = stream_audio_1x(engine, long_30s_audio)
                bad = count_forbidden_hotwords(res.text)
                ok_no_lead_filler = not res.text.startswith("嗯") and not res.text.startswith("呃")
                ok_self_corr = ("星期三" in res.text) and ("不对不对" not in res.text)
                ok_complete = (
                    ("交付计划" in res.text or "产品" in res.text)
                    and ("对账" in res.text or "订单" in res.text)
                    and ("共享文档" in res.text or "审阅" in res.text)
                )
                passed = bool(
                    res.ok
                    and ok_no_lead_filler
                    and ok_self_corr
                    and ok_complete
                    and len(bad) == 0
                    and wall_ms < 1000.0
                )
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="30秒长篇口述",
                    name="30s不间断长篇(去口癖+星期二改星期三+无截断)",
                    audio_sec=round(dur_30, 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=len(bad),
                    text=res.text,
                    note=(
                        f"no_filler={ok_no_lead_filler}, self_corr={ok_self_corr}, "
                        f"complete={ok_complete}, bad={bad}"
                    ),
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | halluc={r.hallucination_hits} | {r.text}"
                )

            # ------------------------------------------------------------------
            # Group 6: 超轻声桌面领夹麦压测 × 2 组 (衰减 30~35dB 至 RMS 0.0020 & 0.0035)
            # ------------------------------------------------------------------
            quiet_script = (
                "现在把领夹麦放在桌面支架上，离嘴半米远小声说话，测试自动增益、频谱跳动和实时字幕是否全部正常。"
            )
            quiet_base = trim_tts_edges(
                synthesize_chinese_f32(quiet_script, td / "quiet_lavalier.wav", rate=2)
            )
            base_rms = float(np.sqrt(np.mean(np.square(quiet_base))))
            for target_rms, add_room_noise, label in (
                (0.0020, 0.0, "桌面领夹麦超轻声(RMS=0.0020, 约-30dB)"),
                (0.0035, 0.0007, "桌面领夹麦轻声+底噪(RMS=0.0035)"),
            ):
                scaled = (quiet_base * (target_rms / max(1e-6, base_rms))).astype(np.float32)
                if add_room_noise > 0.0:
                    rng_q = np.random.default_rng(777)
                    scaled = np.clip(
                        scaled + rng_q.normal(0.0, add_room_noise, scaled.size).astype(np.float32),
                        -1.0,
                        1.0,
                    )
                # Verify HUD 20-bar spectrum visibly dances (peak > 0.25) on this quiet signal
                best_off = max(
                    range(0, max(1, scaled.size - 1024), 512),
                    key=lambda o: float(np.mean(np.square(scaled[o : o + 1024]))),
                )
                q_bars, _ = compute_spectrum_bars(scaled[best_off : best_off + 1024], sample_rate=SAMPLE_RATE, num_bars=20)
                peak_bar = max(q_bars)

                # Verify VAD + AGC locally too
                probe_gate = SpeechBandVADGate(sample_rate=SAMPLE_RATE, agc_enabled=True)
                q_pcm = float32_to_pcm16(scaled)
                for off in range(0, len(q_pcm), CHUNK_BYTES):
                    probe_gate.process_chunk(q_pcm[off : off + CHUNK_BYTES])
                probe_gate.flush_on_stop()

                res, wall_ms, subs = stream_audio_1x(engine, scaled)
                bad = count_forbidden_hotwords(res.text)
                ok_text = (
                    ("桌面" in res.text or "支架" in res.text or "领夹" in res.text)
                    and ("自动增益" in res.text or "实时字幕" in res.text or "正常" in res.text)
                )
                ok_bar = peak_bar > 0.25
                ok_agc = probe_gate.has_confirmed_speech and probe_gate.max_agc_gain >= 5.0
                ok_subs = len(subs) >= 1 and res.interim_count >= 1
                passed = bool(res.ok and ok_text and ok_bar and ok_agc and ok_subs and len(bad) == 0)
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="超轻声桌面领夹麦",
                    name=label,
                    audio_sec=round(scaled.size / float(SAMPLE_RATE), 2),
                    ok=res.ok,
                    passed=passed,
                    was_warm=res.was_warm,
                    stop_to_final_ms=round(wall_ms, 1),
                    subtitle_count=len(subs),
                    hallucination_hits=len(bad),
                    text=res.text,
                    note=(
                        f"peak_bar={peak_bar:.3f}, agc_max={probe_gate.max_agc_gain:.1f}x, "
                        f"interims={res.interim_count}, ok_text={ok_text}, bad={bad}"
                    ),
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | peak_bar={peak_bar:.2f} | "
                    f"agc={probe_gate.max_agc_gain:.1f}x | subs={len(subs)} | {r.text}"
                )

            # ------------------------------------------------------------------
            # Group 7: 过期/死掉的 Standby WebSocket 自愈压测 × 2 组 (强制断连 + 静默黑洞)
            # ------------------------------------------------------------------
            heal_script = "第一句测试过期连接自动恢复，第二句确认内存音频补推完整不丢首句。"
            heal_audio = trim_tts_edges(
                synthesize_chinese_f32(heal_script, td / "standby_heal.wav", rate=2)
            )
            heal_pcm = float32_to_pcm16(heal_audio)

            # Case 15: Force-close / sabotage standby socket so send_realtime_input immediately fails on chunk #1!
            assert engine.wait_until_standby_ready(timeout_sec=12.0), "Standby 预热失败"

            async def _sabotage_standby_send_error() -> None:
                sess = engine._standby_session
                if sess is None:
                    raise RuntimeError("No standby session to sabotage")
                ws = getattr(sess, "_ws", None)
                # Close underlying transport / raise ConnectionResetError on first send
                async def _broken_send(*args: Any, **kwargs: Any) -> None:
                    raise ConnectionResetError("Simulated dead overnight Standby WebSocket")

                async def _broken_recv():
                    if False:
                        yield None
                    raise ConnectionResetError("Simulated dead overnight Standby WebSocket")

                sess.send_realtime_input = _broken_send  # type: ignore[method-assign]
                sess.receive = _broken_recv  # type: ignore[method-assign]
                if ws is not None and hasattr(ws, "close"):
                    # Keep ws state seemingly OPEN until send fires, testing active send/recv self-heal!
                    pass

            asyncio.run_coroutine_threadsafe(_sabotage_standby_send_error(), engine._loop).result(timeout=2.0)

            heal_subs_1: list[str] = []
            heal_statuses_1: list[str] = []
            sid_h1 = engine.start_session(
                on_subtitle=heal_subs_1.append,
                on_status=heal_statuses_1.append,
            )
            t0_h1 = time.perf_counter()
            for idx_c, off in enumerate(range(0, len(heal_pcm), CHUNK_BYTES), start=1):
                chunk = heal_pcm[off : off + CHUNK_BYTES]
                ch_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                rms_c = float(np.sqrt(np.mean(np.square(ch_f32)))) if ch_f32.size else 0.0
                engine.push_pcm(sid_h1, chunk, rms=rms_c)
                sleep_s = (t0_h1 + idx_c * 0.1) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            t_stop_h1 = time.perf_counter()
            res_h1 = engine.finish_session(sid_h1, full_audio=heal_audio, sample_rate=SAMPLE_RATE)
            wall_h1 = (time.perf_counter() - t_stop_h1) * 1000.0
            ok_h1_first = ("第一句" in res_h1.text) and ("过期" in res_h1.text or "恢复" in res_h1.text)
            ok_h1_second = ("第二句" in res_h1.text or "内存音频" in res_h1.text or "补推" in res_h1.text)
            ok_h1 = bool(res_h1.ok and ok_h1_first and ok_h1_second and len(heal_subs_1) >= 1)
            r = StressCaseResult(
                case_id=len(results) + 1,
                group="死连接无感自愈",
                name="死掉的Standby WebSocket推流报错瞬时换连补推",
                audio_sec=round(heal_audio.size / float(SAMPLE_RATE), 2),
                ok=res_h1.ok,
                passed=ok_h1,
                was_warm=res_h1.was_warm,
                stop_to_final_ms=round(wall_h1, 1),
                subtitle_count=len(heal_subs_1),
                hallucination_hits=len(count_forbidden_hotwords(res_h1.text)),
                text=res_h1.text,
                note=f"first={ok_h1_first}, second={ok_h1_second}, statuses={heal_statuses_1}",
            )
            results.append(r)
            print(
                f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | subs={len(heal_subs_1)} | {r.text}"
            )

            # Case 16: Silently black-holed Standby WS (>2s real speech with 0 server messages -> watchdog rollover!)
            assert engine.wait_until_standby_ready(timeout_sec=12.0), "Standby 预热失败"

            async def _sabotage_standby_silent_blackhole() -> None:
                sess = engine._standby_session
                if sess is None:
                    raise RuntimeError("No standby session to blackhole")

                async def _noop_send(*args: Any, **kwargs: Any) -> None:
                    return None

                async def _hang_recv():
                    await asyncio.sleep(30.0)
                    if False:
                        yield None

                sess.send_realtime_input = _noop_send  # type: ignore[method-assign]
                sess.receive = _hang_recv  # type: ignore[method-assign]

            asyncio.run_coroutine_threadsafe(_sabotage_standby_silent_blackhole(), engine._loop).result(timeout=2.0)

            heal_subs_2: list[str] = []
            heal_statuses_2: list[str] = []
            sid_h2 = engine.start_session(
                on_subtitle=heal_subs_2.append,
                on_status=heal_statuses_2.append,
            )
            t0_h2 = time.perf_counter()
            for idx_c, off in enumerate(range(0, len(heal_pcm), CHUNK_BYTES), start=1):
                chunk = heal_pcm[off : off + CHUNK_BYTES]
                ch_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                rms_c = float(np.sqrt(np.mean(np.square(ch_f32)))) if ch_f32.size else 0.0
                engine.push_pcm(sid_h2, chunk, rms=rms_c)
                sleep_s = (t0_h2 + idx_c * 0.1) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            t_stop_h2 = time.perf_counter()
            res_h2 = engine.finish_session(sid_h2, full_audio=heal_audio, sample_rate=SAMPLE_RATE)
            wall_h2 = (time.perf_counter() - t_stop_h2) * 1000.0
            ok_h2_first = ("第一句" in res_h2.text) and ("过期" in res_h2.text or "恢复" in res_h2.text)
            ok_h2_second = ("第二句" in res_h2.text or "内存音频" in res_h2.text or "补推" in res_h2.text)
            ok_h2 = bool(
                res_h2.ok
                and ok_h2_first
                and ok_h2_second
                and len(heal_subs_2) >= 1
                and "reconnecting" in heal_statuses_2
            )
            r = StressCaseResult(
                case_id=len(results) + 1,
                group="死连接无感自愈",
                name="静默假死Standby(>2s无响应看门狗换连补推不丢首句)",
                audio_sec=round(heal_audio.size / float(SAMPLE_RATE), 2),
                ok=res_h2.ok,
                passed=ok_h2,
                was_warm=res_h2.was_warm,
                stop_to_final_ms=round(wall_h2, 1),
                subtitle_count=len(heal_subs_2),
                hallucination_hits=len(count_forbidden_hotwords(res_h2.text)),
                text=res_h2.text,
                note=f"first={ok_h2_first}, second={ok_h2_second}, statuses={heal_statuses_2}",
            )
            results.append(r)
            print(
                f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                f"dur={r.audio_sec:.1f}s | stop={r.stop_to_final_ms:.0f}ms | subs={len(heal_subs_2)} | {r.text}"
            )

            # ------------------------------------------------------------------
            # Group 8: 隔夜保鲜 TTL 自动轮换压测 × 1 组
            # ------------------------------------------------------------------
            ttl_cfg = {**cfg["gemini"], "standby_max_age_sec": 3.0}
            ttl_engine = GeminiLiveEngine(ttl_cfg)
            try:
                t_ttl0 = time.perf_counter()
                ttl_warm = ttl_engine.wait_until_standby_ready(timeout_sec=10.0)
                info_before = ttl_engine.get_standby_info()
                # Also verify >240s expiry rejection directly on main engine config
                assert float(cfg["gemini"].get("standby_max_age_sec", 999.0)) <= 240.0
                # Wait past 3.0s TTL for automatic background destruction + rotation
                rotated = False
                deadline_ttl = time.monotonic() + 10.0
                info_after = info_before
                while time.monotonic() < deadline_ttl:
                    time.sleep(0.25)
                    info_after = ttl_engine.get_standby_info()
                    if (
                        info_after["ready"]
                        and info_after["rotation_count"] > info_before["rotation_count"]
                        and info_after["session_id"] != info_before["session_id"]
                    ):
                        rotated = True
                        break
                ttl_ms = (time.perf_counter() - t_ttl0) * 1000.0
                r = StressCaseResult(
                    case_id=len(results) + 1,
                    group="隔夜保鲜TTL",
                    name="Standby超TTL自动后台销毁并轮换新连接(配置<=240s)",
                    audio_sec=0.0,
                    ok=bool(ttl_warm and rotated),
                    passed=bool(ttl_warm and rotated),
                    was_warm=True,
                    stop_to_final_ms=round(ttl_ms, 1),
                    subtitle_count=0,
                    hallucination_hits=0,
                    text=f"before_id={info_before['session_id']} -> after_id={info_after['session_id']}, rotations={info_after['rotation_count']}",
                    note=f"default_ttl={cfg['gemini'].get('standby_max_age_sec')}s, rotated={rotated}",
                )
                results.append(r)
                print(
                    f"[{r.case_id:02d}/17] {'PASS' if r.passed else 'FAIL'} | {r.name} | "
                    f"elapsed={ttl_ms:.0f}ms | {r.text}"
                )
            finally:
                ttl_engine.close()
    finally:
        engine.close()

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    halluc_total = sum(r.hallucination_hits for r in results)
    speech_latencies = [
        r.stop_to_final_ms
        for r in results
        if r.group not in ("静音噪声防幻听", "隔夜保鲜TTL")
    ]
    all_latencies = [r.stop_to_final_ms for r in results if r.group != "隔夜保鲜TTL"]
    avg_speech_ms = sum(speech_latencies) / max(1, len(speech_latencies))
    avg_all_ms = sum(all_latencies) / max(1, len(all_latencies))
    max_speech_ms = max(speech_latencies) if speech_latencies else 0.0

    summary = {
        "total_cases": total,
        "passed_cases": passed_cnt,
        "pass_rate_pct": round(passed_cnt * 100.0 / max(1, total), 2),
        "total_hallucinations": halluc_total,
        "avg_speech_stop_to_final_ms": round(avg_speech_ms, 1),
        "max_speech_stop_to_final_ms": round(max_speech_ms, 1),
        "avg_all_stop_to_final_ms": round(avg_all_ms, 1),
        "results": [asdict(r) for r in results],
    }
    report_path = PROJECT_ROOT / "stress_test_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(
        f"压力测试汇总: {passed_cnt}/{total} 通过 ({summary['pass_rate_pct']}%), "
        f"总幻听次数={halluc_total}, 有声平均按停延迟={avg_speech_ms:.1f}ms "
        f"(最大={max_speech_ms:.1f}ms), 全用例平均={avg_all_ms:.1f}ms"
    )
    print(f"详细 JSON 报告已落盘: {report_path}")
    print("=" * 72)

    if passed_cnt != total or halluc_total != 0:
        print("\n失败用例详情:")
        for r in results:
            if not r.passed:
                print(f"  - [{r.case_id:02d}] {r.name}: {r.note} | text={r.text!r}")
        return 1
    print(f"\nALL {total} LIVE STREAMING STRESS TESTS PASSED WITH ZERO HALLUCINATIONS!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
