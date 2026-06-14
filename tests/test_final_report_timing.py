"""Timing block semantics — cached ASR vs fresh Whisper."""

from final_report_builder import build_timing_block


def test_cached_asr_uses_session_wall_not_original_whisper() -> None:
    timing = build_timing_block(
        frozen={"source": "file_cache", "elapsed_sec": 1238.0, "chars": 9000},
        whisper_session_sec=0.12,
        orchestration_sec=26.34,
        session_wall_sec=30.73,
    )
    assert timing["asr_cached"] is True
    assert timing["total_sec"] == 30.73
    assert timing["whisper_original_sec"] == 1238.0
    assert timing["whisper_sec"] == 0.12
    assert timing["bar_mode"] == "session"


def test_fresh_whisper_includes_asr_in_total() -> None:
    timing = build_timing_block(
        frozen={"source": "whisper", "elapsed_sec": 1200.0, "chars": 9000},
        whisper_session_sec=1200.0,
        orchestration_sec=26.0,
        session_wall_sec=1235.0,
    )
    assert timing["asr_cached"] is False
    assert timing["whisper_sec"] == 1200.0
    assert timing["total_sec"] == 1235.0
    assert timing["bar_mode"] == "full"
