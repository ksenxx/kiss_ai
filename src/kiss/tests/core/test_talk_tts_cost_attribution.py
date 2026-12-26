# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: talk-tool TTS spend must reach the task's reported cost.

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.server.test_talk_tts_cost_attribution``; the non-core tests remain there.
The live call's billed usage is checked by
``test_talk_speech_synthesis_e2e.test_synthesize_returns_playable_mp3_and_billed_usage``.
"""

from kiss.core.speech_synthesis import synthesize_talk_audio


class TestSynthesizeTalkAudioUsage:
    def test_empty_text_reports_no_usage(self) -> None:
        usage: dict = {}
        assert synthesize_talk_audio("   ", usage_out=usage) is None
        assert usage == {}

    def test_failed_synthesis_still_reports_usage_keys(self) -> None:
        usage: dict = {}
        assert (
            synthesize_talk_audio(
                "hello", model="no-such-model-xyz", usage_out=usage,
            )
            is None
        )
        assert usage["budget_used"] == 0.0
        assert usage["total_tokens_used"] == 0
