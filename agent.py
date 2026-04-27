import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    cli,
    function_tool,
    inference,
)
from livekit.agents.metrics import LLMMetrics, STTMetrics, TTSMetrics
from livekit.plugins import silero

import mock_crm

load_dotenv()

logger = logging.getLogger("returns-agent")
logger.setLevel(logging.INFO)

# Suppress ElevenLabs output_timestamps noise (harmless internal messages)
class _SuppressOutputTimestamps(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "output_timestamps" not in record.getMessage()

logging.getLogger("livekit.agents").addFilter(_SuppressOutputTimestamps())

STT_MODEL: str = os.getenv("STT_MODEL", "deepgram/nova-2-phonecall")
LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
TTS_MODEL: str = os.getenv("TTS_MODEL", "elevenlabs/eleven_flash_v2_5")
TTS_VOICE_ID: str = os.getenv("TTS_VOICE_ID", "cgSgspJ2msm6clMCkdW9")
AGENT_NAME: str = os.getenv("AGENT_NAME", "returns-agent")

# GPT-4o-mini pricing (per 1M tokens)
_LLM_INPUT_COST_PER_M  = 0.15
_LLM_OUTPUT_COST_PER_M = 0.60

_instructions_path = Path(__file__).parent / os.getenv("INSTRUCTIONS_FILE", "instructions.txt")

if not _instructions_path.exists():
    raise FileNotFoundError(
        f"Instructions file not found: {_instructions_path}. "
        "Set INSTRUCTIONS_FILE in .env to the correct path."
    )

SYSTEM_PROMPT: str = _instructions_path.read_text(encoding="utf-8").strip()

logger.info(
    "Config | stt=%s llm=%s tts=%s voice=%s agent=%s",
    STT_MODEL, LLM_MODEL, TTS_MODEL, TTS_VOICE_ID, AGENT_NAME,
)

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


def _on_metrics(event: MetricsCollectedEvent) -> None:
    m = event.metrics

    if isinstance(m, LLMMetrics):
        input_tokens  = m.prompt_tokens or 0
        output_tokens = m.completion_tokens or 0
        total_tokens  = m.total_tokens or 0
        ttft_ms       = round((m.ttft or 0) * 1000)
        duration_ms   = round((m.duration or 0) * 1000)
        input_cost    = (input_tokens  / 1_000_000) * _LLM_INPUT_COST_PER_M
        output_cost   = (output_tokens / 1_000_000) * _LLM_OUTPUT_COST_PER_M
        total_cost    = input_cost + output_cost
        logger.info(
            "LLM  | ttft=%dms  duration=%dms  "
            "tokens(in=%d out=%d total=%d)  "
            "cost($in=%.6f $out=%.6f $total=%.6f)",
            ttft_ms, duration_ms,
            input_tokens, output_tokens, total_tokens,
            input_cost, output_cost, total_cost,
        )

    elif isinstance(m, STTMetrics):
        duration_ms = round((m.duration or 0) * 1000)
        logger.info(
            "STT  | duration=%dms  audio_duration=%.2fs",
            duration_ms,
            m.audio_duration or 0,
        )

    elif isinstance(m, TTSMetrics):
        ttfb_ms     = round((m.ttfb or 0) * 1000)
        duration_ms = round((m.duration or 0) * 1000)
        char_count  = m.characters_count or 0
        logger.info(
            "TTS  | ttfb=%dms  duration=%dms  chars=%d",
            ttfb_ms, duration_ms, char_count,
        )


class ReturnsAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_PROMPT)

    async def on_enter(self) -> None:
        await self.session.say(
            "Thank you for calling StyleShop. "
            "My name is Alex and I handle returns. "
            "How can I help you today?",
            allow_interruptions=False,
        )

    @function_tool
    async def check_order_status(self, order_id: str) -> dict:
        """
        Check the return eligibility of a customer's order.

        Always call this before making any statement about return eligibility.
        Never guess eligibility from prior context.

        Args:
            order_id: The order ID provided by the customer.

        Returns:
            found, order_id, customer_name, item, status, days_since_delivery,
            eligible_for_return, return_window_days, days_remaining when found.
            found=False and message when not found.
        """
        await self.session.say(
            "Sure, let me pull up your order right now.",
            allow_interruptions=False,
        )
        result = mock_crm.check_order_status(order_id)
        logger.info("CRM  | order_id=%s result=%s", order_id, result)
        return result


@server.rtc_session(agent_name=AGENT_NAME)
async def returns_session(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=inference.STT(model=STT_MODEL),
        llm=inference.LLM(model=LLM_MODEL),
        tts=inference.TTS(model=TTS_MODEL, voice=TTS_VOICE_ID),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    session.on("metrics_collected", _on_metrics)

    await session.start(agent=ReturnsAgent(), room=ctx.room)
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)
