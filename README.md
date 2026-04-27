# Voice-Enabled Returns Agent

> A real-time voice AI assistant that handles incoming customer calls and processes e-commerce returns — built with LiveKit Agents, Deepgram, OpenAI, and ElevenLabs.

---

## Overview

When a customer calls StyleShop, this agent answers, identifies their order, checks return eligibility against a CRM, and guides them through the return process — all in natural spoken conversation. No hold music. No menu trees.

**Capabilities**

- Answer and greet incoming phone calls automatically
- Look up order details and return eligibility by order ID
- Guide eligible customers through the return process
- Enforce the 30-day return policy without exceptions
- Deflect off-topic questions to the main support line
- Share order details (item, status, delivery date) on request

---

## Part 1 — Architecture & Latency

### System Architecture

```mermaid
flowchart TD
    subgraph customer [Customer]
        Phone["📞 Phone"]
    end

    subgraph livekit [LiveKit Cloud]
        SIP["SIP Trunk"]
        Worker["Agent Worker"]
    end

    subgraph pipeline [AI Pipeline]
        STT["Deepgram\nFlux\nSTT + Turn Detection"]
        VAD["Silero VAD\nEnd-of-Turn"]
        LLM["OpenAI\nGPT-4o-mini"]
        TTS["ElevenLabs\nFlash v2.5\nTTS"]
    end

    subgraph tools [Tools]
        CRM["Mock CRM\ncheck_order_status()"]
    end

    Phone -->|"SIP / PSTN"| SIP
    SIP -->|"RTC audio"| Worker
    Worker --> STT
    STT -->|"transcript"| VAD
    VAD -->|"confirmed turn"| LLM
    LLM -->|"function call"| CRM
    CRM -->|"JSON result"| LLM
    LLM -->|"text stream"| TTS
    TTS -->|"audio"| Worker
    Worker --> SIP
    SIP --> Phone
```

### Call Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Customer
    participant LiveKit as LiveKit SIP
    participant Agent as Agent Worker
    participant Deepgram as Deepgram Flux STT
    participant GPT as OpenAI GPT-4o-mini
    participant CRM as Mock CRM
    participant ElevenLabs as ElevenLabs TTS

    Customer->>LiveKit: Incoming call
    LiveKit->>Agent: Dispatch job
    Agent->>ElevenLabs: Synthesize greeting
    ElevenLabs-->>Customer: "Thank you for calling StyleShop..."

    Customer->>Deepgram: "I want to return order 99124"
    Deepgram-->>Agent: Transcript
    Agent->>GPT: Transcript + tool definitions
    GPT-->>Agent: Call check_order_status("99124")
    Agent->>ElevenLabs: Hold phrase
    ElevenLabs-->>Customer: "Sure, let me pull that up..."
    Agent->>CRM: check_order_status("99124")
    CRM-->>Agent: eligible_for_return = true
    Agent->>GPT: Tool result
    GPT-->>Agent: Response text
    Agent->>ElevenLabs: Synthesize response
    ElevenLabs-->>Customer: "Great news! Your order is eligible..."
```

### Latency Optimisation Techniques

Three techniques are applied to minimise time-to-first-token (TTFT) and keep the conversation feeling natural.

---

**1. Preemptive LLM Generation**

LiveKit speculatively starts the LLM request before the VAD fires the hard end-of-turn event. If the user continues speaking the request is cancelled and restarted — on typical turns this saves 200–500 ms.

Observed in logs: `using preemptive generation {"preemptive_lead_time": 0.514s}`

---

**2. VAD Pre-warming**

The Silero VAD neural network is loaded once per worker process at startup rather than per call. Every caller gets a warm VAD from the first second — no cold-start penalty.

---

**3. Hold Phrase During Tool Calls**

When the agent calls the CRM, it immediately speaks a filler phrase while the lookup runs in the background. The customer hears a response instantly instead of silence.

---

### Observed Latency

Measured from console mode with a wideband microphone (production SIP calls will vary).

| Metric | Observed | Meaning |
|---|---|---|
| `end_of_turn` | 550 ms | VAD silence detection |
| `llm_ttft` | 1 205 ms | GPT-4o-mini time to first token |
| `tts_ttfb` | 954 ms | ElevenLabs time to first byte |
| `e2e` | 2 740 ms | Full user-speech to agent-speech |

> Production target of sub-1 500 ms e2e is achievable by substituting Groq (LLM) and Cartesia (TTS).

---

## Part 2 — Prompt Engineering & Tool Calling

### System Prompt Design

The prompt lives in `instructions.txt` and is loaded at startup. It is fully editable without touching any Python code.

| Section | Purpose |
|---|---|
| Persona | Alex, friendly StyleShop returns specialist |
| Return policy | 30-day window, original condition required |
| Workflow | Step-by-step call handling with branch logic |
| Tool guardrail | Must call `check_order_status()` before any eligibility statement |
| Order details | Agent shares item and delivery info when asked |
| Off-topic deflection | Redirects non-return questions to the support line |
| Voice rules | No bullet points, no markdown, concise natural speech |

### Tool: `check_order_status`

The agent calls this tool before stating anything about a return. The docstring is sent to the LLM as the tool description. The tool also speaks a hold phrase before executing to mask CRM round-trip latency.

### Mock CRM Data

| Order ID | Item | Days Since Delivery | Status | Return Eligible |
|---|---|---|---|---|
| 99124 | Shoes | 15 | Delivered | ✅ Yes |
| 99125 | Jacket | 45 | Delivered | ❌ No — past window |
| 99999 | Hat | 0 | Shipped | ❌ No — not delivered |
| 99200 | Sneakers | 30 | Delivered | ✅ Yes — boundary case |

### All Configuration via Environment

Every model name, voice ID, and file path is sourced from `.env`. No hardcoded values exist in the code — swap any model by editing one line.

| Variable | Default | Purpose |
|---|---|---|
| `STT_MODEL` | `deepgram/flux-general-en` | Speech-to-text model |
| `LLM_MODEL` | `openai/gpt-4o-mini` | Language model |
| `TTS_MODEL` | `elevenlabs/eleven_flash_v2_5` | Text-to-speech model |
| `TTS_VOICE_ID` | ElevenLabs voice UUID | Speaker voice |
| `INSTRUCTIONS_FILE` | `instructions.txt` | System prompt file path |
| `AGENT_NAME` | `returns-agent` | LiveKit dispatch name |

---

## Part 3 — Automated Testing

### Strategy

```mermaid
flowchart LR
    subgraph L1 [Level 1 — CRM Unit Tests]
        A["test_valid_eligible_order"]
        B["test_past_return_window"]
        C["test_invalid_order_id"]
        D["test_whitespace_stripped"]
        E["test_not_yet_delivered"]
        F["test_days_remaining"]
        G["test_days_remaining_zero"]
        H["test_boundary_30_days"]
    end

    subgraph L2 [Level 2 — LLM Policy Tests]
        I["test_llm_refuses_past_window"]
        J["test_llm_handles_invalid_id"]
        K["test_llm_approves_valid_return"]
    end

    L1 -->|"Always runs\nNo API keys\n~5 seconds"| Pass1["✅ 8 passed"]
    L2 -->|"Requires OPENAI_API_KEY\nAuto-skipped if no network"| Pass2["✅ 3 passed / skipped"]
```

### Level 1 — CRM Unit Tests

Pure Python, zero network calls, always run. These verify the mock data layer is deterministic and correct — eligibility logic, edge cases, invalid IDs, and boundary conditions (exactly 30 days).

### Level 2 — LLM Policy Tests

Injects a pre-built tool result directly into the OpenAI message history so the LLM receives a fixed, deterministic CRM outcome. Asserts on the *intent* of the response — not on exact wording — avoiding fragile string matching. Runs at `temperature=0` for maximum reproducibility.

**Test results (current)**

```
8 passed in 5.22s  (CRM — always)
3 passed / skipped (LLM — requires network to api.openai.com)
```

---

## Setup & Usage

### Prerequisites

- Python 3.11+
- [LiveKit Cloud](https://cloud.livekit.io) account — free tier is sufficient
- OpenAI API key — only required for LLM policy tests; the voice agent itself uses LiveKit Inference

### Installation

```bash
git clone https://github.com/PatronCode/oder-return-voice-agent.git
cd oder-return-voice-agent

python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and fill in your credentials.

```bash
cp .env.example .env
```

| Variable | Required | Where to get it |
|---|---|---|
| `LIVEKIT_URL` | Yes | [cloud.livekit.io](https://cloud.livekit.io) → Settings |
| `LIVEKIT_API_KEY` | Yes | Same |
| `LIVEKIT_API_SECRET` | Yes | Same |
| `OPENAI_API_KEY` | Tests only | [platform.openai.com](https://platform.openai.com) |
| `DEEPGRAM_API_KEY` | Optional | Direct plugin only |
| `ELEVENLABS_API_KEY` | Optional | Direct plugin only |

### Running the Agent

```bash
# Local voice test — uses your microphone, no phone number needed
python agent.py console

# Connect to LiveKit Cloud — works with Playground and SIP
python agent.py dev
```

### Running Tests

```bash
# CRM unit tests only — instant, no API keys needed
pytest tests/test_returns.py -v -k "not LLMPolicy"

# Full suite including LLM policy tests
pytest tests/test_returns.py -v
```

### Test Scenarios

| Say this | Expected behaviour |
|---|---|
| `"I want to return order 99124"` | Approves return, offers prepaid shipping label |
| `"I want to return order 99125"` | Refuses politely — 45 days, outside the window |
| `"My order number is INVALID999"` | Asks customer to verify the order number |
| `"What did I order on 99124?"` | Shares item name, status, and delivery date |
| `"What are your store hours?"` | Redirects to main support line |

---

## Project Structure

```
returns-agent/
├── agent.py             — LiveKit voice agent, pipeline, metrics, tools
├── mock_crm.py          — Mock CRM data and order lookup function
├── instructions.txt     — System prompt (edit without touching code)
├── tests/
│   └── test_returns.py  — CRM unit tests and LLM policy tests
├── Dockerfile           — Cloud deployment via lk agent create
├── .dockerignore
├── .env.example         — Environment variable template
├── requirements.txt
└── README.md
```

---

## Technology Choices

| Component | Technology | Reason |
|---|---|---|
| Voice framework | LiveKit Agents v1 | Open-source, native STT→LLM→TTS pipeline, built-in SIP telephony and tool calling |
| STT | Deepgram Flux | First conversational STT model with built-in turn detection, natural interruption handling, and Nova-3 level accuracy |
| LLM | OpenAI GPT-4o-mini | Fast, cost-effective, and highly reliable at structured function calling |
| TTS | ElevenLabs Flash v2.5 | Lowest-latency ElevenLabs model with natural, professional voice quality |
| VAD | Silero | Lightweight model, pre-warmed per worker to eliminate cold-start cost |
| Testing | pytest | CRM layer tests require no external services; LLM tests use intent-based assertions at temperature=0 |

### Why LiveKit over VAPI

The assignment references VAPI, but LiveKit Agents provides the same capabilities as a fully open Python framework — with native `@function_tool` support, a `console` mode for local testing without a real phone number, and LiveKit Inference which proxies Deepgram, OpenAI, and ElevenLabs through a single set of credentials. This eliminates the need to manage three separate provider API keys for the voice pipeline itself.

---

## Assumptions

| Assumption | Rationale |
|---|---|
| Mock CRM replaces a real API | In production this would be an authenticated HTTP call to the order management system |
| 30-day policy is a constant | In production this would be fetched from a policy or configuration service |
| Refund processing is out of scope | The agent confirms the return and states the 5–7 day refund window; the actual refund trigger would be a second tool call |
| Deepgram Flux for STT | Flux is a real-time conversational model designed specifically for voice agents. It has model-integrated turn detection and ultra-low latency. For pure transcription use cases, `nova-3` remains available as a fallback via `.env` |
