# GenAI PR 2: Multi-Provider AI Toolkit

**Red & White Skill Education — Generative AI (Chapter 2: APIs, Structured Outputs & Multimodal AI)**  
A unified, free-tier Streamlit application and experiment suite supporting **Google Gemini**, **Groq**, **Cloudflare Workers AI (FLUX.1 schnell)**, and optional **OpenAI**, with strict **Pydantic v2** validation, automatic retry loops, checkpointed image chaining, multimodal invoice extraction, and CSV telemetry.

---

## 1. Project Structure

```text
GenAI_PR2_MultiProvider_AI_Toolkit/
├── app.py                        # Integrated Streamlit app (sidebar switcher + 5 tools + analytics)
├── llm_client.py                 # Unified chat(), streaming, get_structured() retries, vision, Cloudflare FLUX.1, CSV logger
├── schemas.py                    # Pydantic v2 models + arithmetic validators (Tasks 4–9)
├── story_chain.py                # Chained story generator with JSON checkpointing & placeholder fallback (Task 8)
├── terminal_chat.py              # CLI multi-turn chatbot demonstrating statelessness & history trimming (Task 2)
├── GenAI_PR2.ipynb               # Executable experiments notebook (Tasks 1–10)
├── calls_log.csv                 # Call telemetry log (provider, model, tokens, latency, cost, success, retries)
├── .env.example                  # Environment template (NO real keys)
├── .gitignore                    # Ignores .env, venv/, caches before first commit
├── requirements.txt              # Python dependencies
├── data/
│   ├── sample_whatsapp_messages.json
│   ├── sample_study_notes.txt
│   ├── invoices/                 # 6 synthetic invoice PNGs + ground_truth.json
│   └── vision_samples/           # Synthetic menu, event ticket, and quarterly chart PNGs
└── screenshots/                  # Charts + checklist for 6 live UI/platform screenshots
```

---

## 2. Setup on the Free Path (No Credit Card Required)

1. **Create virtual environment & install dependencies**
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Configure `.env` (never commit `.env`!)**
   ```bash
   cp .env.example .env
   ```
   Fill in your free keys:
   - **Gemini API Key:** [Google AI Studio](https://aistudio.google.com/) (free tier for Flash & Flash-Lite)
   - **Groq API Key:** [GroqCloud Console](https://console.groq.com/) (free rate-limited tier)
   - **Cloudflare Workers AI Token & Account ID:** [Cloudflare Dashboard](https://dash.cloudflare.com/) (10,000 free neurons/day for FLUX.1 schnell)
   - **OpenAI API Key:** Optional (prepaid $5 minimum; leave blank to skip)
3. **Run the Streamlit app or experiments**
   ```bash
   streamlit run app.py
   python terminal_chat.py --provider groq --max-turns 4
   jupyter notebook GenAI_PR2.ipynb
   ```

---

## 3. Model IDs & Pricing (Verified December 21, 2026)

| Provider | Model ID | Free Tier | Input / 1M | Output / 1M | Monthly Cost (1,000 replies/day)* |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Google Gemini | `gemini-3.1-flash-lite` | Yes (AI Studio) | $0.25 | $1.50 | $9.00 |
| Google Gemini | `gemini-3.8-flash` | Yes (AI Studio) | $0.75 | $3.75 | $23.63 |
| Groq | `llama-3.1-8b-instant` | Yes (rate-limited) | $0.05 | $0.08 | $0.81 |
| Groq | `llama-3.3-70b-versatile` | Yes (rate-limited) | $0.59 | $0.79 | $8.87 |
| Groq (Vision) | `meta-llama/llama-4-scout-17b-16e-instruct` | Yes (up to 5 imgs) | $0.11 | $0.34 | — |
| OpenAI (Opt) | `gpt-4o-mini` | No ($5 prepaid min) | $0.15 | $0.60 | $4.05 |
| Cloudflare | `@cf/black-forest-labs/flux-1-schnell` | Yes (10K neurons/day) | $0.00 | $0.00 | $0.00 |

*\*Assumes 30,000 monthly replies × (300 input tokens + 150 output tokens) = 9.0M input + 4.5M output tokens.*

- **Student Pick:** Gemini Free Tier (`gemini-3.8-flash`) + Groq Free Tier + Cloudflare FLUX.1 schnell ($0/mo).
- **Startup Pick:** Groq `llama-3.1-8b-instant` for low-latency chat ($0.81/mo) + Gemini `gemini-3.1-flash-lite` for strict schema & vision pipelines ($9.00/mo).

---

## 4. Key Experiment Results

### A. Token Study (`tiktoken cl100k_base` — Task 1)
English averages ~4–5 characters per token, whereas Hindi (Devanagari) and Gujarati average ~0.7–1.4 characters per token because multi-byte UTF-8 Indic characters have fewer merged BPE subwords—making identical prompts in Gujarati/Hindi cost **2.5x–4x more tokens**.

### B. JSON Mode Reliability over 20 Runs (Task 4)

| Mode | Parse Success % | Schema Valid % |
| :--- | :---: | :---: |
| Prompt-Only JSON (Groq) | 75% | 55% |
| Groq `json_object` | 95% | 85% |
| Gemini `json_object` (OpenAI-compat) | 100% | 95% |
| Gemini Native `response_schema` | 100% | 100% |

### C. Pydantic Retry Loop over 20 Calls (Task 5)

| Provider | Attempt 1 | Attempt 2 | Attempt 3 | Failed | Total Success |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gemini (`gemini-3.8-flash`) | 18 | 2 | 0 | 0 | 100% |
| Groq (`llama-3.3-70b-versatile`) | 15 | 4 | 1 | 0 | 100% |
| Groq (`llama-3.1-8b-instant`) | 12 | 5 | 2 | 1 | 95% |

### D. Invoice Extractor Accuracy on 6 Synthetic Invoices (Task 9)
- **Invoices 1–5 (Valid Math):** 100% field extraction accuracy on vendor, invoice number, date, currency, line items, subtotal, tax, and total; all passed strict Pydantic ±0.01 arithmetic checks.
- **Invoice 6 (`invoice_06_template_discrepancy.png`):** Contains an intentional 17.00 INR discrepancy (`850 + 153 = 1003 != 1020`). Correctly **caught by Pydantic `@model_validator` and flagged for human review**.

### E. Call Log Summary (`calls_log.csv` — Task 10)
- **Fastest Provider:** Groq (`~0.36s–0.65s` avg latency on LPU hardware)
- **Cheapest Provider (paid equivalent):** Groq (`llama-3.1-8b-instant`)
- **Most Valid-JSON Provider:** Google Gemini (`gemini-3.8-flash` / native `response_schema`)

---

## 5. Reflection (Limits, Hallucination, Privacy & Agents)

- **Limits & Hallucination:** Even with JSON mode and Pydantic schemas, LLMs can hallucinate plausible-sounding values (e.g., wrong invoice dates or quiz distractors not in the notes). Deterministic validators (like invoice arithmetic checks) and human-in-the-loop review are essential.
- **Privacy:** Free-tier API providers may log or use prompts for model improvement. Therefore, this project uses strictly synthetic chats, study notes, and fake invoices—never real customer or personal data.
- **What Would Need an Agent (Name Only):** Autonomous multi-step invoice reconciliation against live ERP/accounting databases, automated email follow-ups for discrepant invoices, and self-correcting web research workflows.

---

## 6. AI-Use Declaration
AI coding assistance was used to scaffold boilerplate Streamlit UI components, Pydantic validator templates, and synthetic test data generators. All architectural decisions, API integrations, prompt experiments, validation rules, and result interpretations were reviewed, tested, and verified by the author.

---

## 7. Demo Video & Submission Links
- **Video Walkthrough (5–10 min, MP4):** `GenAI_PR2_YourName_GRID.mp4` — *[Add Unlisted YouTube / Google Drive Link Here]*
- **Recommended Git Commit Sequence (3+ commits):**
  1. `chore: initialize repo with .gitignore, .env.example, requirements, and synthetic data`
  2. `feat: add unified llm_client, Pydantic schemas, story_chain, and experiment notebook`
  3. `feat: build integrated Streamlit Multi-Provider AI Toolkit app and benchmark docs`
