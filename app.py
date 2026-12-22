"""
app.py — GenAI PR 2: Multi-Provider AI Toolkit (Streamlit App)
Sidebar provider/model switcher (Gemini / Groq / Optional OpenAI) + 5 core tools + Call Log Analytics.
"""

import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm_client import (
    CALLS_LOG_PATH,
    ProviderError,
    chat,
    get_structured,
    vision_chat,
)
from schemas import (
    DocumentAnalysis,
    GeneratedDataset,
    ImageComparison,
    ImageDescription,
    Invoice,
    QuizResponse,
    WhatsAppReplyResponse,
)
from story_chain import CHECKPOINT_PATH, run_story_chain

load_dotenv()

st.set_page_config(
    page_title="Multi-Provider AI Toolkit (PR 2)",
    page_icon="⚡",
    layout="wide",
)

MODEL_OPTIONS: Dict[str, List[str]] = {
    "gemini": ["gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"],
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
    "openai": ["gpt-4o-mini", "gpt-6-luna", "gpt-6.1-terra"],
}

VISION_MODEL_OPTIONS: Dict[str, List[str]] = {
    "gemini": ["gemini-3.8-flash", "gemini-2.5-flash"],
    "groq": ["meta-llama/llama-4-scout-17b-16e-instruct"],
    "openai": ["gpt-4o-mini"],
}


def render_metrics_bar(meta: Dict) -> None:
    cols = st.columns(5)
    cols[0].metric("Provider", str(meta.get("provider", "-")).upper())
    cols[1].metric("Tokens", meta.get("total_tokens", 0))
    cols[2].metric("Latency", f"{meta.get('latency_sec', 0):.2f}s")
    cols[3].metric("Est. Cost", f"${meta.get('cost_usd', 0.0):.6f}")
    cols[4].metric("Retries", meta.get("retries", 0))


def render_provider_error(pe: ProviderError) -> None:
    if pe.error_type == "rate_limit":
        st.warning(f"⏳ Rate Limit Hit: {pe}")
    elif pe.error_type == "bad_key":
        st.error(f"🔑 API Key Issue: {pe}")
    elif pe.error_type == "validation_error":
        st.error(f"🧩 Structured Validation Failed: {pe}")
    else:
        st.error(f"⚠️ Provider Error: {pe}")


with st.sidebar:
    st.title("⚡ Multi-Provider AI Toolkit")
    st.caption("Red & White GenAI PR 2 · Chapter 2")

    provider = st.selectbox(
        "Active Provider",
        options=["gemini", "groq", "openai"],
        format_func=lambda x: {
            "gemini": "Google Gemini (Free Tier)",
            "groq": "Groq LPU (Free Tier)",
            "openai": "OpenAI (Optional Prepaid)",
        }[x],
    )

    text_model = st.selectbox("Text / JSON Model", options=MODEL_OPTIONS[provider])
    vision_model = st.selectbox("Vision Model", options=VISION_MODEL_OPTIONS[provider])
    temperature = st.slider("Temperature", 0.0, 1.2, 0.3, 0.1)

    st.divider()
    st.subheader("🔑 API Key Status (.env)")
    for label, env_var in [
        ("Gemini", "GEMINI_API_KEY"),
        ("Groq", "GROQ_API_KEY"),
        ("Cloudflare", "CLOUDFLARE_API_TOKEN"),
        ("OpenAI (opt)", "OPENAI_API_KEY"),
    ]:
        val = os.getenv(env_var, "").strip()
        is_set = bool(val) and not val.startswith("your_")
        st.markdown(f"- **{label}:** {'✅ Configured' if is_set else '⚪ Not Set'}")

    st.divider()
    st.caption("Every API call is logged automatically to `calls_log.csv`.")


st.title("Multi-Provider AI Toolkit")
st.caption("Validated structured outputs, streaming chat, chained image generation, and multimodal vision.")

tabs = st.tabs(
    [
        "💬 WhatsApp Reply Assistant",
        "🧱 JSON Generator",
        "📝 Notes Quiz Maker",
        "🎨 Story Image Creator",
        "👁️ Vision & Invoice Extractor",
        "📊 Call Log & Analytics",
    ]
)

# TAB 1: WhatsApp Reply Assistant
with tabs[0]:
    st.subheader("WhatsApp Reply Assistant")
    col1, col2 = st.columns([2, 1])
    with col1:
        incoming_msg = st.text_area(
            "Incoming WhatsApp Message (use made-up messages only)",
            value="Bhai kal ka data science presentation ready hai kya? Sir bohot strict hai yaar, mujhe tension ho rahi hai!",
            height=110,
        )
    with col2:
        relationship = st.selectbox("Relationship", ["Close Friend", "Classmate", "Manager / Boss", "Client", "Family Member"])
        tone = st.selectbox("Tone", ["Supportive & Calm", "Friendly & Casual", "Professional", "Witty", "Formal", "Direct"])
        language = st.selectbox("Reply Language", ["Hinglish", "English", "Hindi", "Gujarati"])
        length = st.selectbox("Reply Length", ["Short (1 line)", "Medium (2-3 lines)", "Detailed"])

    if st.button("Generate 3 Replies + Sentiment", type="primary", key="btn_wa"):
        prompt = (
            f"Analyze the incoming WhatsApp message and generate 3 distinct reply options.\n"
            f"Incoming message: {incoming_msg}\n"
            f"Relationship: {relationship}\n"
            f"Desired tone: {tone}\n"
            f"Reply language: {language}\n"
            f"Target length: {length}\n"
            "Return incoming_sentiment (label, confidence 0-1, reasons) and exactly 3 replies."
        )
        with st.spinner(f"Calling {provider} ({text_model})..."):
            try:
                result, meta = get_structured(
                    provider=provider,
                    model_cls=WhatsAppReplyResponse,
                    messages=[{"role": "user", "content": prompt}],
                    model=text_model,
                    temperature=temperature,
                    task="whatsapp_reply",
                )
                render_metrics_bar(meta)
                sent = result.incoming_sentiment
                st.info(
                    f"**Incoming Sentiment:** `{sent.label.upper()}` "
                    f"(Confidence: {sent.confidence:.0%}) — " + "; ".join(sent.reasons)
                )
                for idx, opt in enumerate(result.replies, 1):
                    st.markdown(f"**Option {idx} — {opt.style_tag}**")
                    st.code(opt.reply_text, language=None)
            except ProviderError as pe:
                render_provider_error(pe)

    with st.expander("⚡ Live Streaming Sandbox (Task 2 — st.write_stream)"):
        stream_q = st.text_input("Quick streaming prompt", value="Explain why Gujarati uses more tokens than English in 3 bullet points.")
        if st.button("Stream Response", key="btn_stream"):
            try:
                stream_gen = chat(
                    provider=provider,
                    messages=[{"role": "user", "content": stream_q}],
                    stream=True,
                    model=text_model,
                    temperature=temperature,
                    task="streamlit_stream",
                )
                st.write_stream(stream_gen)
            except ProviderError as pe:
                render_provider_error(pe)

# TAB 2: JSON Generator
with tabs[1]:
    st.subheader("Validated JSON Dataset Generator")
    ds_desc = st.text_area(
        "Describe the dataset & fields you want",
        value="Synthetic Indian e-commerce orders with order_id, customer_city, category, amount_inr, payment_mode, and delivery_status.",
        height=90,
    )
    row_count = st.slider("Number of rows", min_value=3, max_value=25, value=8)

    if st.button("Generate Validated JSON", type="primary", key="btn_json"):
        prompt = (
            f"Generate a realistic synthetic dataset matching this description: {ds_desc}\n"
            f"Produce EXACTLY {row_count} rows inside `rows`. Use fake/synthetic values only."
        )
        with st.spinner(f"Generating {row_count} validated rows via {provider}..."):
            try:
                ds, meta = get_structured(
                    provider=provider,
                    model_cls=GeneratedDataset,
                    messages=[{"role": "user", "content": prompt}],
                    model=text_model,
                    temperature=temperature,
                    task="json_generator",
                )
                render_metrics_bar(meta)
                st.success(f"**{ds.dataset_name}** — {ds.description} ({len(ds.rows)} rows)")
                df = pd.DataFrame(ds.rows)
                st.dataframe(df, use_container_width=True)
                json_str = json.dumps(ds.rows, indent=2, ensure_ascii=False)
                c1, c2 = st.columns(2)
                c1.download_button("⬇️ Download JSON", json_str, file_name=f"{ds.dataset_name.lower().replace(' ', '_')}.json", mime="application/json")
                c2.download_button("⬇️ Download CSV", df.to_csv(index=False), file_name=f"{ds.dataset_name.lower().replace(' ', '_')}.csv", mime="text/csv")
            except ProviderError as pe:
                render_provider_error(pe)

# TAB 3: Notes Quiz Maker
with tabs[2]:
    st.subheader("Notes Quiz Maker (Interactive Scoring)")
    sample_notes_path = Path("data/sample_study_notes.txt")
    default_notes = (
        sample_notes_path.read_text(encoding="utf-8")
        if sample_notes_path.exists()
        else "Paste 200-800 words of your study notes here..."
    )
    notes_text = st.text_area("Study Notes (200-800 words)", value=default_notes, height=200)
    st.caption(f"Current word count: **{len(notes_text.split())}** words (recommended: 200-800).")
    num_q = st.slider("Number of MCQs", 3, 12, 5)

    if st.button("Generate Quiz", type="primary", key="btn_quiz"):
        prompt = (
            f"Create EXACTLY {num_q} multiple-choice questions strictly grounded in the study notes below. "
            "Every question MUST be answerable directly from the notes without outside facts.\n\n"
            f"STUDY NOTES:\n{notes_text}"
        )
        with st.spinner(f"Building {num_q}-question quiz via {provider}..."):
            try:
                quiz, meta = get_structured(
                    provider=provider,
                    model_cls=QuizResponse,
                    messages=[{"role": "user", "content": prompt}],
                    model=text_model,
                    temperature=0.2,
                    task="notes_quiz_maker",
                )
                st.session_state["quiz_data"] = quiz.model_dump()
                st.session_state["quiz_meta"] = meta
            except ProviderError as pe:
                render_provider_error(pe)

    if "quiz_data" in st.session_state:
        render_metrics_bar(st.session_state["quiz_meta"])
        quiz_dict = st.session_state["quiz_data"]
        st.markdown(f"### Quiz: {quiz_dict['topic']}")
        user_answers = {}
        for idx, q in enumerate(quiz_dict["questions"]):
            st.markdown(f"**Q{idx + 1}. {q['question']}**")
            choice = st.radio(
                f"Select answer for Q{idx + 1}",
                options=list(range(4)),
                format_func=lambda i, opts=q["options"]: f"{chr(65 + i)}. {opts[i]}",
                key=f"quiz_q_{idx}",
                label_visibility="collapsed",
            )
            user_answers[idx] = choice

        if st.button("Submit & Grade Quiz", key="btn_grade"):
            score = 0
            for idx, q in enumerate(quiz_dict["questions"]):
                correct = q["correct_index"]
                if user_answers[idx] == correct:
                    score += 1
                    st.success(f"Q{idx + 1}: Correct! ({chr(65 + correct)}) — {q['explanation']}")
                else:
                    st.error(
                        f"Q{idx + 1}: Incorrect. Your answer: {chr(65 + user_answers[idx])} | "
                        f"Correct: {chr(65 + correct)} — {q['explanation']}"
                    )
            total_q = len(quiz_dict["questions"])
            st.metric("Final Score", f"{score} / {total_q} ({score / total_q:.0%})")

# TAB 4: Story Image Creator
with tabs[3]:
    st.subheader("Chained Story Image Creator (Cloudflare FLUX.1 schnell)")
    c1, c2, c3 = st.columns([2, 1, 1])
    idea = c1.text_input("Story Idea", value="A curious young robot in Ahmedabad learns how to fly a kite on Uttarayan.")
    art_style = c2.selectbox(
        "Art Style",
        ["Warm watercolor storybook", "Studio Ghibli anime", "Vibrant Pixar 3D", "Minimalist flat vector"],
    )
    num_scenes = c3.selectbox("Scenes", [3, 4], index=0)
    resume_ckpt = st.checkbox("Resume from checkpoint (outputs/story_checkpoint.json)", value=CHECKPOINT_PATH.exists())

    if st.button("Run Story Chain", type="primary", key="btn_story"):
        status_box = st.status("Running multi-step story chain...", expanded=True)

        def ui_status(step: str, msg: str):
            status_box.write(f"**[{step}]** {msg}")

        try:
            state = run_story_chain(
                provider=provider,
                idea=idea,
                art_style=art_style,
                num_scenes=num_scenes,
                resume=resume_ckpt,
                model=text_model,
                status_callback=ui_status,
            )
            status_box.update(label="Story chain complete!", state="complete")
            plan = state["story_plan"]
            st.markdown(f"## 📖 {plan['title']}")
            st.info(f"**Consistent Character Sheet:** {plan['character_description']}")

            for scene in plan["scenes"]:
                num = str(scene["scene_number"])
                st.markdown(f"### Scene {num}: {scene['title']}")
                col_img, col_txt = st.columns([1, 1])
                img_path = Path(state["images"][num])
                if img_path.exists():
                    col_img.image(str(img_path), use_container_width=True)
                col_txt.write(scene["narration"])
                with col_txt.expander("Final Image Prompt"):
                    st.code(state["final_prompts"].get(num, ""), language=None)

            if state.get("errors"):
                st.warning("Some steps fell back to placeholders:\n- " + "\n- ".join(state["errors"]))

            html_path = Path(state["storybook_html"])
            if html_path.exists():
                st.download_button(
                    "⬇️ Download Storybook HTML",
                    data=html_path.read_text(encoding="utf-8"),
                    file_name="storybook.html",
                    mime="text/html",
                )
        except ProviderError as pe:
            status_box.update(label="Story chain failed", state="error")
            render_provider_error(pe)

# TAB 5: Vision AI & Invoice Extractor
with tabs[4]:
    st.subheader("Vision AI & Structured Invoice Extractor")
    v_mode = st.radio(
        "Select Vision Tool",
        ["Invoice Extractor (Project 3)", "Image Describer", "Document Analyzer", "Compare 2 Images"],
        horizontal=True,
    )

    if v_mode == "Invoice Extractor (Project 3)":
        st.caption("Validates line-item math (`qty * unit_price == line_total`), `sum(lines) == subtotal`, and `subtotal + tax == total` within ±0.01. Failures are flagged for human review.")
        uploaded_invoices = st.file_uploader(
            "Upload 1 or more Invoice Images (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="inv_upload",
        )
        if st.button("Extract & Validate Invoices", type="primary", key="btn_inv") and uploaded_invoices:
            rows_export = []
            for up in uploaded_invoices:
                img_bytes = up.read()
                mime = up.type or "image/png"
                st.markdown(f"#### 📄 {up.name}")
                c_img, c_res = st.columns([1, 2])
                c_img.image(img_bytes, use_container_width=True)
                prompt = (
                    "Extract all fields from this invoice image accurately into JSON. "
                    "Ensure every line item has description, quantity, unit_price, line_total, "
                    "and ensure subtotal, tax, and total match the printed invoice numbers."
                )
                with st.spinner(f"Extracting {up.name} via {provider} ({vision_model})..."):
                    try:
                        inv, meta = vision_chat(
                            provider=provider,
                            prompt=prompt,
                            image_bytes_list=[(img_bytes, mime)],
                            model_cls=Invoice,
                            max_retries=3,
                            model=vision_model,
                            task="invoice_extractor",
                        )
                        c_res.success("✅ Passed strict Pydantic arithmetic validation (±0.01)")
                        c_res.json(inv.model_dump())
                        rows_export.append(
                            {
                                "file": up.name,
                                "vendor": inv.vendor,
                                "invoice_number": inv.invoice_number,
                                "date": inv.date,
                                "currency": inv.currency,
                                "subtotal": inv.subtotal,
                                "tax": inv.tax,
                                "total": inv.total,
                                "line_count": len(inv.line_items),
                                "needs_human_review": False,
                                "review_reason": "",
                            }
                        )
                    except ProviderError as pe:
                        c_res.error(f"🚩 FLAGGED FOR HUMAN REVIEW: {pe}")
                        rows_export.append(
                            {
                                "file": up.name,
                                "vendor": "",
                                "invoice_number": "",
                                "date": "",
                                "currency": "",
                                "subtotal": None,
                                "tax": None,
                                "total": None,
                                "line_count": 0,
                                "needs_human_review": True,
                                "review_reason": str(pe),
                            }
                        )
            if rows_export:
                df_inv = pd.DataFrame(rows_export)
                st.subheader("Batch Extraction Summary")
                st.dataframe(df_inv, use_container_width=True)
                st.download_button("⬇️ Export Invoices CSV", df_inv.to_csv(index=False), file_name="extracted_invoices.csv", mime="text/csv")

    elif v_mode == "Image Describer":
        up = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"], key="desc_up")
        if up and st.button("Describe Image (3 Levels + Alt Text)", type="primary"):
            img_bytes = up.read()
            st.image(img_bytes, width=360)
            try:
                res, meta = vision_chat(
                    provider=provider,
                    prompt="Provide brief, detailed, and technical descriptions plus concise accessibility alt_text for this image.",
                    image_bytes_list=[(img_bytes, up.type or "image/png")],
                    model_cls=ImageDescription,
                    model=vision_model,
                    task="image_describer",
                )
                render_metrics_bar(meta)
                st.markdown(f"**Brief:** {res.brief}")
                st.markdown(f"**Detailed:** {res.detailed}")
                st.markdown(f"**Technical:** {res.technical}")
                st.info(f"**Alt Text:** {res.alt_text}")
            except ProviderError as pe:
                render_provider_error(pe)

    elif v_mode == "Document Analyzer":
        up = st.file_uploader("Upload Ticket, Menu, or Sample Marksheet", type=["png", "jpg", "jpeg"], key="doc_up")
        if up and st.button("Analyze Document", type="primary"):
            img_bytes = up.read()
            st.image(img_bytes, width=380)
            try:
                res, meta = vision_chat(
                    provider=provider,
                    prompt="Identify the document type, extract key facts, and generate 3 grounded Q&A pairs from this document image.",
                    image_bytes_list=[(img_bytes, up.type or "image/png")],
                    model_cls=DocumentAnalysis,
                    model=vision_model,
                    task="document_analyzer",
                )
                render_metrics_bar(meta)
                st.markdown(f"**Document Type:** `{res.document_type}`")
                st.markdown("**Key Facts:**\n" + "\n".join(f"- {f}" for f in res.key_facts))
                st.markdown("**3 Grounded Q&A:**")
                for qa in res.qa_pairs:
                    st.markdown(f"- **Q:** {qa.question}  \n  **A:** {qa.answer}")
            except ProviderError as pe:
                render_provider_error(pe)

    elif v_mode == "Compare 2 Images":
        c1, c2 = st.columns(2)
        up1 = c1.file_uploader("Image 1", type=["png", "jpg", "jpeg"], key="cmp1")
        up2 = c2.file_uploader("Image 2", type=["png", "jpg", "jpeg"], key="cmp2")
        if up1 and up2 and st.button("Compare Both Images", type="primary"):
            b1, b2 = up1.read(), up2.read()
            c1.image(b1, use_container_width=True)
            c2.image(b2, use_container_width=True)
            try:
                res, meta = vision_chat(
                    provider=provider,
                    prompt="Compare these two images carefully. List concrete similarities, differences, and an overall summary.",
                    image_bytes_list=[(b1, up1.type or "image/png"), (b2, up2.type or "image/png")],
                    model_cls=ImageComparison,
                    model=vision_model,
                    task="image_compare",
                )
                render_metrics_bar(meta)
                st.markdown("**Similarities:**\n" + "\n".join(f"- {s}" for s in res.similarities))
                st.markdown("**Differences:**\n" + "\n".join(f"- {d}" for d in res.differences))
                st.info(f"**Summary:** {res.summary}")
            except ProviderError as pe:
                render_provider_error(pe)

# TAB 6: Call Log & Analytics
with tabs[5]:
    st.subheader("API Call Log & Provider Performance Analytics")
    if CALLS_LOG_PATH.exists():
        df_log = pd.read_csv(CALLS_LOG_PATH)
        if not df_log.empty:
            summary = (
                df_log.groupby("provider")
                .agg(
                    calls=("success", "count"),
                    success_rate=("success", lambda s: round(100 * s.mean(), 1)),
                    avg_latency_s=("latency_sec", "mean"),
                    avg_cost_usd=("cost_usd", "mean"),
                    avg_retries=("retries", "mean"),
                    total_tokens=("total_tokens", "sum"),
                )
                .reset_index()
            )
            llm_only = summary[summary["provider"].isin(["gemini", "groq", "openai"])]
            if not llm_only.empty:
                fastest = llm_only.loc[llm_only["avg_latency_s"].idxmin(), "provider"]
                cheapest = llm_only.loc[llm_only["avg_cost_usd"].idxmin(), "provider"]
                most_valid = llm_only.loc[llm_only["success_rate"].idxmax(), "provider"]
                k1, k2, k3 = st.columns(3)
                k1.metric("⚡ Fastest Provider", fastest.upper())
                k2.metric("💰 Cheapest Provider", cheapest.upper())
                k3.metric("🎯 Most Valid-JSON Provider", most_valid.upper())

            st.markdown("#### Provider Summary Table")
            st.dataframe(summary, use_container_width=True)
            st.markdown("#### Recent Logged Calls")
            st.dataframe(df_log.tail(25), use_container_width=True)
        else:
            st.info("`calls_log.csv` is empty. Run any tool above to log calls.")
    else:
        st.info("No `calls_log.csv` found yet.")
