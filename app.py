"""Streamlit UI: Clinical NLP - Automated Medical Report Summarization."""
from __future__ import annotations
import io
from datetime import datetime

import streamlit as st
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from extractor import extract_text
from summarizer import build_report

st.set_page_config(
    page_title="Clinical NLP Summarizer",
    page_icon="🩺",
    layout="wide",
)


def build_pdf(report: dict, source_name: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=LETTER, title="Medical Report Summary")
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Medical Report Summary", styles["Title"]))
    story.append(Paragraph(f"Source: {source_name}", styles["Normal"]))
    story.append(Paragraph(f"Generated: {datetime.utcnow().isoformat()} UTC", styles["Normal"]))
    story.append(Spacer(1, 12))

    stats = report["stats"]
    story.append(Paragraph("<b>Statistics</b>", styles["Heading2"]))
    story.append(Paragraph(
        f"Characters: {stats['characters']} &nbsp;|&nbsp; "
        f"Words: {stats['words']} &nbsp;|&nbsp; "
        f"Sentences: {stats['sentences']}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    story.append(Paragraph(report["summary"] or "No summary generated.", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Key Terms</b>", styles["Heading2"]))
    story.append(Paragraph(", ".join(report["keywords"]) or "None", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Clinical Sections</b>", styles["Heading2"]))
    for section, sents in report["sections"].items():
        story.append(Paragraph(f"<b>{section}</b>", styles["Heading3"]))
        if sents:
            for s in sents:
                story.append(Paragraph(f"• {s}", styles["Normal"]))
        else:
            story.append(Paragraph("No relevant findings.", styles["Italic"]))
        story.append(Spacer(1, 6))

    doc.build(story)
    return buffer.getvalue()


# ---------------- UI ----------------
st.title("🩺 Clinical NLP: Automated Medical Report Summarization")
st.caption("Upload a medical report (PDF or image). NLTK + TF-IDF will extract key findings and produce a summary you can download.")

with st.sidebar:
    st.header("Settings")
    num_sentences = st.slider("Summary length (sentences)", 3, 15, 5)
    st.markdown("---")
    st.markdown(
        "**Pipeline**\n"
        "1. Extract text (pdfplumber / Tesseract OCR)\n"
        "2. Clean + tokenize (NLTK)\n"
        "3. Rank sentences (TF-IDF)\n"
        "4. Section-aware clinical extraction"
    )

uploaded = st.file_uploader(
    "Upload medical report",
    type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    accept_multiple_files=False,
)

if uploaded is None:
    st.info("Upload a PDF or image to begin.")
    st.stop()

file_bytes = uploaded.read()

col_preview, col_result = st.columns([1, 1.3], gap="large")

with col_preview:
    st.subheader("Uploaded report")
    if uploaded.name.lower().endswith(".pdf"):
        st.download_button(
            "Download original PDF",
            data=file_bytes,
            file_name=uploaded.name,
            mime="application/pdf",
        )
        st.write(f"**File:** {uploaded.name}")
        st.write(f"**Size:** {len(file_bytes)/1024:.1f} KB")
    else:
        st.image(file_bytes, caption=uploaded.name, use_column_width=True)


with st.spinner("Extracting text..."):
    try:
        raw_text = extract_text(uploaded.name, file_bytes)
    except Exception as e:
        st.error(f"Failed to extract text: {e}")
        st.stop()

if not raw_text.strip():
    st.warning("No text could be extracted from this file.")
    st.stop()

with st.spinner("Analyzing report..."):
    report = build_report(raw_text, num_sentences=num_sentences)

with col_result:
    st.subheader("Extracted summary")
    s = report["stats"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Words", s["words"])
    c2.metric("Sentences", s["sentences"])
    c3.metric("Characters", s["characters"])

    st.markdown("### 📝 Summary")
    st.write(report["summary"] or "_No summary generated._")

    st.markdown("### 🔑 Key Terms")
    if report["keywords"]:
        st.write(" ".join(f"`{k}`" for k in report["keywords"]))
    else:
        st.write("_None detected._")

    st.markdown("### 🏥 Clinical Sections")
    for section, sents in report["sections"].items():
        with st.expander(f"{section} ({len(sents)})", expanded=bool(sents)):
            if sents:
                for sent in sents:
                    st.markdown(f"- {sent}")
            else:
                st.caption("No relevant findings detected.")

    pdf_bytes = build_pdf(report, uploaded.name)
    st.download_button(
        "⬇️ Download summary (PDF)",
        data=pdf_bytes,
        file_name=f"summary_{uploaded.name.rsplit('.',1)[0]}.pdf",
        mime="application/pdf",
    )
    st.download_button(
        "⬇️ Download summary (TXT)",
        data=(report["summary"] or "").encode("utf-8"),
        file_name=f"summary_{uploaded.name.rsplit('.',1)[0]}.txt",
        mime="text/plain",
    )

with st.expander("View raw extracted text"):
    st.text_area("Raw text", raw_text, height=300)
