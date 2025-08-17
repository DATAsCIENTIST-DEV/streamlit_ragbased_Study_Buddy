# streamlit_app.py
import streamlit as st
import json
from app import (
    STATE, action_ingest, rag_answer, generate_structured_notes,
    generate_quiz_json, quiz_markdown, generate_practice_test_md,
    load_or_create_chroma, require_vdb
)

st.set_page_config(page_title="Notes Q&A Bot", layout="wide")
st.title("Personal Notes Q&A Bot")

# Sidebar for subject
st.sidebar.header("⚙️ Settings")
subject = st.sidebar.text_input("Subject / Collection", STATE.subject)
if subject and subject != STATE.subject:
    STATE.subject = subject
    try:
        STATE.vdb = load_or_create_chroma(subject, chunks=None)
    except Exception:
        STATE.vdb = None
        st.sidebar.warning("No existing DB for this subject. Please ingest PDFs.")

st.sidebar.markdown("---")
st.sidebar.write("Choose an action from main panel")

# Upload PDFs & Ingest
st.header("Upload & Ingest PDFs")
uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if st.button("Ingest PDFs"):
    if uploaded_files:
        # Save uploaded PDFs to uploads/
        for file in uploaded_files:
            with open(f"uploads/{file.name}", "wb") as f:
                f.write(file.getbuffer())
        action_ingest()
        st.success(f"Ingested PDFs for subject '{STATE.subject}'")
    else:
        st.warning("Please upload at least one PDF.")

# Ask Question
st.header("Ask a Question")
question = st.text_input("Enter your question")
if st.button("Get Answer"):
    if require_vdb():
        ans = rag_answer(STATE.vdb, question)
        st.markdown("### Answer")
        st.write(ans)

# Generate Notes
st.header("📝 Generate Structured Notes")
topic_notes = st.text_input("Topic for notes", "overall")
if st.button("Generate Notes"):
    if require_vdb():
        notes_md = generate_structured_notes(STATE.vdb, topic_notes)
        st.markdown(notes_md)

# Generate Quiz
st.header(" Generate MCQ Quiz")
topic_quiz = st.text_input("Topic for quiz", "overall")
q_count = st.number_input("Number of MCQs", 1, 20, 5)
if st.button("Generate Quiz"):
    if require_vdb():
        quiz_json = generate_quiz_json(STATE.vdb, topic_quiz, q_count=q_count)
        quiz_md = quiz_markdown(quiz_json)
        st.markdown(quiz_md)
        st.download_button("Download Quiz JSON", json.dumps(quiz_json, indent=2), "quiz.json")

# Practice Test
st.header("Practice Test")
topic_test = st.text_input("Topic for practice test", "overall")
if st.button("Generate Practice Test"):
    if require_vdb():
        test_md = generate_practice_test_md(STATE.vdb, topic_test)
        st.markdown(test_md)
