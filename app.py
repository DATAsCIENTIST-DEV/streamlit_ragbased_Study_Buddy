import os
import re
import json
import time
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

# --- env & pretty ---
from dotenv import load_dotenv
from rich import print
from rich.console import Console
from rich.table import Table
from rich.prompt import Prompt, IntPrompt, Confirm
from tqdm import tqdm

# --- RAG stack ---
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Gemini ---
import google.generativeai as genai


# =======================
# Bootstrap / Config
# =======================
console = Console()
load_dotenv(override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
if not GOOGLE_API_KEY:
    console.print("[bold red]ERROR:[/bold red] GOOGLE_API_KEY missing in .env")
    raise SystemExit(1)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-pro").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db").strip()
DEFAULT_SUBJECT = os.getenv("DEFAULT_SUBJECT", "general").strip()
TOP_K = int(os.getenv("TOP_K", "4"))

# init LLM
genai.configure(api_key=GOOGLE_API_KEY)
_llm = genai.GenerativeModel(GEMINI_MODEL)

# make dirs
Path("uploads").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path(CHROMA_DIR).mkdir(exist_ok=True)


# =======================
# Helpers
# =======================
def slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip())
    return re.sub(r"-{2,}", "-", text).strip("-").lower() or "general"

def now_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")

def read_pdfs_from_path(path_str: str) -> List[Any]:
    """Accepts a single PDF path or a folder; returns LangChain Documents list."""
    p = Path(path_str)
    pdfs = []
    if p.is_file() and p.suffix.lower() == ".pdf":
        pdfs = [p]
    elif p.is_dir():
        pdfs = sorted([x for x in p.glob("**/*.pdf")])
    else:
        console.print(f"[red]Path not found or not a PDF/folder:[/red] {path_str}")
        return []

    docs = []
    for pdf in tqdm(pdfs, desc="Loading PDFs"):
        loader = PyPDFLoader(str(pdf))
        file_docs = loader.load()
        # add filename into metadata for traceability
        for d in file_docs:
            d.metadata = d.metadata or {}
            d.metadata["source"] = str(pdf)
        docs.extend(file_docs)

    if not docs:
        console.print("[yellow]No PDFs found to load.[/yellow]")
    else:
        console.print(f"[green]Loaded pages:[/green] {len(docs)}")
    return docs

def split_docs(docs: List[Any], chunk_size=1000, chunk_overlap=200) -> List[Any]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    console.print(f"[green]Chunks created:[/green] {len(chunks)}")
    return chunks

def get_embedder():
    console.print(f"[cyan]Embedding model:[/cyan] {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def collection_path(subject: str) -> str:
    return str(Path(CHROMA_DIR) / slugify(subject))

def load_or_create_chroma(subject: str, chunks: Optional[List[Any]] = None) -> Chroma:
    """
    If chunks provided: (re)build index and persist.
    Else: open existing collection.
    """
    persist_dir = collection_path(subject)
    embedder = get_embedder()

    if chunks:
        # rebuild collection cleanly to avoid duplicates
        if Path(persist_dir).exists():
            shutil.rmtree(persist_dir)
        vectordb = Chroma.from_documents(
            chunks, embedder, persist_directory=persist_dir, collection_name=slugify(subject)
        )
        vectordb.persist()
        console.print(f"[green]Chroma persisted at:[/green] {persist_dir}")
        return vectordb
    else:
        # open existing
        vectordb = Chroma(
            persist_directory=persist_dir,
            embedding_function=embedder,
            collection_name=slugify(subject),
        )
        console.print(f"[green]Loaded Chroma collection:[/green] {subject}")
        return vectordb

def call_gemini(prompt: str, temperature: float = 0.3) -> str:
    response = _llm.generate_content(prompt, generation_config={"temperature": temperature})
    return getattr(response, "text", "").strip()

def build_context(vectordb: Chroma, query: str, k: int = TOP_K) -> Dict[str, Any]:
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join(
        [f"[SOURCE: {d.metadata.get('source','?')}] {d.page_content}" for d in docs]
    )
    return {"docs": docs, "context": context}

def ensure_subject_dir(subject: str) -> Path:
    d = Path("outputs") / slugify(subject)
    d.mkdir(parents=True, exist_ok=True)
    return d

def save_output(subject: str, stem: str, data: str, ext: str = "md") -> Path:
    out_dir = ensure_subject_dir(subject)
    path = out_dir / f"{stem}.{ext}"
    path.write_text(data, encoding="utf-8")
    return path

def try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    # try codeblock json
    m = re.search(r"```json(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    blob = m.group(1).strip() if m else text.strip()
    # find first {...}
    j = re.search(r"\{.*\}", blob, flags=re.DOTALL)
    if not j:
        return None
    try:
        return json.loads(j.group(0))
    except Exception:
        return None


# =======================
# RAG Actions
# =======================
def rag_answer(vectordb: Chroma, query: str) -> str:
    built = build_context(vectordb, query)
    context = built["context"]
    prompt = f"""
You are a helpful study assistant. Use ONLY the provided context to answer.

CONTEXT (from student notes):
\"\"\" 
{context}
\"\"\"

QUESTION:
{query}

REQUIREMENTS:
- If answer is uncertain from context, say "I could not find this in your notes."
- Keep it concise, then add a short bullet list of key points.
"""
    return call_gemini(prompt, temperature=0.2)

def generate_structured_notes(vectordb: Chroma, topic: str) -> str:
    built = build_context(vectordb, topic)
    context = built["context"]
    prompt = f"""
Create clean, exam-ready NOTES (Markdown) from the context below.

CONTEXT:
\"\"\"
{context}
\"\"\"

FORMAT:
# Title
## Key Concepts
- ...
## Definitions
- Term: Meaning
## Examples
- ...
## Summary (5 bullets)

Only include info supported by context.
"""
    return call_gemini(prompt, temperature=0.3)

def generate_quiz_json(vectordb: Chroma, topic: str, q_count: int = 5) -> Dict[str, Any]:
    built = build_context(vectordb, topic)
    context = built["context"]
    prompt = f"""
From the context, create {q_count} MCQs. Output VALID JSON ONLY.

CONTEXT:
\"\"\"{context}\"\"\"

JSON SCHEMA:
{{
  "questions":[
    {{"question":"...", "options":["A","B","C","D"], "answer_index":0, "explanation":"..."}}
  ]
}}
- Ensure answer_index is 0..3
- Keep options concise; explanations 1-2 lines.
- Use only context-supported facts.
"""
    raw = call_gemini(prompt, temperature=0.2)
    data = try_parse_json(raw) or {"questions": []}
    return data

def quiz_markdown(quiz_json: Dict[str, Any]) -> str:
    lines = ["# MCQ Quiz", ""]
    for i, q in enumerate(quiz_json.get("questions", []), 1):
        lines.append(f"**Q{i}. {q['question']}**")
        for j, opt in enumerate(q["options"]):
            abcd = "ABCD"[j]
            lines.append(f"- {abcd}) {opt}")
        ans = "ABCD"[q["answer_index"]]
        lines.append(f"\n**Answer:** {ans}\n**Why:** {q.get('explanation','')}\n")
    return "\n".join(lines)

def generate_practice_test_md(vectordb: Chroma, topic: str) -> str:
    built = build_context(vectordb, topic)
    context = built["context"]
    prompt = f"""
Create a PRACTICE TEST from the context.

CONTEXT:
\"\"\"{context}\"\"\"

FORMAT (Markdown):
# Practice Test
## Part A: MCQ (3)
1) ...
   A) ...
   B) ...
   C) ...
   D) ...
(Answers at end)

## Part B: True/False (2)
1) Statement ...
2) Statement ...

## Part C: Short Answer (2)
1) Question ...
2) Question ...

## Answer Key
- MCQ: 1) B, 2) A, 3) D
- T/F: 1) True, 2) False
- Short: 3-4 line sample answers

Only use facts present in the context.
"""
    return call_gemini(prompt, temperature=0.25)


# =======================
# CLI Menu
# =======================
class SessionState:
    def __init__(self):
        self.subject = DEFAULT_SUBJECT
        self.vdb: Optional[Chroma] = None
        self.last_outputs: Dict[str, str] = {}  # {"notes": "...", "quiz_md":"...", "quiz_json":"...", "practice":"..."}

STATE = SessionState()

def menu():
    table = Table(title="Personal Notes Q&A Bot — Terminal")
    table.add_column("#", justify="right")
    table.add_column("Action", justify="left")
    rows = [
        ("1", "Ingest PDFs into ChromaDB"),
        ("2", "Ask a Question (RAG)"),
        ("3", "Generate Structured NOTES (Markdown)"),
        ("4", "Generate MCQ QUIZ"),
        ("5", "Generate PRACTICE TEST"),
        ("6", "Export last outputs to files"),
        ("7", "Switch Subject / Collection"),
        ("8", "Exit"),
    ]
    for r in rows:
        table.add_row(*r)
    console.print(table)

def require_vdb():
    if STATE.vdb is None:
        # try load existing subject db, else warn
        try:
            STATE.vdb = load_or_create_chroma(STATE.subject, chunks=None)
        except Exception:
            console.print(f"[yellow]No existing DB for subject '{STATE.subject}'. Ingest first (option 1).[/yellow]")
            return False
    return True

def action_ingest():
    subject = Prompt.ask("Enter subject/collection name", default=STATE.subject)
    path = Prompt.ask("Enter PDF path or folder", default="uploads")
    docs = read_pdfs_from_path(path)
    if not docs:
        return
    chunks = split_docs(docs)
    STATE.subject = subject
    STATE.vdb = load_or_create_chroma(subject, chunks=chunks)
    console.print(f"[bold green]Ingestion complete for subject:[/bold green] {subject}")

def action_ask():
    if not require_vdb():
        return
    q = Prompt.ask("Your question")
    ans = rag_answer(STATE.vdb, q)
    console.rule("[bold]Answer[/bold]")
    print(ans)
    STATE.last_outputs["answer"] = ans

def action_notes():
    if not require_vdb():
        return
    topic = Prompt.ask("Topic for notes (or 'overall')", default="overall")
    notes_md = generate_structured_notes(STATE.vdb, topic)
    console.rule("[bold]Generated NOTES[/bold]")
    print(notes_md)
    STATE.last_outputs["notes"] = notes_md

def action_quiz():
    if not require_vdb():
        return
    topic = Prompt.ask("Topic for quiz", default="overall")
    count = IntPrompt.ask("How many MCQs?", default=5)
    quiz_json = generate_quiz_json(STATE.vdb, topic, q_count=count)
    quiz_md = quiz_markdown(quiz_json)
    console.rule("[bold]MCQ QUIZ[/bold]")
    print(quiz_md)
    STATE.last_outputs["quiz_md"] = quiz_md
    STATE.last_outputs["quiz_json"] = json.dumps(quiz_json, indent=2, ensure_ascii=False)

def action_practice():
    if not require_vdb():
        return
    topic = Prompt.ask("Topic for practice test", default="overall")
    test_md = generate_practice_test_md(STATE.vdb, topic)
    console.rule("[bold]Practice Test[/bold]")
    print(test_md)
    STATE.last_outputs["practice"] = test_md

def action_export():
    if not STATE.last_outputs:
        console.print("[yellow]Nothing to export yet.[/yellow]")
        return
    out_dir = ensure_subject_dir(STATE.subject)
    stamp = now_stamp()
    for key, data in STATE.last_outputs.items():
        ext = "md" if key in ("notes", "quiz_md", "practice", "answer") else "json"
        p = out_dir / f"{stamp}_{key}.{ext}"
        p.write_text(data, encoding="utf-8")
    console.print(f"[green]Saved to:[/green] {out_dir}")

def action_switch_subject():
    subject = Prompt.ask("Enter subject/collection", default=STATE.subject)
    STATE.subject = subject
    # try to load existing
    try:
        STATE.vdb = load_or_create_chroma(subject, chunks=None)
    except Exception:
        STATE.vdb = None
        console.print(f"[yellow]No existing DB for '{subject}'. Ingest first.[/yellow]")

def main():
    console.print(f"[bold cyan]Active Subject:[/bold cyan] {STATE.subject}")
    while True:
        menu()
        choice = IntPrompt.ask("Choose option", choices=[str(i) for i in range(1,9)])
        if choice == 1:
            action_ingest()
        elif choice == 2:
            action_ask()
        elif choice == 3:
            action_notes()
        elif choice == 4:
            action_quiz()
        elif choice == 5:
            action_practice()
        elif choice == 6:
            action_export()
        elif choice == 7:
            action_switch_subject()
        elif choice == 8:
            console.print("[bold]Goodbye![/bold]")
            break

if __name__ == "__main__":
    main()