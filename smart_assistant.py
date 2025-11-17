"""
assistant.py
Single-file intelligent assistant:
- imports pdf/txt/csv (and other text files)
- detects & stores headings, qna, mcq, code
- stores memory in SQLite with embeddings (Sentence-Transformers)
- semantic search + similarity lookup
- voice input/output (speech_recognition + pyttsx3)
- learns from user corrections and teaches
- MCQ detection & solving (optional transformers LLM)
- paraphrases / beautifies answers before returning
- code beautify (autopep8)
- chart generator (matplotlib)
- CLI: import file:, ask, correction:, create chart, voice, exit
"""

import os
import re
import json
import sqlite3
import datetime
import pickle
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# File parsing
import fitz  # PyMuPDF

# Voice and TTS
import pyttsx3
import speech_recognition as sr

# Code beautify
import autopep8

# Embeddings and optional LLMs
from sentence_transformers import SentenceTransformer, util

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# learn from data base

def learn_from_csv_dataset(path: str, target_column: str = "Exam_Score"):
    df = pd.read_csv(path)
    print(f"[INFO] Loaded dataset with shape: {df.shape}")

    # Encode non-numeric columns
    label_encoders = {}
    for col in df.columns:
        if df[col].dtype == "object":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    if target_column not in df.columns:
        print(f"[ERROR] Target column '{target_column}' not found in dataset.")
        return None

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor()
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    print(f"[MODEL] Trained RandomForestRegressor. R² on test data: {score:.2f}")

    return {
        "model": model,
        "features": X.columns.tolist(),
        "label_encoders": label_encoders
    }


def predict_from_input(model_info: dict, user_data: dict):
    model = model_info["model"]
    features = model_info["features"]
    label_encoders = model_info["label_encoders"]

    # Prepare input row
    input_row = []
    for feat in features:
        val = user_data.get(feat)
        if val is None:
            raise ValueError(f"Missing feature: {feat}")
        if feat in label_encoders:
            val = label_encoders[feat].transform([val])[0]
        input_row.append(val)

    pred = model.predict([input_row])[0]
    return round(pred, 2)

# transformers pipeline optionally for MCQ/QA/paraphrase
try:
    from transformers import pipeline
    _TRANSFORMERS_AVAILABLE = True
except Exception:
    _TRANSFORMERS_AVAILABLE = False

# ----------------- Configuration -----------------
DB_PATH = "assistant_memory.db"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # embeddings
# optional heavy LLM for MCQ/QA/paraphrase (if you have it)
MCQ_MODEL_NAME = "google/flan-t5-base"
PARAPHRASE_MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"  # optional

# semantic similarity threshold
SIM_THRESHOLD = 0.60

# ----------------- Initialize models -----------------
print("Loading embedding model:", EMBED_MODEL_NAME)
embedder = SentenceTransformer(EMBED_MODEL_NAME)

qa_pipeline = None
paraphrase_pipeline = None
if _TRANSFORMERS_AVAILABLE:
    try:
        print("Initializing QA/MCQ pipeline (optional)...")
        qa_pipeline = pipeline("text2text-generation", model=MCQ_MODEL_NAME)
    except Exception as e:
        print("Could not init qa_pipeline:", e)
        qa_pipeline = None
    try:
        print("Initializing paraphrase pipeline (optional)...")
        paraphrase_pipeline = pipeline("text2text-generation", model=PARAPHRASE_MODEL_NAME)
    except Exception as e:
        print("Could not init paraphrase pipeline:", e)
        paraphrase_pipeline = None
else:
    print("transformers not available — MCQ/paraphrase features will use fallbacks.")

# ----------------- TTS & Speech -----------------
tts_engine = pyttsx3.init()
recognizer = sr.Recognizer()

def speak(text: str):
    """Speak text and print it."""
    print("Assistant:", text)
    try:
        tts_engine.say(text)
        tts_engine.runAndWait()
    except Exception as e:
        print("TTS error:", e)

def listen(timeout: int = 6, phrase_time_limit: int = 8) -> Optional[str]:
    """Listen from microphone and return text (Google SR)."""
    try:
        with sr.Microphone() as source:
            print("🎙️ Listening...")
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        try:
            text = recognizer.recognize_google(audio)
            print("You (voice):", text)
            return text
        except Exception as e:
            print("Speech -> text failed:", e)
            return None
    except Exception as e:
        print("Microphone access failed:", e)
        return None

# ----------------- SQLite storage + embeddings -----------------
def init_db(path: str = DB_PATH):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS items (
        id INTEGER PRIMARY KEY,
        subject TEXT,
        type TEXT,     -- qna / heading / code / mcq / note
        key TEXT,      -- question or heading or identifier
        content TEXT,  -- full content, answer, code, or options(json)
        meta TEXT,     -- JSON for extras (options, pages, solved answer ...)
        embedding BLOB,
        created_at TEXT
    )
    """)
    conn.commit()
    return conn

conn = init_db()

def np_to_blob(x: np.ndarray) -> bytes:
    return pickle.dumps(x.astype(np.float32), protocol=4)

def blob_to_np(b: bytes) -> np.ndarray:
    return pickle.loads(b)

def add_item(subject: str, typ: str, key: str, content: str, meta: dict = None, embedding: np.ndarray = None) -> int:
    cur = conn.cursor()
    meta_json = json.dumps(meta or {})
    emb_blob = np_to_blob(embedding) if embedding is not None else None
    created_at = datetime.datetime.utcnow().isoformat()
    cur.execute("INSERT INTO items (subject, type, key, content, meta, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (subject, typ, key, content, meta_json, emb_blob, created_at))
    conn.commit()
    return cur.lastrowid

def update_item_content(item_id: int, content: str, meta: dict = None):
    cur = conn.cursor()
    cur.execute("UPDATE items SET content = ?, meta = ? WHERE id = ?", (content, json.dumps(meta or {}), item_id))
    conn.commit()

# ----------------- Similarity search -----------------
def find_similar(query: str, top_k: int = 5, subject: Optional[str] = None, threshold: float = SIM_THRESHOLD):
    q_emb = embedder.encode(query, convert_to_tensor=True)
    cur = conn.cursor()
    if subject:
        rows = cur.execute("SELECT id, subject, type, key, content, meta, embedding FROM items WHERE subject = ?", (subject,)).fetchall()
    else:
        rows = cur.execute("SELECT id, subject, type, key, content, meta, embedding FROM items").fetchall()
    if not rows:
        return []
    ids, subs, types, keys, contents, metas, emb_blobs = zip(*rows)
    stored_embeddings = []
    stored_ids = []
    for iid, emb_blob in zip(ids, emb_blobs):
        if emb_blob is None:
            continue
        try:
            emb = blob_to_np(emb_blob)
            stored_embeddings.append(emb)
            stored_ids.append(iid)
        except Exception:
            continue
    if not stored_embeddings:
        return []
    stored_embeddings = np.vstack(stored_embeddings)
    q = np.array(q_emb.cpu())
    # If dims mismatch, re-embed stored items (fallback)
    if stored_embeddings.shape[1] != q.shape[0]:
        texts = [row[4] for row in rows]  # content
        re_embs = embedder.encode(texts, convert_to_tensor=False)
        stored_embeddings = np.vstack(re_embs)
    sims = (stored_embeddings @ q) / (np.linalg.norm(stored_embeddings, axis=1) * np.linalg.norm(q) + 1e-10)
    idxs = np.argsort(-sims)[:top_k]
    results = []
    for i in idxs:
        score = float(sims[i])
        if score < threshold:
            continue
        iid = stored_ids[i]
        row = cur.execute("SELECT id, subject, type, key, content, meta FROM items WHERE id = ?", (iid,)).fetchone()
        if row:
            results.append({"id": row[0], "subject": row[1], "type": row[2], "key": row[3], "content": row[4], "meta": json.loads(row[5]), "score": score})
    return results

# ----------------- Heuristics for detection -----------------
CODE_SIGNS = ["def ", "class ", "import ", "console.log", "#include", "public ", "function ", "{", "}", ";", "=>", "<html", "<body", "</"]

def looks_like_code(text: str) -> bool:
    score = sum(1 for s in CODE_SIGNS if s in text)
    if "```" in text or re.search(r"<pre>|</pre>", text, re.IGNORECASE):
        score += 3
    return score >= 2 or text.strip().startswith(("def ", "class ", "import "))

def looks_like_heading(chunk: str) -> bool:
    lines = [l for l in chunk.splitlines() if l.strip()]
    if not lines:
        return False
    first = lines[0].strip()
    rest = "\n".join(lines[1:]).strip()
    if len(first) <= 120 and len(rest) >= 40:
        if "?" in first:
            return False
        if re.match(r"^\d+\.", first):
            return False
        return True
    return False

MCQ_PATTERN = re.compile(r"(\d+\..*?\?)\s*(?:A\.|a\.)\s*(.*?)\s*(?:B\.|b\.)\s*(.*?)\s*(?:C\.|c\.)\s*(.*?)\s*(?:D\.|d\.)\s*(.*?)(?=(?:\n\d+\.|\Z))", re.DOTALL)

QA_PATTERNS = [
    re.compile(r"Q[:\s]\s*(.*?)\nA[:\s]\s*(.*)", re.DOTALL | re.IGNORECASE),
    re.compile(r"Question[:\s]\s*(.*?)\nAnswer[:\s]\s*(.*)", re.DOTALL | re.IGNORECASE),
]

def extract_mcqs(text: str) -> List[dict]:
    matches = MCQ_PATTERN.findall(text)
    res = []
    for m in matches:
        q = m[0].strip()
        opts = [m[1].strip(), m[2].strip(), m[3].strip(), m[4].strip()]
        res.append({"question": q, "options": opts})
    return res

def extract_qa_pairs(text: str) -> List[Tuple[str, str]]:
    out = []
    for patt in QA_PATTERNS:
        for m in patt.findall(text):
            q = m[0].strip(); a = m[1].strip()
            out.append((q, a))
    if not out:
        sentences = re.split(r"(?<=[\.\?\!])\s+", text)
        for i, s in enumerate(sentences):
            if "?" in s and len(s.strip()) < 400:
                answer = " ".join(sentences[i+1:i+4]).strip()
                if answer:
                    out.append((s.strip(), answer))
    return out

# ----------------- MCQ solving & paraphrase helpers -----------------
def solve_mcq(mcq: dict) -> str:
    """Return predicted answer (letter or text)."""
    if qa_pipeline is None:
        # heuristic: choose option with most overlap
        q = mcq["question"].lower()
        opts = mcq["options"]
        scores = [len(set(q.split()) & set(opt.lower().split())) for opt in opts]
        best = int(np.argmax(scores))
        return chr(65 + best)
    prompt = f"Question: {mcq['question']}\nOptions:\n"
    for i, o in enumerate(mcq['options']):
        prompt += f"{chr(65+i)}. {o}\n"
    prompt += "\nAnswer:"
    try:
        out = qa_pipeline(prompt, max_new_tokens=40)
        text = out[0]["generated_text"]
        m = re.search(r"\b([A-D])\b", text.upper())
        if m:
            return m.group(1)
        return text.strip()
    except Exception as e:
        print("MCQ model error:", e)
        return ""

def paraphrase(text: str, max_tokens: int = 120) -> str:
    """Paraphrase/beautify text if paraphrase pipeline available, else return original."""
    if paraphrase_pipeline is None:
        # fallback: short summarization-based rephrasing using embedder? simple fallback:
        return text
    try:
        prompt = f"paraphrase: {text}"
        out = paraphrase_pipeline(prompt, max_new_tokens=max_tokens, num_return_sequences=1)
        return out[0]["generated_text"]
    except Exception as e:
        print("Paraphrase error:", e)
        return text

# ----------------- Learning from chunks -----------------
def learn_from_chunk(chunk: str, subject: str = "general", store_mode: str = "auto"):
    chunk = chunk.strip()
    if not chunk or len(chunk) < 30:
        return False
    # MCQs
    if re.match(r"^\d+\.", chunk) or extract_mcqs(chunk):
        mcqs = extract_mcqs(chunk)
        if mcqs and store_mode in ("auto", "mcq"):
            for mcq in mcqs:
                ans = solve_mcq(mcq)
                meta = {"options": mcq["options"], "solved": ans}
                emb = embedder.encode(mcq["question"], convert_to_tensor=False)
                add_item(subject, "mcq", mcq["question"], json.dumps({"options": mcq["options"]}), meta=meta, embedding=emb)
            return True
        else:
            return False if store_mode in ("qna","heading","code") else True

    # Code
    if looks_like_code(chunk) and store_mode in ("auto", "code"):
        try:
            beaut = autopep8.fix_code(chunk)
        except Exception:
            beaut = chunk
        emb = embedder.encode("code:"+chunk[:200], convert_to_tensor=False)
        add_item(subject, "code", chunk[:200], beaut, meta={"source":"file"}, embedding=emb)
        return True

    # Heading
    if looks_like_heading(chunk) and store_mode in ("auto", "heading"):
        lines = [l for l in chunk.splitlines() if l.strip()]
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        emb = embedder.encode(heading, convert_to_tensor=False)
        add_item(subject, "heading", heading, paraphrase(body), meta={"source":"file"}, embedding=emb)
        return True

    # Q&A
    qa_pairs = extract_qa_pairs(chunk)
    if qa_pairs and store_mode in ("auto", "qna"):
        for q,a in qa_pairs:
            emb = embedder.encode(q, convert_to_tensor=False)
            add_item(subject, "qna", q, paraphrase(a), meta={"source":"file"}, embedding=emb)
        return True

    # If user demanded a specific store mode and chunk doesn't match -> skip
    if store_mode in ("heading", "qna", "code", "mcq"):
        return False

    # Auto fallback: if chunk contains a "?" -> treat as Q/A
    if store_mode == "auto":
        if "?" in chunk and len(chunk) < 2000:
            idx = chunk.find("?")
            q = chunk[:idx+1].strip()
            a = chunk[idx+1:].strip()
            if a:
                emb = embedder.encode(q, convert_to_tensor=False)
                add_item(subject, "qna", q, paraphrase(a), meta={"source":"file","auto":True}, embedding=emb)
                return True
        # fallback store as note (qna with key first 120 chars)
        key = chunk[:120].strip()
        emb = embedder.encode(key, convert_to_tensor=False)
        add_item(subject, "note", key, paraphrase(chunk), meta={"source":"file","auto_fallback":True}, embedding=emb)
        return True

    return False

# ----------------- File import -----------------
def read_pdf_pages(path: str) -> List[Tuple[int, str]]:
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        pages.append((i+1, txt))
    doc.close()
    return pages

def import_file(path: str, subject: str = "general", store_as: str = "auto"):
    """
    store_as: auto | qna | heading | code | mcq
    If store_as is specified, assistant will only save matching chunks; others skipped.
    """
    subject = subject.lower().replace("/", "_")
    if not os.path.exists(path):
        print("File not found:", path); return
    ext = path.lower().split(".")[-1]
    saved = 0; skipped = 0
    raw = ""
    if ext == "pdf":
        pages = read_pdf_pages(path)
        # join pages with markers to preserve cross-page answers
        raw = "\n\n".join([f"---PAGE:{pnum}---\n{txt}" for pnum, txt in pages])
    elif ext in ("txt","md"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    elif ext == "csv":
        df = pd.read_csv(path, dtype=str).fillna("")
        if df.shape[1] == 2 and store_as in ("auto","qna"):
            cols = df.columns.tolist()
            for _, row in df.iterrows():
                q = str(row[cols[0]]).strip()
                a = str(row[cols[1]]).strip()
                emb = embedder.encode(q, convert_to_tensor=False)
                add_item(subject, "qna", q, paraphrase(a), meta={"source":path,"row":True}, embedding=emb)
                saved += 1
            print(f"Imported CSV as QnA: {saved} rows.")
            return
        else:
            # flatten rows
            raw = "\n\n".join(df.astype(str).apply(lambda r: " | ".join(r.values.tolist()), axis=1).tolist())
    else:
        # fallback: try to read as text
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

    # chunk by double newlines (paragraph-like)
    chunks = [c.strip() for c in re.split(r"\n\s*\n+", raw) if c.strip()]
    for chunk in chunks:
        ok = learn_from_chunk(chunk, subject=subject, store_mode=store_as)
        if ok:
            saved += 1
        else:
            skipped += 1
    print(f"Import complete. Saved {saved} chunks. Skipped {skipped} chunks.")

# ----------------- Answer formatting -----------------
def format_answer(item: dict) -> str:
    typ = item.get("type")
    if typ == "qna":
        return item.get("content","")
    if typ == "heading":
        return f"{item.get('key')}\n\n{item.get('content')}"
    if typ == "code":
        return f"Code (stored):\n{item.get('content')}"
    if typ == "mcq":
        meta = item.get("meta",{})
        opts = json.loads(item.get("content","{}")).get("options",[])
        txt = item.get("key","") + "\n"
        for i,o in enumerate(opts):
            txt += f"{chr(65+i)}. {o}\n"
        solved = meta.get("solved")
        if solved:
            txt += f"\nPredicted: {solved}"
        return txt
    if typ == "note":
        return item.get("content","")
    return item.get("content","")

# ----------------- Query & teach -----------------
def answer_query(query: str, subject: Optional[str] = None, speak_answer: bool = True):
    # try semantic search
    res = find_similar(query, top_k=6, subject=subject)
    if res:
        # choose highest scoring and format
        best = res[0]
        ans_text = format_answer(best)
        # paraphrase/beautify before returning
        ans_text = paraphrase(ans_text) if ans_text else ans_text
        if speak_answer:
            speak(ans_text)
        return best, ans_text
    # nothing found
    speak("I don't know the answer. Please teach me or use 'correction: question | answer'.")
    return None, None

def teach_correction(original_query: str, corrected_answer: str, subject: str = "general", replace: bool = False):
    # if replace, update closest item
    if replace:
        matches = find_similar(original_query, top_k=3, subject=subject, threshold=0.0)
        if matches:
            item = matches[0]
            update_item_content(item['id'], paraphrase(corrected_answer), meta={"corrected": True, "corrected_at": datetime.datetime.utcnow().isoformat()})
            print("Replaced item with corrected answer.")
            return
    emb = embedder.encode(original_query, convert_to_tensor=False)
    add_item(subject, "qna", original_query, paraphrase(corrected_answer), meta={"user_taught": True}, embedding=emb)
    print("Learned new QnA.")

# ----------------- Chart helper -----------------
def create_chart_interactive():
    print("Enter label,value pairs. Type 'done' to finish.")
    data = []
    while True:
        line = input("> ").strip()
        if not line:
            continue
        if line.lower() == "done":
            break
        parts = line.split(",")
        if len(parts) != 2:
            print("Enter exactly: label,value")
            continue
        label = parts[0].strip(); 
        try:
            value = float(parts[1].strip())
        except:
            print("Value must be numeric.")
            continue
        data.append((label, value))
    if not data:
        print("No data.")
        return
    df = pd.DataFrame(data, columns=["label","value"])
    typ = input("Chart type (bar/pie/line): ").strip().lower()
    if typ == "bar":
        df.plot(kind="bar", x="label", y="value", legend=False)
    elif typ == "pie":
        df.set_index("label")["value"].plot(kind="pie", autopct="%1.1f%%")
    elif typ == "line":
        df.plot(kind="line", x="label", y="value", marker="o", legend=False)
    else:
        print("Unknown chart type.")
        return
    plt.tight_layout()
    plt.show()

# ----------------- Small utilities -----------------
LANGUAGES = ["python", "html", "javascript", "java", "css", "nodejs"]
CODING_KEYWORDS = ["code","coding","program","programming","develop","script","syntax","write","function","loop","variable","compile"] + LANGUAGES
CHART_KEYWORDS = ["chart","graph","plot","visualize","diagram","relation"]

def is_coding_related(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in CODING_KEYWORDS)

def is_chart_related(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in CHART_KEYWORDS)

def ask_user_multiline(prompt: str = "Enter (type 'done' on a line by itself):"):
    print(prompt)
    lines = []
    while True:
        line = input()
        if line.strip().lower() == "done":
            break
        lines.append(line)
    return "\n".join(lines)

# ----------------- CLI / Voice Loop -----------------
def cli_loop():
    print("🤖 Assistant ready. Commands:")
    print(" import file: <path> <subject> [as:<mode>]    (mode: auto,qna,heading,code,mcq)")
    print(" ask <question>                               (or just type a question)")
    print(" correction: <orig question> | <correct answer> [| replace]")
    print(" create chart                                  (interactive chart)")
    print(" voice                                         (enter voice mode)")
    print(" exit                                          (quit)\n")

    while True:
        cmd = input("You: ").strip()
        if not cmd:
            continue
        if cmd.lower() in ("exit","quit"):
            print("Goodbye."); break

        # import file:
        if cmd.lower().startswith("import file:"):
            try:
                _, rest = cmd.split(":",1)
                parts = rest.strip().split()
                path = parts[0]
                subject = parts[1] if len(parts) > 1 and not parts[1].startswith("as:") else "general"
                store_as = "auto"
                for p in parts[1:]:
                    if p.startswith("as:"):
                        store_as = p.split("as:")[1]
                import_file(path, subject=subject, store_as=store_as)
            except Exception as e:
                print("Import error:", e)
            continue

        # create chart
        if cmd.lower() == "create chart":
            create_chart_interactive()
            continue

        # voice mode
        if cmd.lower() == "voice":
            voice_mode()
            continue

        # correction
        if cmd.lower().startswith("correction:"):
            try:
                payload = cmd[len("correction:"):].strip()
                replace = False
                if "| replace" in payload.lower():
                    payload = payload.replace("| replace","")
                    replace = True
                if "|" in payload:
                    orig, corr = payload.split("|",1)
                    teach_correction(orig.strip(), corr.strip(), subject="general", replace=replace)
                else:
                    print("Format: correction: <original question> | <correct answer> [| replace]")
            except Exception as e:
                print("Correction error:", e)
            continue

        # ask command
        if cmd.lower().startswith("ask "):
            q = cmd[4:].strip()
            item, ans = answer_query(q, subject=None, speak_answer=True)
            continue

        # general typed input
        # If coding related -> ask language subject
        if is_coding_related(cmd):
            # detect language
            lang = None
            for l in LANGUAGES:
                if l in cmd.lower():
                    lang = l
                    break
            if not lang:
                lang = input("Which language (python/html/javascript/java/css/nodejs)? ").strip().lower()
            ans_item, ans_text = answer_query(cmd, subject=lang, speak_answer=False)
            if ans_text:
                speak(ans_text)
            else:
                speak("I don't know. Please teach me; enter the answer (type 'done' on a line).")
                user_ans = ask_user_multiline()
                add_emb = embedder.encode(cmd, convert_to_tensor=False)
                add_item(lang, "qna", cmd, paraphrase(user_ans), meta={"user_taught": True}, embedding=add_emb)
                speak("Learned and saved.")
            continue

        # chart related
        if is_chart_related(cmd):
            create_chart_interactive()
            continue

        # default: general question lookup across common subjects
        subjects = ["general","physics","math","history","biology"]
        found = False
        for subj in subjects:
            item, ans = answer_query(cmd, subject=subj, speak_answer=False)
            if ans:
                speak(ans)
                found = True
                break
        if found:
            continue
        # nothing found => teach
        speak("I don't know the answer. Please provide the answer now (multiline supported).")
        user_ans = ask_user_multiline()
        subj = input("Which subject should I save this under? (default: general) ").strip().lower() or "general"
        emb = embedder.encode(cmd, convert_to_tensor=False)
        add_item(subj, "qna", cmd, paraphrase(user_ans), meta={"user_taught": True}, embedding=emb)
        speak("Thank you — I learned that.")

def voice_mode():
    speak("Voice mode started. Say 'stop' to exit.")
    while True:
        txt = listen()
        if txt is None:
            speak("I didn't catch that. Say 'stop' to exit voice mode or try again.")
            continue
        if txt.lower() in ("stop","exit","quit"):
            speak("Exiting voice mode.")
            break
        # handle simple voice commands
        if txt.lower().startswith("import file"):
            # expected format spoken: "import file filename subject as mode"
            # we keep this minimal for voice; suggest using CLI for exact control
            speak("Please use the typed import command for precise file imports. Voice import not supported reliably.")
            continue
        # if chart asked
        if is_chart_related(txt):
            speak("Opening chart creator in CLI. Please type the values there.")
            create_chart_interactive()
            continue
        # answer or learn
        item, ans = answer_query(txt, subject=None, speak_answer=True)
        if ans:
            continue
        else:
            speak("I don't know. Please say the answer after the beep and then say 'done' line to finish.")
            user_ans = ask_user_multiline("Speak the answer (type done when finished):")
            subj = "general"
            emb = embedder.encode(txt, convert_to_tensor=False)
            add_item(subj, "qna", txt, paraphrase(user_ans), meta={"user_taught": True}, embedding=emb)
            speak("Thanks — I learned that.")

# ----------------- Entry point -----------------
if __name__ == "__main__":
    cli_loop()
 