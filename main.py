import json
import os
import fitz
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from supabase import create_client
from transformers import pipeline
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import requests
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


load_dotenv()

# ENV VARS
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
OLLAMA_API_URL = os.environ.get("OLLAMA_API_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
SIM_THRESHOLD = float(os.environ.get("SIM_THRESHOLD", 0.65))
ENTAILMENT_THRESHOLD = float(os.environ.get("ENTAILMENT_THRESHOLD", 0.75))
TOP_EVIDENCE_TO_CHECK = int(os.environ.get("TOP_EVIDENCE_TO_CHECK", 5))

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

app = FastAPI()

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"message": exc.detail})

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"message": "Validation Error", "details": exc.errors()},
    )

# ---- Add/initialize verifier models (global) ----
# NLI model - can be heavy; use GPU if available
nli = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small", return_all_scores=True)


def extract_chunks(pdf_bytes: bytes, chunk_size: int = 300, overlap: int = 50):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        words = text.split()
        i = 0
        chunk_index = 0
        while i < len(words):
            chunk = " ".join(words[i:i+chunk_size]).strip()
            if chunk:
                chunks.append({
                    "page": page_num,
                    "chunk_index": chunk_index,
                    "text": chunk
                })
                chunk_index += 1
            i += (chunk_size - overlap)
    logging.info(f"Extracted {len(chunks)} chunks from PDF")
    return chunks


def call_ollama(prompt: str) -> str:
    logging.info("Calling Ollama API...")
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
    }

    with requests.post(OLLAMA_API_URL, json=payload, stream=True) as resp:
        resp.raise_for_status()
        output_text = ""
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            # For /api/chat, response is in message.content
            if "message" in data and "content" in data["message"]:
                output_text += data["message"]["content"]
            if data.get("done"):
                break
        return output_text.strip()

# ---------- Helper: call Ollama for claim extraction ----------
def extract_claims_with_ollama(answer_text: str) -> List[str]:
    """
    Ask Ollama to list the distinct factual claims present in `answer_text`.
    Returns a list of short claim sentences.
    """
    extraction_prompt = f"""
You are an assistant that lists only the distinct factual claims made in the provided answer.
Return a JSON array of strings. Do NOT add extra commentary.

Answer to analyze:
\"\"\"
{answer_text}
\"\"\"

List the distinct fact-like claims as short sentences, as a JSON array.
"""
    raw = call_ollama(extraction_prompt)
    # Ollama might output JSON or plain text array. Try to parse JSON; fallback to simple heuristics.
    try:
        claims = json.loads(raw)
        if isinstance(claims, list):
            return [c.strip() for c in claims if isinstance(c, str) and c.strip()]
    except Exception:
        # fallback: split by line-breaks and bullets
        lines = [ln.strip("-* \t") for ln in raw.splitlines() if ln.strip()]
        if lines:
            return lines
    # ultimate fallback: treat whole text as one claim
    return [answer_text.strip()]


def insert_embeddings(chunks, embeddings, source_name):
    records = []
    for i, c in enumerate(chunks):
        records.append({
            "source": source_name,
            "page": c["page"],
            "chunk_index": c["chunk_index"],
            "text_snippet": c["text"],
            "embedding": embeddings[i].tolist(),
        })
    if records:
        supabase.table("pdf_embeddings").insert(records).execute()
        logging.info(f"Inserted {len(records)} embeddings for source: {source_name}")
    else:
        logging.warning(f"No valid text chunks to insert for {source_name}")
        print(f"No valid text chunks to insert for {source_name}")

# ---------- Helper: compute cosine similarity between two vectors ----------
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ---------- Search ----------
# Given an embedding vector, find the top match_count most similar rows in the pdf_embeddings table based on cosine-like distance, and return them
def search_supabase(query_embedding, top_k=5):
    logging.info(f"Searching Supabase for top {top_k} matches...")
    """
    Uses Supabase pgvector search:
    SELECT * FROM pdf_embeddings ORDER BY embedding <-> query_embedding LIMIT k;
    """
    # Use Supabase RPC (SQL) query
    # Supabase Python SDK doesn't have direct vector operator, so we call RPC or rest endpoint
    resp = supabase.rpc(
        "match_pdf_embeddings",  # you’ll define this function below in SQL
        {"query_embedding": query_embedding.tolist(), "match_count": top_k}
    ).execute()
    return resp.data

# ---------- Helper: verify a single claim against retrieved chunks ----------
def verify_claim(claim: str, claim_emb: np.ndarray, candidates: List[Dict[str, Any]]):
    """
    candidates: list of match rows returned by search_supabase (each should include text_snippet and embedding if available)
    We'll:
      1) compute sim between claim and each candidate (or embed candidate on the fly)
      2) pick top candidates above SIM_THRESHOLD
      3) run NLI (premise=candidate_text, hypothesis=claim) and pick best label/score
    Returns a dict with verdict, best_score, best_label, evidence (top items).
    """
    # compute candidate embeddings if not returned by Supabase
    candidate_scores = []
    for c in candidates:
        # Try to use a stored embedding from the DB row:
        if "embedding" in c and c["embedding"]:
            cand_emb = np.array(c["embedding"], dtype=np.float32)
        else:
            # compute on the fly (costly) — use embedder
            cand_emb = embedder.encode([c["text_snippet"]], convert_to_numpy=True)[0]
        sim = cosine_sim(claim_emb, cand_emb)
        candidate_scores.append((sim, c, cand_emb))

    # sort by sim
    candidate_scores.sort(key=lambda x: x[0], reverse=True)

    checked = []
    best = {"support": False, "best_score": 0.0, "best_label": None, "evidence": None, "details": []}
    for sim, c, c_emb in candidate_scores[:TOP_EVIDENCE_TO_CHECK]:
        checked.append({"sim": sim, "text": c["text_snippet"], "meta": {k: c.get(k) for k in ("page", "chunk_index", "source")}})

        # if similarity is extremely low we still may skip NLI (speeds things up)
        if sim < 0.15:
            # too dissimilar — skip
            checked[-1]["nli"] = {"skipped": True}
            continue

        # run NLI: premise = candidate_text, hypothesis = claim
        # pipeline returns list of scores for labels; normalize to map
        try:
            nli_res = nli([(c["text_snippet"], claim)])
            # nli_res is a list of label-score dicts
            # convert to mapping; note label strings may be 'ENTAILMENT','NEUTRAL','CONTRADICTION'
            label_scores = {d["label"].upper(): d["score"] for d in nli_res[0]}
        except Exception as e:
            label_scores = {}
            checked[-1]["nli_error"] = str(e)
            continue

        entail_score = label_scores.get("ENTAILMENT", label_scores.get("entailment", 0.0))
        contrad_score = label_scores.get("CONTRADICTION", label_scores.get("contradiction", 0.0))
        neutral_score = label_scores.get("NEUTRAL", label_scores.get("neutral", 0.0))

        checked[-1]["nli"] = {"entailment": float(entail_score), "contradiction": float(contrad_score), "neutral": float(neutral_score)}

        # pick best evidence
        if entail_score > best["best_score"]:
            best.update({
                "best_score": float(entail_score),
                "best_label": "ENTAILMENT",
                "evidence": {"text_snippet": c["text_snippet"], "meta": {k: c.get(k) for k in ("page", "chunk_index", "source")}, "sim": float(sim)},
                "support": entail_score >= ENTAILMENT_THRESHOLD
            })

        # also track if contradiction is high (could mark as contradicted)
        if contrad_score > best.get("contrad_score", 0.0):
            best["contrad_score"] = float(contrad_score)
            if contrad_score >= ENTAILMENT_THRESHOLD and contrad_score > entail_score:
                best.update({"best_label": "CONTRADICTION", "support": False, "evidence": {"text_snippet": c["text_snippet"], "meta": {k: c.get(k) for k in ("page", "chunk_index", "source")}, "sim": float(sim)}})

    best["checked"] = checked
    return best
# ---------- API Routes ----------
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    logging.info(f"Received upload request for file: {file.filename}")
    pdf_bytes = await file.read()
    chunks = extract_chunks(pdf_bytes)
    texts = [c["text"] for c in chunks]
    embeds = embedder.encode(texts, convert_to_numpy=True)
    insert_embeddings(chunks, embeds, file.filename)
    return {"inserted": len(chunks), "source": file.filename}

# ---------- Modify /query route to perform RAGTruth verification ----------
@app.post("/query")
async def query(q: str = Form(...)):
    logging.info(f"Received query: {q}")
    # 1) retrieve top matches
    q_emb = embedder.encode([q], convert_to_numpy=True)[0]
    matches = search_supabase(q_emb, top_k=8)  # retrieve more for verification

    if not matches:
        logging.warning(f"No relevant documents found for query: {q}")
        return {"answer": "No relevant documents found."}

    # 2) build context and ask Ollama for an initial answer (same as you did)
    context = "\n\n".join([m["text_snippet"] for m in matches])
    prompt = f"""Use the context below to answer the question concisely and directly. If the context does not contain the answer, state that there is not enough information.

Context:
{context}

Question: {q}

Answer clearly and concisely, and when you refer to facts try to be precise.
"""
    raw_answer = call_ollama(prompt)

    # 3) extract claims from raw_answer (via Ollama extraction prompt)
    claims = extract_claims_with_ollama(raw_answer)

    # 4) verify each claim
    claim_verifications = []
    for claim in claims:
        # embed claim
        claim_emb = embedder.encode([claim], convert_to_numpy=True)[0]
        verification = verify_claim(claim, claim_emb, matches)
        claim_verifications.append({
            "claim": claim,
            "verdict": "SUPPORTED" if verification["support"] else ("CONTRADICTED" if verification.get("best_label") == "CONTRADICTION" else "NOT_ENOUGH_EVIDENCE"),
            "evidence": verification.get("evidence"),
            "details": verification.get("checked", []),
            "score": verification.get("best_score", 0.0)
        })

    # 5) Compose final answer: keep supported claims; for unsupported mark with caution; you can optionally ask Ollama to rewrite the answer only using supported claims.
    supported_claims = [c for c in claim_verifications if c["verdict"] == "SUPPORTED"]
    unsupported_claims = [c for c in claim_verifications if c["verdict"] != "SUPPORTED"]

    # Optionally ask Ollama to rewrite the answer using only supported claims (recommended)
    supported_text = "\n".join([f"- {c['claim']} (source: {c['evidence']['meta'] if c['evidence'] else 'none'})" for c in supported_claims])
    rewrite_prompt = f"""
Below are supported claims (verified) and unsupported claims from a previous draft answer.

Supported claims:
{supported_text}

Unsupported claims:
{json.dumps([c['claim'] for c in unsupported_claims], ensure_ascii=False, indent=2)}

Strictly provide a concise final answer to the user using ONLY the supported claims. DO NOT include any introductory phrases like "Here is the revised answer:". For unsupported claims, state that there's insufficient evidence and do NOT assert them as facts. Start directly with the answer, using bullet points if multiple claims are applicable, otherwise provide a direct statement.
"""
    final_answer = call_ollama(rewrite_prompt)

    # return structured response
    return {
        "raw_answer": raw_answer,
        "final_answer": final_answer,
        "claims": claim_verifications,
        "sources": matches
    }

@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse('index.html')

