"""
RareDx V4 — ML Pipeline
========================
4-stage Deep RAG: BM25 → FAISS → RRF → Cross-Encoder
SVM + SHAP + Disease Classifier + Drug Check + Claude AI
"""

import os, re, json, pickle, warnings, traceback
import urllib.request
import requests
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize as sk_normalize
import shap

# ── CONFIG (overridden by app.py) ────────────────────────────
# 🔑 PASTE YOUR GROQ API KEY HERE ↓
GROQ_API_KEY = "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"   # ← Replace this with your actual Groq API key
DATA_DIR          = os.environ.get("DATA_DIR", ".")
MODEL_PATH        = os.path.join(DATA_DIR, "svm_model.pkl")
VECTORIZER_PATH   = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
MULTI_MODEL_PATH  = os.path.join(DATA_DIR, "svm_multi_model.pkl")
FAISS_INDEX_PATH  = os.path.join(DATA_DIR, "faiss_index.bin")
FAISS_META_PATH   = os.path.join(DATA_DIR, "faiss_meta.pkl")
BM25_PATH         = os.path.join(DATA_DIR, "bm25_index.pkl")
DATA_PATH         = os.path.join(DATA_DIR, "rare_disease_dataset_v4.csv")
EMBED_MODEL       = "sentence-transformers/all-MiniLM-L6-v2"


# ════════════════════════════════════════════════════════════════
# 1. TEXT CLEANING
# ════════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ════════════════════════════════════════════════════════════════
# 2. LOAD DATA
# ════════════════════════════════════════════════════════════════
def load_data(csv_path: str) -> pd.DataFrame:
    for p in [csv_path,
              "rare_disease_dataset_v4.csv",
              "rare_disease_dataset_v3.csv"]:
        if os.path.exists(p):
            df = pd.read_csv(p, low_memory=False)
            print(f"      Loaded: {p} ({len(df):,} rows)")
            break
    else:
        raise FileNotFoundError(
            f"Dataset not found. Run data collection first. Looked for: {csv_path}"
        )

    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str).str.len() > 30]

    if "label" in df.columns:
        if df["label"].dtype == object:
            mapping = {"rare":1,"common":0,"rare disease":1,
                       "common disease":0,"1":1,"0":0}
            df["label"] = df["label"].astype(str).str.lower().map(mapping)
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    else:
        raise ValueError("Dataset must have a 'label' column.")

    df["clean_text"] = df["text"].apply(clean_text)
    for col in ["pubmed_id","disease","source","year"]:
        if col not in df.columns: df[col] = ""
        else: df[col] = df[col].fillna("")
    if "content_type" not in df.columns:
        df["content_type"] = "case_report"
    else:
        df["content_type"] = df["content_type"].fillna("case_report")
    return df


# ════════════════════════════════════════════════════════════════
# 3. TRAIN BINARY SVM
# ════════════════════════════════════════════════════════════════
def train_model(df: pd.DataFrame):
    train_df = df[df["content_type"] == "case_report"].copy()
    if len(train_df) < 100:
        train_df = df.copy()
    if train_df["label"].nunique() < 2:
        raise ValueError("Need both rare(1) and common(0) samples.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        train_df["clean_text"], train_df["label"],
        test_size=0.2, random_state=42, stratify=train_df["label"]
    )
    vec = TfidfVectorizer(max_features=5000, sublinear_tf=True,
                          ngram_range=(1,2), min_df=2)
    X_train = vec.fit_transform(X_tr)
    X_test  = vec.transform(X_te)
    clf = LinearSVC(C=2.0, max_iter=3000, dual=True)
    clf.fit(X_train, y_tr)

    preds = clf.predict(X_test)
    acc   = round(accuracy_score(y_te, preds), 4)
    f1    = round(f1_score(y_te, preds, zero_division=0), 4)
    try:
        auc = round(roc_auc_score(y_te, clf.decision_function(X_test)), 4)
    except Exception:
        auc = None
    print(f"      SVM → Acc:{acc} | F1:{f1} | AUC:{auc}")
    return vec, clf, X_train, X_test, y_tr, y_te


# ════════════════════════════════════════════════════════════════
# 4. MULTI-LABEL DISEASE CLASSIFIER
# ════════════════════════════════════════════════════════════════
def train_multi_classifier(df: pd.DataFrame, vec):
    rare_df = df[
        (df["label"] == 1) &
        (df["content_type"] == "case_report") &
        (df["disease"].astype(str).str.strip() != "")
    ].copy()
    counts  = rare_df["disease"].value_counts()
    valid   = counts[counts >= 3].index.tolist()
    rare_df = rare_df[rare_df["disease"].isin(valid)]
    if len(rare_df) < 20 or len(valid) < 2:
        print("      Multi-clf: not enough data — skipped")
        return None, []
    X  = vec.transform(rare_df["clean_text"])
    y  = rare_df["disease"].values
    cv = max(2, min(3, int(rare_df["disease"].value_counts().min())))
    try:
        clf = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=2000, dual=True),
            cv=cv, method="sigmoid"
        )
        clf.fit(X, y)
        print(f"      Multi-clf → {len(valid)} disease classes")
        return clf, clf.classes_.tolist()
    except Exception as e:
        print(f"      Multi-clf failed: {e}")
        return None, []


# ════════════════════════════════════════════════════════════════
# 5. SAVE / LOAD / CHECK ARTIFACTS
# ════════════════════════════════════════════════════════════════
def save_artifacts(clf, vec, multi_clf, faiss_index, faiss_meta, bm25):
    import faiss as fl
    with open(MODEL_PATH, "wb") as f:      pickle.dump(clf, f)
    with open(VECTORIZER_PATH, "wb") as f: pickle.dump(vec, f)
    if multi_clf is not None:
        with open(MULTI_MODEL_PATH, "wb") as f: pickle.dump(multi_clf, f)
    fl.write_index(faiss_index, FAISS_INDEX_PATH)
    with open(FAISS_META_PATH, "wb") as f: pickle.dump(faiss_meta, f)
    with open(BM25_PATH, "wb") as f:       pickle.dump(bm25, f)
    print("      All artifacts saved.")


def load_artifacts():
    import faiss as fl
    with open(MODEL_PATH, "rb") as f:      clf = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f: vec = pickle.load(f)
    multi_clf = None
    if os.path.exists(MULTI_MODEL_PATH):
        try:
            with open(MULTI_MODEL_PATH, "rb") as f:
                multi_clf = pickle.load(f)
        except Exception:
            pass
    faiss_index = fl.read_index(FAISS_INDEX_PATH)
    with open(FAISS_META_PATH, "rb") as f: faiss_meta = pickle.load(f)
    with open(BM25_PATH, "rb") as f:       bm25 = pickle.load(f)
    return clf, vec, multi_clf, faiss_index, faiss_meta, bm25


def artifacts_exist() -> bool:
    return all(os.path.exists(p) for p in [
        MODEL_PATH, VECTORIZER_PATH,
        FAISS_INDEX_PATH, FAISS_META_PATH, BM25_PATH
    ])


# ════════════════════════════════════════════════════════════════
# 6. SHAP
# ════════════════════════════════════════════════════════════════
def build_shap_explainer(clf, X_train_dense: np.ndarray):
    try:
        return shap.LinearExplainer(clf, X_train_dense,
                                    feature_perturbation="interventional")
    except Exception as e:
        print(f"      SHAP build warning: {e}")
        return None


def explain_with_shap(text, clf, vec, explainer, top_k=10):
    if explainer is None: return []
    try:
        clean  = clean_text(text)
        vec_sp = vec.transform([clean])
        dense  = vec_sp.toarray()
        sv     = explainer.shap_values(dense)
        if isinstance(sv, list): sv = sv[0]
        sv     = np.array(sv).flatten()
        names  = vec.get_feature_names_out()
        pidx   = np.where(dense[0] > 0)[0]
        if len(pidx) == 0: return []
        tidx   = pidx[np.argsort(np.abs(sv[pidx]))[::-1]][:top_k]
        return [{"word": str(names[i]),
                 "contribution": round(float(sv[i]), 4),
                 "direction": "Rare" if sv[i] > 0 else "Common"}
                for i in tidx]
    except Exception as e:
        print(f"      SHAP explain error: {e}")
        return []


# ════════════════════════════════════════════════════════════════
# 7. EMBEDDER
# ════════════════════════════════════════════════════════════════
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBED_MODEL)
        print(f"      Embedder loaded: {EMBED_MODEL}")
        return model
    except ImportError:
        raise RuntimeError("pip install sentence-transformers")
    except Exception as e:
        raise RuntimeError(f"Embedder load failed: {e}")


# ════════════════════════════════════════════════════════════════
# 8. BM25
# ════════════════════════════════════════════════════════════════
def build_bm25_index(df: pd.DataFrame):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise RuntimeError("pip install rank-bm25")
    print(f"      Building BM25 on {len(df):,} records...")
    corpus = [clean_text(str(t)).split() for t in df["clean_text"].tolist()]
    corpus = [doc if doc else ["empty"] for doc in corpus]
    bm25   = BM25Okapi(corpus, k1=1.5, b=0.75)
    print("      BM25 ready.")
    return bm25


# ════════════════════════════════════════════════════════════════
# 9. FAISS
# ════════════════════════════════════════════════════════════════
def build_faiss_index(df: pd.DataFrame, embedder):
    try:
        import faiss as fl
    except ImportError:
        raise RuntimeError("pip install faiss-cpu")
    print(f"      Encoding {len(df):,} records...")
    texts = df["clean_text"].astype(str).tolist()
    vecs  = embedder.encode(texts, batch_size=64, show_progress_bar=True,
                            normalize_embeddings=True, convert_to_numpy=True)
    vecs  = sk_normalize(np.array(vecs, dtype=np.float32))
    dim   = vecs.shape[1]
    index = fl.IndexFlatIP(dim)
    index.add(vecs)
    meta  = df[["text","label","disease","pubmed_id",
                "source","content_type","year"]].to_dict("records")
    print(f"      FAISS: {index.ntotal:,} vectors, dim={dim}")
    return index, meta


# ════════════════════════════════════════════════════════════════
# 10. DEEP RAG — 4-STAGE RETRIEVAL
# ════════════════════════════════════════════════════════════════
def _bm25_retrieve(query, bm25, n=100):
    tokens = clean_text(query).split()
    if not tokens: return []
    try:
        scores  = bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:n]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]
    except Exception:
        return []


def _faiss_retrieve(query, embedder, faiss_index, n=100):
    try:
        vec = embedder.encode([clean_text(query)], normalize_embeddings=True,
                              convert_to_numpy=True)
        vec = sk_normalize(np.array(vec, dtype=np.float32))
        scores, indices = faiss_index.search(vec, n)
        return [(int(i), float(s)) for i, s in zip(indices[0], scores[0])
                if i >= 0 and s > 0]
    except Exception:
        return []


def _rrf(ranked_lists, k=60, top_n=20):
    fused = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_n]


def _cross_rerank(query, candidates, faiss_meta, reranker, top_n=5):
    if reranker is None or not candidates:
        return candidates[:top_n]
    pairs, valid = [], []
    for doc_id, rrf_score in candidates:
        if 0 <= doc_id < len(faiss_meta):
            pairs.append([query, str(faiss_meta[doc_id].get("text",""))[:512]])
            valid.append((doc_id, rrf_score))
    if not pairs: return candidates[:top_n]
    try:
        scores = reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(valid, scores), key=lambda x: x[1], reverse=True)
        return [vc for vc, _ in ranked[:top_n]]
    except Exception:
        return valid[:top_n]


def _highlight_sentences(query, record_text, top_k=3):
    sentences = [s.strip() for s in re.split(r"[.!?]", str(record_text))
                 if len(s.strip()) > 25]
    if not sentences: return []
    try:
        mv   = TfidfVectorizer(max_features=300, ngram_range=(1,2))
        all_ = mv.fit_transform([clean_text(t) for t in [query]+sentences])
        sims = cosine_similarity(all_[0], all_[1:])[0]
        tidx = sims.argsort()[::-1][:top_k]
        return [{"sentence": sentences[i][:200],
                 "score": round(float(sims[i])*100, 1)}
                for i in tidx if sims[i] > 0.04]
    except Exception:
        return []


def deep_rag_retrieve(query, bm25, embedder, faiss_index,
                      faiss_meta, reranker, top_k=5):
    bm25_res  = _bm25_retrieve(query, bm25, n=100)
    faiss_res = _faiss_retrieve(query, embedder, faiss_index, n=100)
    fused     = _rrf([bm25_res, faiss_res], k=60, top_n=20)
    final     = _cross_rerank(query, fused, faiss_meta, reranker, top_n=top_k)
    results   = []
    pt        = set(clean_text(query).split())
    for doc_id, rrf_score in final:
        if not (0 <= doc_id < len(faiss_meta)): continue
        m       = faiss_meta[doc_id]
        rt      = set(clean_text(str(m.get("text",""))).split())
        matched = sorted(pt & rt)
        overlap = round(len(matched)/max(len(pt),1)*100, 1)
        fp      = round(float(rrf_score)*1000, 2)
        strength = ("STRONG" if overlap>=40 else "MODERATE" if overlap>=20
                    else "WEAK" if overlap>=8 else "LOW")
        results.append({
            "disease":      str(m.get("disease","Unknown")),
            "pubmed_id":    str(m.get("pubmed_id","")),
            "source":       str(m.get("source","")),
            "content_type": str(m.get("content_type","case_report")),
            "year":         str(m.get("year","")),
            "label":        int(m.get("label",0)),
            "label_str":    "RARE" if int(m.get("label",0))==1 else "COMMON",
            "text_preview": str(m.get("text",""))[:400],
            "fusion_score": fp,
            "overlap_pct":  overlap,
            "matched_terms":matched[:15],
            "strength":     strength,
            "highlights":   _highlight_sentences(query, str(m.get("text",""))),
        })
    return results


# ════════════════════════════════════════════════════════════════
# 11. DISEASE NAME PREDICTION
# ════════════════════════════════════════════════════════════════
def predict_disease_name(text, vec, multi_clf, disease_classes):
    if multi_clf is None or not disease_classes: return []
    try:
        prob = multi_clf.predict_proba(vec.transform([clean_text(text)]))[0]
        top3 = np.argsort(prob)[::-1][:3]
        return [{"disease": str(disease_classes[i]),
                 "probability": round(float(prob[i])*100, 1)}
                for i in top3 if prob[i] > 0.01]
    except Exception:
        return []


# ════════════════════════════════════════════════════════════════
# 12. DRUG INTERACTION CHECK
# ════════════════════════════════════════════════════════════════
def check_drug_interactions(drug_list):
    if not drug_list or len(drug_list) < 2: return []
    BASE = "https://api.fda.gov/drug/event.json"
    out  = []
    clean_drugs = []
    for d in drug_list:
        name = re.sub(r"[—\-–].*","",str(d)).strip()
        name = re.sub(r"\d.*","",name).strip()
        name = re.sub(r"\(.*\)","",name).strip()
        if name and len(name) > 2: clean_drugs.append(name)
    for i, da in enumerate(clean_drugs[:4]):
        for db in clean_drugs[i+1:4]:
            try:
                r = requests.get(BASE, params={
                    "search": f'patient.drug.medicinalproduct:"{da}" AND patient.drug.medicinalproduct:"{db}"',
                    "count":  "patient.reaction.reactionmeddrapt.exact",
                    "limit":  5,
                }, timeout=8)
                if r.status_code == 200:
                    res = r.json().get("results",[])
                    if res:
                        out.append({"drug_a":da,"drug_b":db,
                                    "reactions":[x["term"] for x in res[:3]],
                                    "severity":"CHECK WITH PHARMACIST",
                                    "source":"FDA FAERS"})
            except Exception:
                continue
    return out


# ════════════════════════════════════════════════════════════════
# 13. CLAUDE API + FALLBACK
# ════════════════════════════════════════════════════════════════
def _build_context(records, shap_words, disease_preds):
    lines = []
    if shap_words:
        rw = [w["word"] for w in shap_words if w["direction"]=="Rare"][:8]
        cw = [w["word"] for w in shap_words if w["direction"]=="Common"][:4]
        lines.append(f"SHAP RARE words: {', '.join(rw)}\nSHAP COMMON words: {', '.join(cw)}")
    if disease_preds:
        ps = " | ".join(f"{p['disease']} ({p['probability']}%)" for p in disease_preds[:3])
        lines.append(f"DISEASE CLASSIFIER: {ps}")
    for i, r in enumerate(records[:6], 1):
        ct  = r["content_type"].replace("_"," ").upper()
        hl  = ""
        if r.get("highlights"):
            hl = f'\n    Highlight: "{r["highlights"][0]["sentence"][:100]}"'
        lines.append(
            f"Record {i} [{ct}] {r['disease']} | {r['source']} | "
            f"Strength:{r['strength']} | Fusion:{r['fusion_score']}"
            f"\n    Terms: {', '.join(r['matched_terms'][:8])}"
            f"{hl}\n    Preview: {r['text_preview'][:200]}"
        )
    return "\n\n".join(lines)


def generate_diagnosis(symptoms, records, shap_words, disease_preds, svm_conf=None):
    # Use the hardcoded Groq API key (also allows env var override)
    api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
    if not api_key or api_key == "YOUR_GROQ_API_KEY_HERE":
        return _fallback_diagnosis(records, disease_preds)

    context  = _build_context(records, shap_words, disease_preds)
    conf_str = f"{svm_conf}%" if svm_conf else "not specified"
    top_dis  = disease_preds[0]["disease"] if disease_preds else "unknown"

    prompt = f"""You are an expert clinical geneticist. A 4-stage Deep RAG AI
(BM25+FAISS+RRF+Cross-Encoder) flagged this case.
SVM CONFIDENCE: {conf_str} | TOP DISEASE: {top_dis}

PATIENT SYMPTOMS:
{symptoms.strip()}

RETRIEVED EVIDENCE:
{context}

Return ONLY valid JSON, no markdown fences:
{{
  "disease_name": "most likely rare disease",
  "confidence_level": "High or Moderate or Low",
  "clinical_reasoning": "3-4 sentences referencing evidence",
  "genetic_basis": "gene, mutation, inheritance pattern",
  "diagnosis_methods": ["Step 1","Step 2","Step 3","Step 4","Step 5"],
  "medications": ["Drug — dose — purpose","Drug 2 — dose — purpose"],
  "dietary_advice": ["recommendation 1","recommendation 2"],
  "lifestyle_advice": ["advice 1","advice 2","advice 3"],
  "differential_diagnoses": ["Disease — differentiator","Disease 2"],
  "evidence_sources": ["PMID:xxx","ORPHA:xxx"],
  "urgency": "Immediate or Urgent or Routine",
  "urgency_reason": "one sentence justification"
}}"""

    # ── Groq API call (OpenAI-compatible endpoint) ────────────
    payload = json.dumps({
        "model": "llama3-70b-8192",   # Groq model; change to e.g. "mixtral-8x7b-32768" if preferred
        "max_tokens": 1800,
        "messages": [{"role": "user", "content": prompt}]
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=55) as resp:
            raw  = json.loads(resp.read().decode("utf-8"))
            text = raw["choices"][0]["message"]["content"].strip()
            text = re.sub(r"^```json\s*|^```\s*|```$", "", text, flags=re.MULTILINE).strip()
            return json.loads(text)
    except json.JSONDecodeError:
        return _fallback_diagnosis(records, disease_preds)
    except Exception as e:
        print(f"      Groq error: {e}")
        return _fallback_diagnosis(records, disease_preds)


def _fallback_diagnosis(records, disease_preds):
    top      = records[0] if records else {}
    dis      = (disease_preds[0]["disease"] if disease_preds
                else top.get("disease","Unspecified Rare Disease"))
    conf_pct = disease_preds[0]["probability"] if disease_preds else 0
    conf     = "High" if conf_pct>=60 else "Moderate" if conf_pct>=35 else "Low"

    guidelines,drugs,dietary,gene,cases = [],[],[],[],[]
    all_pmids = []
    for r in records:
        ct  = r.get("content_type","")
        txt = r.get("text_preview","")
        pid = r.get("pubmed_id","")
        if pid: all_pmids.append(f"PMID:{pid}")
        if ct=="clinical_guideline":    guidelines.append(txt)
        elif ct=="drug_info":           drugs.append(txt)
        elif ct=="dietary_advice":      dietary.append(txt)
        elif ct=="gene_phenotype":      gene.append(txt)
        else:                           cases.append(txt)

    top_terms = ", ".join(top.get("matched_terms",[])[:8])
    fusion    = top.get("fusion_score",0)
    reasoning = (
        f"Deep RAG fusion score {fusion} match with confirmed {dis} cases. "
        f"Key clinical terms: {top_terms}. "
        f"{'Guideline support from Orphanet/WHO ICD-11. ' if guidelines else ''}"
        f"{'Genetic data from OMIM/GeneReviews available. ' if gene else ''}"
    )
    steps = (
        [f"Step 1: Review — {guidelines[0][:100]}",
         "Step 2: Clinical geneticist referral",
         f"Step 3: Genetic panel for {dis}",
         "Step 4: Enzyme/biochemical workup",
         "Step 5: Family cascade screening"]
        if guidelines else
        [f"Step 1: Complete blood count + metabolic panel for {dis}",
         "Step 2: Clinical geneticist referral",
         "Step 3: Targeted gene panel or whole-exome sequencing",
         "Step 4: Imaging based on organ involvement",
         "Step 5: Family history and cascade screening"]
    )
    meds = []
    if drugs:
        raw = re.findall(r"\b[A-Z][a-z]+(?:mab|nib|vir|ide|ase|ine|ol|um|ate)\b",
                         " ".join(drugs))
        meds = [f"{m} — dosage per specialist" for m in list(dict.fromkeys(raw))[:3]]
    if not meds:
        meds = [f"Specialist pharmacotherapy for {dis}",
                "Symptomatic management per organ involvement",
                "Enzyme replacement if applicable"]
    diet = (
        [dietary[0][:150],"Monitor micronutrients quarterly"]
        if dietary else
        ["High-protein, low-fat diet if metabolic disorder",
         "Avoid fasting; regular caloric intake",
         "Vitamin D + calcium if bone involvement"]
    )
    genetic = (gene[0][:200] if gene else
               f"Suspected genetic disorder ({dis}). Add OMIM API key for specifics.")
    alts = list({r["disease"] for r in records[1:4] if r["disease"] != dis})
    differentials = (
        [f"{d} — distinguish via genetic testing" for d in alts[:2]]
        or ["Rule out common diseases via specialist evaluation",
            "Whole-exome sequencing for complete differential"]
    )
    urgency        = "Urgent" if conf_pct >= 50 else "Routine"
    urgency_reason = (
        f"{conf} confidence ({conf_pct:.0f}%) rare disease match — "
        "specialist referral within 2 weeks."
    )
    return {
        "disease_name":          dis,
        "confidence_level":      conf,
        "clinical_reasoning":    reasoning,
        "genetic_basis":         genetic,
        "diagnosis_methods":     steps,
        "medications":           meds,
        "dietary_advice":        diet,
        "lifestyle_advice": [
            "Avoid strenuous activity until cardiac/muscular workup complete",
            "Regular monitoring every 3–6 months with subspecialist",
            "MDT: geneticist + metabolic specialist + physiotherapist",
        ],
        "differential_diagnoses": differentials,
        "evidence_sources":       all_pmids[:5] or ["Internal Deep RAG database"],
        "urgency":                urgency,
        "urgency_reason":         urgency_reason,
    }


# ════════════════════════════════════════════════════════════════
# 14. FULL PREDICTION PIPELINE
# ════════════════════════════════════════════════════════════════
def predict_full(text, clf, vec, explainer, df,
                 bm25, embedder, faiss_index, faiss_meta,
                 reranker, multi_clf=None, disease_classes=None):
    clean  = clean_text(text)
    vector = vec.transform([clean])
    label  = int(clf.predict(vector)[0])
    score  = float(clf.decision_function(vector)[0])
    conf   = round(100 / (1 + np.exp(-abs(score))), 1)

    shap_words    = explain_with_shap(text, clf, vec, explainer)
    records       = deep_rag_retrieve(text, bm25, embedder,
                                      faiss_index, faiss_meta, reranker, top_k=5)
    disease_preds = []
    drug_warnings = []
    diagnosis     = None

    if label == 1:
        if multi_clf and disease_classes:
            disease_preds = predict_disease_name(text, vec, multi_clf, disease_classes)
        diagnosis = generate_diagnosis(text, records, shap_words, disease_preds, conf)
        if diagnosis and diagnosis.get("medications"):
            drug_warnings = check_drug_interactions(diagnosis["medications"])
    else:
        diagnosis = {
            "disease_name":      "Common disease pattern",
            "confidence_level":  "High",
            "clinical_reasoning":
                f"SVM score {score:.3f} indicates common disease. "
                "Deep RAG retrieved similar common disease records.",
            "genetic_basis":         "Not applicable for common disease.",
            "diagnosis_methods":     ["Standard clinical workup","Routine labs","Primary care review"],
            "medications":           ["Per standard treatment guidelines"],
            "dietary_advice":        ["Standard dietary recommendations"],
            "lifestyle_advice":      ["Regular exercise, balanced diet, routine follow-up"],
            "differential_diagnoses":["Re-evaluate if symptoms persist or worsen"],
            "evidence_sources":      [],
            "urgency":               "Routine",
            "urgency_reason":        "Common disease pattern — standard care pathway.",
        }

    return {
        "prediction":          "RARE DISEASE" if label==1 else "COMMON DISEASE",
        "label":               label,
        "confidence":          conf,
        "score":               round(score, 3),
        "shap":                shap_words,
        "similar":             records,
        "disease_predictions": disease_preds,
        "drug_interactions":   drug_warnings,
        "diagnosis":           diagnosis,
    }