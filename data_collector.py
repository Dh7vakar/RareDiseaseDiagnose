"""
RareDx V4 — Data Collector
===========================
Called from app.py background thread via collect_all(log_fn).
Also runnable standalone: python data_collector.py
"""

import re, time, os
import requests
import pandas as pd
from Bio import Entrez
from tqdm import tqdm

Entrez.email  = "dhivakarprakash77@gmail.com"
OMIM_API_KEY  = ""
OUTPUT_CSV    = os.environ.get("DATA_DIR", ".") + "/rare_disease_dataset_v4.csv"
MAX_PER_QUERY = 40

RARE_DISEASES = [
    "Duchenne Muscular Dystrophy","Becker Muscular Dystrophy",
    "Spinal Muscular Atrophy","Myasthenia Gravis",
    "Lambert-Eaton Syndrome","Friedreich Ataxia",
    "Marfan Syndrome","Ehlers-Danlos Syndrome",
    "Osteogenesis Imperfecta","Hypophosphatasia",
    "Gaucher Disease","Fabry Disease","Pompe Disease",
    "Niemann-Pick Disease","Krabbe Disease",
    "Metachromatic Leukodystrophy","Tay-Sachs Disease",
    "Phenylketonuria","Maple Syrup Urine Disease",
    "Glycogen Storage Disease Type 1",
    "X-linked Adrenoleukodystrophy",
    "Wilson Disease","Menkes Disease",
    "Cystic Fibrosis","Primary Ciliary Dyskinesia",
    "Alpha-1 Antitrypsin Deficiency",
    "Alport Syndrome","Fabry Nephropathy",
    "Rett Syndrome","Angelman Syndrome",
    "Fragile X Syndrome","Tuberous Sclerosis Complex",
    "Neurofibromatosis Type 1","Neurofibromatosis Type 2",
    "Turner Syndrome","Klinefelter Syndrome",
    "Prader-Willi Syndrome","DiGeorge Syndrome",
    "Von Hippel-Lindau Disease",
    "Hereditary Hemorrhagic Telangiectasia",
    "Hemophilia A","Hemophilia B",
    "Congenital Adrenal Hyperplasia",
    "Acute Intermittent Porphyria",
    "Noonan Syndrome","Williams Syndrome",
    "Kabuki Syndrome","Huntington Disease",
    "CHARGE Syndrome","Bardet-Biedl Syndrome",
    "Spinocerebellar Ataxia","Amyotrophic Lateral Sclerosis",
    "Loeys-Dietz Syndrome","Stickler Syndrome",
    "Von Willebrand Disease","Fanconi Anemia",
    "Diamond-Blackfan Anemia",
]

COMMON_DISEASES = [
    "Type 2 Diabetes Mellitus","Type 1 Diabetes Mellitus",
    "Hypertension","Coronary Artery Disease",
    "Asthma","Chronic Obstructive Pulmonary Disease",
    "Chronic Kidney Disease","Nephrotic Syndrome",
    "Pneumonia","Pulmonary Embolism",
    "Osteoarthritis","Rheumatoid Arthritis",
    "Major Depressive Disorder","Bipolar Disorder",
    "Hypothyroidism","Hyperthyroidism",
    "Urinary Tract Infection","Pyelonephritis",
    "Obesity","Metabolic Syndrome",
    "Gastroesophageal Reflux Disease","Peptic Ulcer Disease",
    "Migraine","Tension Headache",
    "Atrial Fibrillation","Heart Failure",
    "Stroke","Iron Deficiency Anaemia",
    "Osteoporosis","Psoriasis",
    "Eczema","Gout",
    "Chronic Liver Disease","Irritable Bowel Syndrome",
]


def _clean(text, min_len=80):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) >= min_len else None


def _year(date_str):
    m = re.search(r"\b(19|20)\d{2}\b", str(date_str or ""))
    return m.group(0) if m else ""


# ── Source 1: PubMed ─────────────────────────────────────────
def collect_pubmed(disease_list, label_str, max_per=MAX_PER_QUERY, log=print):
    records = []
    log(f"  [PubMed/{label_str}] {len(disease_list)} diseases...")
    for disease in disease_list:
        for q in [
            f'"{disease}"[Title/Abstract] AND (Case Reports[pt] OR Clinical Study[pt])',
            f'"{disease}"[MeSH Terms] AND (diagnosis[sh] OR therapy[sh])',
        ]:
            try:
                handle = Entrez.esearch(db="pubmed", term=q,
                                        retmax=max_per//2, sort="relevance")
                s = Entrez.read(handle); handle.close()
                pmids = s.get("IdList", [])
                if not pmids: continue
                time.sleep(0.35)
                handle   = Entrez.efetch(db="pubmed", id=",".join(pmids),
                                         rettype="xml", retmode="xml")
                articles = Entrez.read(handle); handle.close()
                for art in articles.get("PubmedArticle", []):
                    try:
                        med  = art["MedlineCitation"]
                        data = med["Article"]
                        t    = str(data.get("ArticleTitle",""))
                        a    = " ".join(str(x) for x in
                               data.get("Abstract",{}).get("AbstractText",[])).strip()
                        pmid = str(med.get("PMID",""))
                        yr   = str(med.get("DateCompleted",{}).get("Year",""))
                        text = _clean(f"{t}. {a}")
                        if text:
                            records.append({"text":text,"label":label_str,
                                "disease":disease,"pubmed_id":pmid,
                                "source":"pubmed","content_type":"case_report",
                                "year":yr,"has_abstract":1 if a else 0})
                    except Exception: continue
                time.sleep(0.4)
            except Exception as e:
                log(f"    PubMed warning [{disease}]: {e}")
    log(f"  → {len(records)} records")
    return records


# ── Source 2: EuropePMC ──────────────────────────────────────
def collect_europmc(disease_list, label_str, max_per=MAX_PER_QUERY, log=print):
    BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    records = []
    log(f"  [EuropePMC/{label_str}] {len(disease_list)} diseases...")
    for disease in disease_list:
        try:
            resp = requests.get(BASE, params={
                "query":f'"{disease}" AND HAS_ABSTRACT:Y AND OPEN_ACCESS:Y',
                "format":"json","pageSize":max_per,
                "resultType":"core","sort":"CITED desc",
            }, timeout=20)
            resp.raise_for_status()
            for r in resp.json().get("resultList",{}).get("result",[]):
                abst  = r.get("abstractText","").strip()
                title = r.get("title","").strip()
                text  = _clean(f"{title}. {abst}")
                yr    = _year(r.get("firstPublicationDate",""))
                if text:
                    records.append({"text":text,"label":label_str,
                        "disease":disease,"pubmed_id":r.get("pmid",""),
                        "source":"europepmc","content_type":"case_report",
                        "year":yr,"has_abstract":1})
            time.sleep(0.4)
        except Exception as e:
            log(f"    EuropePMC warning [{disease}]: {e}")
    log(f"  → {len(records)} records")
    return records


# ── Source 3: ClinicalTrials ─────────────────────────────────
def collect_clinicaltrials(disease_list, label_str, max_per=25, log=print):
    BASE = "https://clinicaltrials.gov/api/v2/studies"
    records = []
    log(f"  [ClinicalTrials/{label_str}] {len(disease_list)} diseases...")
    for disease in disease_list:
        try:
            resp = requests.get(BASE, params={
                "query.cond":disease,"pageSize":max_per,
                "fields":"BriefTitle,BriefSummary,InterventionName,InterventionType,StartDate",
            }, timeout=20)
            resp.raise_for_status()
            for study in resp.json().get("studies",[]):
                proto = study.get("protocolSection",{})
                title = proto.get("identificationModule",{}).get("briefTitle","")
                summ  = proto.get("descriptionModule",{}).get("briefSummary","")
                date  = proto.get("statusModule",{}).get("startDateStruct",{}).get("date","")
                drugs = [i.get("interventionName","")
                         for i in proto.get("armsInterventionsModule",{}).get("interventions",[])
                         if i.get("interventionType","")=="Drug"]
                drug_str = f" Drugs: {', '.join(drugs[:4])}." if drugs else ""
                text = _clean(f"{title}. {summ}{drug_str}")
                if text:
                    records.append({"text":text,"label":label_str,
                        "disease":disease,"pubmed_id":"",
                        "source":"clinicaltrials","content_type":"drug_info",
                        "year":_year(date),"has_abstract":1})
            time.sleep(0.5)
        except Exception as e:
            log(f"    ClinicalTrials warning [{disease}]: {e}")
    log(f"  → {len(records)} records")
    return records


# ── Source 4: Orphanet ───────────────────────────────────────
def collect_orphanet(disease_list, max_per=5, log=print):
    BASE = "https://api.orphacode.org/EN/ClinicalEntity/approximateName"
    records = []
    log(f"  [Orphanet] {len(disease_list)} diseases...")
    for disease in disease_list:
        try:
            resp = requests.get(
                f"{BASE}/{requests.utils.quote(disease)}",
                headers={"apiKey":"test"}, timeout=15)
            if resp.status_code != 200: continue
            for entity in resp.json()[:max_per]:
                name  = entity.get("Name","")
                code  = entity.get("OrphaCode","")
                dtype = entity.get("DisorderType",{}).get("Name","")
                syns  = ", ".join(s.get("Synonym","")
                                  for s in entity.get("SynonymList",[])[:4])
                prev  = ""
                if entity.get("PrevalenceList"):
                    prev = entity["PrevalenceList"][0].get("PrevalenceClass",{}).get("Name","")
                parts = []
                if name:  parts.append(f"Rare disease: {name}.")
                if code:  parts.append(f"Orphanet: ORPHA:{code}.")
                if dtype: parts.append(f"Type: {dtype}.")
                if syns:  parts.append(f"Also known as: {syns}.")
                if prev:  parts.append(f"Prevalence: {prev}.")
                text = _clean(" ".join(parts))
                if text:
                    records.append({"text":text,"label":"rare",
                        "disease":name or disease,
                        "pubmed_id":f"ORPHA:{code}",
                        "source":"orphanet","content_type":"clinical_guideline",
                        "year":"","has_abstract":1})
            time.sleep(0.5)
        except Exception: pass
    log(f"  → {len(records)} records")
    return records


# ── Source 5: GeneReviews ────────────────────────────────────
def collect_genereviews(disease_list, max_per=3, log=print):
    records = []
    log(f"  [GeneReviews] {len(disease_list)} diseases...")
    for disease in disease_list[:40]:
        try:
            ids = []
            for q in [f'"{disease}" GeneReviews[Book] management',
                      f'"{disease}"[Title] GeneReviews[Book]']:
                handle = Entrez.esearch(db="books", term=q, retmax=max_per)
                s = Entrez.read(handle); handle.close()
                ids = s.get("IdList",[])
                if ids: break
            if not ids: continue
            time.sleep(0.4)
            handle  = Entrez.efetch(db="books", id=ids[0],
                                    rettype="xml", retmode="xml")
            content = handle.read(); handle.close()
            raw  = re.sub(r"<[^>]+>"," ", str(content))
            raw  = re.sub(r"\s+"," ", raw)[:3000]
            text = _clean(f"GeneReviews management for {disease}: {raw}")
            if text:
                records.append({"text":text,"label":"rare",
                    "disease":disease,"pubmed_id":ids[0],
                    "source":"genereviews","content_type":"dietary_advice",
                    "year":"","has_abstract":1})
            time.sleep(0.6)
        except Exception: pass
    log(f"  → {len(records)} records")
    return records


# ── Source 6: PMC Full Text ──────────────────────────────────
def collect_pmc_fulltext(disease_list, label_str, max_per=8, log=print):
    records = []
    log(f"  [PMC Full Text/{label_str}] top 30 diseases...")
    for disease in disease_list[:30]:
        try:
            query  = (f'"{disease}"[Title] AND '
                      f'("case report"[Title] OR "clinical features"[Title])')
            handle = Entrez.esearch(db="pmc", term=query,
                                    retmax=max_per, sort="relevance")
            s      = Entrez.read(handle); handle.close()
            ids    = s.get("IdList",[])
            if not ids: continue
            time.sleep(0.4)
            handle  = Entrez.efetch(db="pmc", id=",".join(ids[:5]),
                                    rettype="xml", retmode="xml")
            content = handle.read(); handle.close()
            raw     = re.sub(r"<[^>]+>"," ", str(content))
            raw     = re.sub(r"\s+"," ", raw)
            chunks  = [c.strip() for c in re.split(r"\.\s{2,}", raw)
                       if len(c.strip()) > 150]
            for chunk in chunks[:8]:
                text = _clean(chunk[:1000])
                if text:
                    records.append({"text":text,"label":label_str,
                        "disease":disease,"pubmed_id":f"PMC:{ids[0]}",
                        "source":"pmc_fulltext","content_type":"full_text_chunk",
                        "year":"","has_abstract":0})
            time.sleep(0.6)
        except Exception as e:
            log(f"    PMC warning [{disease}]: {e}")
    log(f"  → {len(records)} records")
    return records


# ── Source 7: WHO ICD-11 ─────────────────────────────────────
def collect_who_icd(disease_list, max_per=3, log=print):
    TOKEN_URL  = "https://icdaccessmanagement.who.int/connect/token"
    SEARCH_URL = "https://id.who.int/icd/release/11/2024-01/mms/search"
    records    = []
    log(f"  [WHO ICD-11] {len(disease_list)} diseases...")
    try:
        tr = requests.post(TOKEN_URL, data={
            "client_id":    "b0b95b6a-80fa-4e78-9c89-abc2a3aa4843",
            "client_secret":"jnF8J0YLQB8p8FYqWl3j6hzBdSMvl4zULkbJOlJcLBM=",
            "scope":"icdapi_access","grant_type":"client_credentials",
        }, timeout=15)
        if tr.status_code != 200:
            log("  WHO ICD-11: token failed, skipping")
            return []
        token   = tr.json().get("access_token","")
        headers = {"Authorization":f"Bearer {token}","Accept":"application/json",
                   "Accept-Language":"en","API-Version":"v2"}
    except Exception as e:
        log(f"  WHO ICD-11 token error: {e}")
        return []
    for disease in disease_list[:30]:
        try:
            resp = requests.get(SEARCH_URL, headers=headers,
                                params={"q":disease,"subtreesFilter":""},
                                timeout=15)
            if resp.status_code != 200: continue
            for r in resp.json().get("destinationEntities",[])[:max_per]:
                title = r.get("title",{}).get("@value","")
                defn  = r.get("definition",{}).get("@value","")
                code  = r.get("theCode","")
                text  = _clean(f"ICD-11 {code} {title}: {defn}")
                if text:
                    records.append({"text":text,"label":"rare",
                        "disease":title or disease,
                        "pubmed_id":f"ICD11:{code}",
                        "source":"who_icd11","content_type":"clinical_guideline",
                        "year":"2024","has_abstract":1})
            time.sleep(0.5)
        except Exception: pass
    log(f"  → {len(records)} records")
    return records


# ════════════════════════════════════════════════════════════════
# MAIN FUNCTION called from app.py background thread
# ════════════════════════════════════════════════════════════════
def collect_all(log_fn=print):
    """
    Run all data sources and save balanced CSV.
    log_fn: callable that accepts a string — used to stream
            progress to the browser via SSE.
    Returns: (total_records, csv_path) or raises on error.
    """
    all_records = []

    log_fn("→ [1/7] PubMed rare diseases...")
    all_records.extend(collect_pubmed(RARE_DISEASES, "rare",
                                      max_per=35, log=log_fn))

    log_fn("→ [2/7] PubMed common diseases...")
    all_records.extend(collect_pubmed(COMMON_DISEASES, "common",
                                      max_per=20, log=log_fn))

    log_fn("→ [3/7] EuropePMC (rare + common)...")
    all_records.extend(collect_europmc(RARE_DISEASES, "rare",
                                       max_per=30, log=log_fn))
    all_records.extend(collect_europmc(COMMON_DISEASES, "common",
                                       max_per=15, log=log_fn))

    log_fn("→ [4/7] ClinicalTrials.gov...")
    all_records.extend(collect_clinicaltrials(RARE_DISEASES, "rare",
                                              max_per=20, log=log_fn))

    log_fn("→ [5/7] Orphanet clinical guidelines...")
    all_records.extend(collect_orphanet(RARE_DISEASES, log=log_fn))

    log_fn("→ [6/7] GeneReviews (NCBI)...")
    all_records.extend(collect_genereviews(RARE_DISEASES, log=log_fn))

    log_fn("→ [7/7] PMC full text + WHO ICD-11...")
    all_records.extend(collect_pmc_fulltext(RARE_DISEASES, "rare", log=log_fn))
    all_records.extend(collect_pmc_fulltext(COMMON_DISEASES, "common", log=log_fn))
    all_records.extend(collect_who_icd(RARE_DISEASES, log=log_fn))

    # ── Build + balance + save ─────────────────────────────────
    log_fn("→ Balancing and saving dataset...")
    df = pd.DataFrame(all_records)
    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str).str.len() > 80]
    df = df.drop_duplicates(subset=["text"])
    df["label_int"] = df["label"].map(
        {"rare":1,"common":0,"rare disease":1,"common disease":0}
    ).fillna(0).astype(int)

    case_rare   = df[(df["label_int"]==1)&(df["content_type"]=="case_report")]
    case_common = df[(df["label_int"]==0)&(df["content_type"]=="case_report")]
    non_case    = df[df["content_type"]!="case_report"]
    n = min(len(case_rare), len(case_common))
    if n > 0:
        df = pd.concat([
            case_rare.sample(n=n, random_state=42),
            case_common.sample(n=n, random_state=42),
            non_case
        ])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.rename(columns={"label":"label_str","label_int":"label"}, inplace=True)
    for col in ["text","label","disease","pubmed_id",
                "source","content_type","year","has_abstract"]:
        if col not in df.columns: df[col] = ""
    df = df[["text","label","disease","pubmed_id",
             "source","content_type","year","has_abstract"]]

    out_path = OUTPUT_CSV
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".",
                exist_ok=True)
    df.to_csv(out_path, index=False)
    log_fn(f"✓ Saved {len(df):,} records → {out_path}")
    return len(df), out_path


# Standalone run
if __name__ == "__main__":
    print("Running data collection...")
    total, path = collect_all(log_fn=print)
    print(f"\nDone. {total:,} records saved to {path}")
