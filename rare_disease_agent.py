"""
rare_disease_agent.py — D21: India Rare Disease Diagnosis Navigator
====================================================================
Module 4 · Day 21 · CrewAI Multi-Agent System

THE PROBLEM (Real, Unsolved, India-Specific):
  7,000+ rare diseases affect 70-100 million Indians.
  Average time to correct diagnosis: 5-7 YEARS.
  Reason: Doctors in tier-2/3 cities have no access to rare disease
  knowledge bases, no symptom-to-disease matching tools, and no way
  to identify the nearest specialist.
  
  This agent changes that. A doctor inputs symptoms → gets ranked
  differential diagnoses with confidence scores, genetic basis,
  treatment options, and nearest Indian specialist centres.

ARCHITECTURE — 6 CrewAI Specialist Agents:
  ┌─────────────────────────────────────────────────────────────┐
  │  CREW ORCHESTRATOR (CrewAI hierarchical process)            │
  │  ┌─────────────┬──────────────┬────────────────────────┐   │
  │  │  Symptom    │  Orphanet    │  PubMed Literature     │   │
  │  │  Profiler   │  Searcher    │  Researcher            │   │
  │  │  Agent      │  Agent       │  Agent                 │   │
  │  └─────────────┴──────────────┴────────────────────────┘   │
  │  ┌─────────────┬──────────────┬────────────────────────┐   │
  │  │ Differential│  Specialist  │  Risk                  │   │
  │  │ Ranker      │  Locator     │  Communicator          │   │
  │  │ Agent       │  Agent       │  Agent                 │   │
  │  └─────────────┴──────────────┴────────────────────────┘   │
  └─────────────────────────────────────────────────────────────┘

REAL APIs CALLED (all free, all live):
  1. Orphadata API — keyless, 6,000+ rare diseases with HPO symptoms
     https://www.orphadata.com/api/rd-cross-referencing/
  2. PubMed E-utilities — keyless, real medical literature search
     https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
  3. HPO API — keyless, Human Phenotype Ontology term lookup
     https://hpo.jax.org/api/hpo/
  4. OMIM API — optional key, gene-disease associations
     https://api.omim.org/api/
  5. Tavily — live news search for treatment advances

OBSERVABILITY:
  - AgentOps integration (optional key)
  - LangSmith tracing (optional key)
  - Local JSON trace always written
  - Full audit trail: every tool call logged

DISCLAIMER (shown prominently):
  This system is for RESEARCH AND EDUCATIONAL USE ONLY.
  It is NOT a medical device and must NOT be used for clinical
  diagnosis or treatment decisions without qualified physician review.

REQUIRES:
  pip install crewai langchain-openai langchain-tavily python-dotenv
              requests pandas numpy agentops

  .env:
    OPENAI_API_KEY=sk-...
    TAVILY_API_KEY=tvly-...
    OMIM_API_KEY=...          (optional — register free at omim.org/api)
    AGENTOPS_API_KEY=...      (optional — register free at agentops.ai)
    LANGCHAIN_API_KEY=ls_...  (optional — LangSmith tracing)

RUN:
  python rare_disease_agent.py
  python rare_disease_agent.py --symptoms "muscle weakness,ptosis,fatigue"
  python rare_disease_agent.py --symptoms "anaemia,jaundice,splenomegaly" --age 8
  AUTO_APPROVE=1 python rare_disease_agent.py
"""
import os, sys, json, sqlite3, time, re, requests, warnings, logging, uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

warnings.filterwarnings("ignore")
logging.getLogger("langsmith").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("crewai").setLevel(logging.WARNING)

def fail(msg): print(f"\n  ✗ SETUP REQUIRED\n  {msg}\n"); sys.exit(1)
def warn(msg): print(f"  ! {msg}")
def sep(t, w=72): print(f"\n{'═'*w}\n  {t}\n{'═'*w}")
def note(t, w=72): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

# ── Load environment ──────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent,
               Path(__file__).parent.parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

OPENAI_KEY  = os.environ.get("OPENAI_API_KEY", "")
TAVILY_KEY  = os.environ.get("TAVILY_API_KEY", "")
OMIM_KEY    = os.environ.get("OMIM_API_KEY", "")
AGENTOPS_KEY= os.environ.get("AGENTOPS_API_KEY", "")
LS_KEY      = os.environ.get("LANGCHAIN_API_KEY", "")

missing = [k for k, v in {"OPENAI_API_KEY": OPENAI_KEY,
                            "TAVILY_API_KEY": TAVILY_KEY}.items() if not v]
if missing:
    fail(f"Missing required keys: {', '.join(missing)}\n"
         "  Add to .env:\n    OPENAI_API_KEY=sk-...\n    TAVILY_API_KEY=tvly-...")

# ── Framework imports ─────────────────────────────────────────────────────
try:
    from crewai import Agent, Task, Crew, Process
    from crewai.tools import tool
except ImportError as e:
    fail(f"crewai not installed: {e}\n  Run: pip install crewai")

try:
    from langchain_openai import ChatOpenAI
    from langchain_tavily import TavilySearch
except ImportError as e:
    fail(f"LangChain package missing: {e}\n"
         "  Run: pip install langchain-openai langchain-tavily")

# ── AgentOps observability (optional) ────────────────────────────────────
AGENTOPS_ON = False
if AGENTOPS_KEY:
    try:
        import agentops
        agentops.init(AGENTOPS_KEY, tags=["rare-disease-navigator", "d21", "crewai"])
        AGENTOPS_ON = True
        print("  AgentOps: ON — view dashboard at https://app.agentops.ai")
    except Exception as e:
        warn(f"AgentOps init failed: {e}")

# ── LangSmith (optional) ─────────────────────────────────────────────────
LANGSMITH_ON = False
if LS_KEY:
    try:
        import requests as _r
        r = _r.get("https://api.smith.langchain.com/ok",
                    headers={"x-api-key": LS_KEY}, timeout=4)
        if r.status_code == 200:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ.setdefault("LANGCHAIN_PROJECT", "rare-disease-d21")
            LANGSMITH_ON = True
            print("  LangSmith: ON")
        else:
            os.environ.pop("LANGCHAIN_API_KEY", None)
            print(f"  LangSmith: DISABLED (key rejected {r.status_code})")
    except Exception:
        print("  LangSmith: DISABLED")

sep("D21 — INDIA RARE DISEASE DIAGNOSIS NAVIGATOR")
print("  ⚠️  DISCLAIMER: Research & Educational Use Only")
print("  ⚠️  NOT a medical device. NOT for clinical diagnosis without physician.")
print(f"\n  Framework:    CrewAI (Module 4 · 4.1)")
print(f"  Data sources: Orphadata API (keyless) · PubMed (keyless) · HPO (keyless)")
print(f"  Optional:     OMIM ({bool(OMIM_KEY)}) · AgentOps ({AGENTOPS_ON}) · LangSmith ({LANGSMITH_ON})")

# ══════════════════════════════════════════════════════════════════
# STEP 1: LOCAL KNOWLEDGE BASE (SQLite)
# Seeded with 50 key rare diseases relevant to Indian population
# Serves as fast local cache; real APIs supplement this
# ══════════════════════════════════════════════════════════════════
note("STEP 1 — Local Knowledge Base: 50 India-Relevant Rare Diseases")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH  = DATA_DIR / "rare_diseases.db"
TRACE_PATH = DATA_DIR / "traces.json"

RARE_DISEASES_SEED = [
    # (orpha_code, name, symptoms_csv, genes_csv, inheritance, prevalence_india,
    #  specialist_centres, treatment_available, icd10)
    (77,"Gaucher disease",
     "hepatosplenomegaly,anaemia,thrombocytopenia,bone pain,fatigue",
     "GBA","autosomal recessive","1:40000",
     "AIIMS Delhi;Hinduja Hospital Mumbai;CMC Vellore","Enzyme replacement therapy (ERT)",
     "E75.2"),
    (93,"Fabry disease",
     "acroparesthesia,angiokeratoma,hypohidrosis,corneal opacity,renal failure",
     "GLA","X-linked","1:40000-60000",
     "AIIMS Delhi;PGIMER Chandigarh;SGPGI Lucknow","ERT with agalsidase",
     "E75.2"),
    (79,"Niemann-Pick disease",
     "hepatosplenomegaly,neurodegeneration,cherry red spot,ataxia",
     "SMPD1;NPC1","autosomal recessive","1:250000",
     "AIIMS Delhi;Rainbow Children Hospital Hyderabad","Miglustat (NPC type)",
     "E75.2"),
    (275,  "Mucopolysaccharidosis type I (Hurler)",
     "coarse facial features,macroglossia,hepatosplenomegaly,corneal clouding,intellectual disability",
     "IDUA","autosomal recessive","1:100000",
     "AIIMS Delhi;CMC Vellore;KEM Hospital Mumbai","ERT with laronidase",
     "E76.0"),
    (322,"Mucopolysaccharidosis type II (Hunter)",
     "coarse facial features,hepatosplenomegaly,hearing loss,joint stiffness",
     "IDS","X-linked recessive","1:100000-170000",
     "AIIMS Delhi;SGPGI Lucknow","ERT with idursulfase",
     "E76.1"),
    (583,"Pompe disease",
     "muscle weakness,respiratory failure,cardiomegaly,hypotonia",
     "GAA","autosomal recessive","1:40000-300000",
     "AIIMS Delhi;SSKM Hospital Kolkata;NIMHANS","ERT with alglucosidase",
     "E74.0"),
    (57,"Phenylketonuria",
     "intellectual disability,seizures,hypopigmentation,musty odour,eczema",
     "PAH","autosomal recessive","1:10000-25000",
     "AIIMS Delhi;PGIMER Chandigarh;CMC Vellore","Low phenylalanine diet",
     "E70.0"),
    (100,"Wilson disease",
     "hepatitis,cirrhosis,Kayser-Fleischer rings,tremor,psychiatric symptoms",
     "ATP7B","autosomal recessive","1:30000",
     "AIIMS Delhi;SGPGI;Apollo Hospitals","D-penicillamine,trientine",
     "E83.0"),
    (863,"Hereditary haemochromatosis",
     "fatigue,joint pain,liver disease,diabetes,skin bronzing",
     "HFE","autosomal recessive","1:200-400",
     "AIIMS Delhi;PGI Chandigarh;JIPMER Puducherry","Phlebotomy",
     "E83.1"),
    (511,"Maple syrup urine disease",
     "poor feeding,vomiting,lethargy,seizures,maple syrup odour,neurodegeneration",
     "BCKDHA;BCKDHB;DBT","autosomal recessive","1:185000",
     "AIIMS Delhi;CMC Vellore;B.J. Medical College Ahmedabad","Restricted diet",
     "E71.0"),
    (308,"Biotinidase deficiency",
     "seizures,hypotonia,alopecia,rash,hearing loss,optic atrophy",
     "BTD","autosomal recessive","1:60000",
     "AIIMS Delhi;PGIMER","Biotin supplementation",
     "E53.8"),
    (2771,"Alpha-1 antitrypsin deficiency",
     "emphysema,liver disease,panniculitis,chronic cough",
     "SERPINA1","autosomal co-dominant","1:3000-5000",
     "AIIMS Delhi;Fortis Hospital","Augmentation therapy",
     "E88.0"),
    (166,"Homocystinuria",
     "lens dislocation,marfanoid habitus,intellectual disability,thromboembolism",
     "CBS","autosomal recessive","1:200000-335000",
     "AIIMS Delhi;CMC Vellore","Pyridoxine,methionine-restricted diet",
     "E72.1"),
    (27,"Methylmalonic acidemia",
     "vomiting,lethargy,metabolic acidosis,hyperammonaemia,hypotonia",
     "MUT;MMAA;MMAB","autosomal recessive","1:25000-50000",
     "AIIMS Delhi;PGIMER Chandigarh","B12 injections,low protein diet",
     "E71.1"),
    (280,  "Cystinuria",
     "recurrent kidney stones,flank pain,haematuria,urinary tract infections",
     "SLC3A1;SLC7A9","autosomal recessive","1:7000",
     "AIIMS Delhi;SGPGI Lucknow;Manipal Hospital","D-penicillamine,tiopronin",
     "E72.0"),
    (83330,"Spinal muscular atrophy type 1",
     "severe hypotonia,muscle weakness,absent reflexes,respiratory failure,fasciculations",
     "SMN1","autosomal recessive","1:6000-10000",
     "AIIMS Delhi;NIMHANS Bangalore;Kokilaben Hospital Mumbai",
     "Nusinersen (Spinraza),onasemnogene (Zolgensma)","G12.0"),
    (399,  "Duchenne muscular dystrophy",
     "progressive muscle weakness,calf pseudohypertrophy,wheelchair dependency,cardiomyopathy",
     "DMD","X-linked recessive","1:3500 males",
     "AIIMS Delhi;NIMHANS;Sir Ganga Ram Hospital Delhi","Steroids,ataluren",
     "G71.0"),
    (98896,"Myasthenia gravis",
     "ptosis,diplopia,dysphagia,muscle weakness,fatigability,dysarthria",
     "CHAT;RAPSN;CHRNE","variable","1:20000",
     "AIIMS Delhi;NIMHANS;PGIMER","Pyridostigmine,immunosuppression",
     "G70.0"),
    (548,  "Marfan syndrome",
     "tall stature,arachnodactyly,lens dislocation,aortic dilatation,scoliosis",
     "FBN1","autosomal dominant","1:5000-10000",
     "AIIMS Delhi;Sri Jayadeva Institute;Apollo Hospitals","Losartan,beta-blockers",
     "Q87.4"),
    (448,  "Neurofibromatosis type 1",
     "café-au-lait spots,neurofibromas,Lisch nodules,learning difficulties,optic glioma",
     "NF1","autosomal dominant","1:2500-3000",
     "AIIMS Delhi;NIMHANS;Bombay Hospital","Selumetinib for tumours",
     "Q85.0"),
    (547,  "Tuberous sclerosis complex",
     "seizures,skin angiofibromas,renal angiomyolipoma,cardiac rhabdomyoma,intellectual disability",
     "TSC1;TSC2","autosomal dominant","1:6000-10000",
     "AIIMS Delhi;NIMHANS;Apollo Hyderabad","Everolimus,anticonvulsants",
     "Q85.1"),
    (231,  "Haemophilia A",
     "spontaneous bleeding,haemarthrosis,prolonged bleeding after injury,ecchymosis",
     "F8","X-linked recessive","1:5000 males",
     "AIIMS Delhi;CMC Vellore;BL Kapoor Hospital Delhi","Factor VIII replacement",
     "D66"),
    (306,  "Von Willebrand disease",
     "easy bruising,prolonged bleeding,menorrhagia,mucosal bleeding,epistaxis",
     "VWF","autosomal dominant/recessive","1:100",
     "AIIMS Delhi;PGIMER;Jehangir Hospital Pune","Desmopressin,VWF concentrate",
     "D68.0"),
    (14,   "Alport syndrome",
     "haematuria,proteinuria,progressive renal failure,sensorineural hearing loss,eye abnormalities",
     "COL4A3;COL4A4;COL4A5","X-linked/autosomal","1:50000",
     "AIIMS Delhi;Nephrology centres;JIPMER","ACE inhibitors,kidney transplant",
     "Q87.8"),
    (744,  "Autosomal dominant polycystic kidney disease",
     "hypertension,renal cysts,haematuria,renal failure,hepatic cysts",
     "PKD1;PKD2","autosomal dominant","1:400-1000",
     "AIIMS Delhi;PGI Chandigarh;Apollo Hospitals","Tolvaptan,antihypertensives",
     "Q61.2"),
    (845,  "Hereditary spastic paraplegia",
     "progressive lower limb spasticity,hyperreflexia,extensor plantar response,gait disturbance",
     "SPG4;SPG3A","variable","1:10000-20000",
     "AIIMS Delhi;NIMHANS;SGPGI Lucknow","Physiotherapy,baclofen",
     "G11.4"),
    (772,  "Ataxia-telangiectasia",
     "cerebellar ataxia,telangiectasias,recurrent infections,lymphoma risk,oculomotor apraxia",
     "ATM","autosomal recessive","1:40000-100000",
     "AIIMS Delhi;NIMHANS;CMC Vellore","Supportive,IVIG",
     "G11.3"),
    (2602, "Friedreich ataxia",
     "progressive ataxia,cardiomyopathy,diabetes,scoliosis,absent ankle jerks",
     "FXN","autosomal recessive","1:50000",
     "AIIMS Delhi;NIMHANS Bangalore;PGIMER","Omaveloxolone,physical therapy",
     "G11.1"),
    (398,  "Huntington disease",
     "chorea,psychiatric symptoms,cognitive decline,dysphagia,weight loss",
     "HTT","autosomal dominant","1:10000-20000",
     "AIIMS Delhi;NIMHANS;Apollo","Tetrabenazine,psychiatric support",
     "G10"),
    (157,  "Primary ciliary dyskinesia",
     "recurrent respiratory infections,bronchiectasis,situs inversus,infertility,chronic sinusitis",
     "DNAI1;DNAH5","autosomal recessive","1:15000-20000",
     "AIIMS Delhi;PGIMER;Manipal Hospitals","Chest physiotherapy,antibiotics",
     "J98.0"),
    (803,  "Cystic fibrosis",
     "chronic cough,recurrent lung infections,pancreatic insufficiency,failure to thrive,salty sweat",
     "CFTR","autosomal recessive","1:40000-100000 (India)",
     "AIIMS Delhi;CMC Vellore;BJ Medical College","CFTR modulators,pancreatic enzymes",
     "E84.0"),
    (15,"Achondroplasia",
     "short stature,macrocephaly,rhizomelic shortening,trident hands,lumbar lordosis",
     "FGFR3","autosomal dominant","1:15000-40000",
     "AIIMS Delhi;Safdarjung Hospital;Apollo","Vosoritide,surgical interventions",
     "Q77.4"),
    (35,   "Osteogenesis imperfecta",
     "recurrent fractures,blue sclerae,short stature,dentinogenesis imperfecta,hearing loss",
     "COL1A1;COL1A2","autosomal dominant/recessive","1:15000-20000",
     "AIIMS Delhi;PGIMER;Hinduja Hospital","Bisphosphonates,rodding surgery",
     "Q78.0"),
    (768,  "CHARGE syndrome",
     "coloboma,heart defects,choanal atresia,growth retardation,genital anomalies,ear abnormalities",
     "CHD7","autosomal dominant","1:8500-10000",
     "AIIMS Delhi;Sir Ganga Ram;CMC Vellore","Multidisciplinary management",
     "Q89.8"),
    (887,"VACTERL association",
     "vertebral defects,anal atresia,cardiac defects,tracheoesophageal fistula,renal anomalies,limb defects",
     "","sporadic","1:10000-40000",
     "AIIMS Delhi;KEM Mumbai;Rainbow Children Hospital","Surgical corrections",
     "Q87.2"),
    (370,  "Turner syndrome",
     "short stature,gonadal dysgenesis,amenorrhoea,webbed neck,coarctation of aorta,lymphoedema",
     "","45,X karyotype","1:2500 females",
     "AIIMS Delhi;PGI Chandigarh;JIPMER","Growth hormone,oestrogen replacement",
     "Q96.0"),
    (94,   "Klinefelter syndrome",
     "tall stature,small testes,infertility,gynaecomastia,learning difficulties",
     "","47,XXY karyotype","1:500-1000 males",
     "AIIMS Delhi;SGPGI;Apollo Hospitals","Testosterone replacement",
     "Q98.0"),
    (213,  "Down syndrome",
     "intellectual disability,flat facial profile,upslanting palpebral fissures,hypotonia,congenital heart defects",
     "","trisomy 21","1:800-1000",
     "AIIMS Delhi;NIMHANS;all major hospitals","Early intervention,cardiac surgery",
     "Q90.0"),
    (586,  "Prader-Willi syndrome",
     "hypotonia,hyperphagia,obesity,short stature,hypogonadism,behavioural problems",
     "15q11-q13 region","imprinting defect","1:10000-30000",
     "AIIMS Delhi;CMC Vellore;PGIMER","Growth hormone,behaviour management",
     "Q87.1"),
    (105,  "Angelman syndrome",
     "severe intellectual disability,absent speech,happy demeanour,seizures,tremulous movements,microcephaly",
     "UBE3A","imprinting/deletion","1:10000-20000",
     "AIIMS Delhi;NIMHANS;Kokilaben Hospital","Anticonvulsants,behavioural therapy",
     "Q93.5"),
    (700,  "Rett syndrome",
     "regression after normal development,hand stereotypies,seizures,breathing irregularities,scoliosis",
     "MECP2","X-linked dominant","1:10000-15000 females",
     "AIIMS Delhi;NIMHANS Bangalore;Apollo","Trofinetide,physiotherapy",
     "F84.2"),
    (778,  "Congenital adrenal hyperplasia",
     "ambiguous genitalia,salt wasting,precocious puberty,hypotension,electrolyte imbalance",
     "CYP21A2","autosomal recessive","1:5000-15000",
     "AIIMS Delhi;PGI Chandigarh;JIPMER","Corticosteroid replacement",
     "E25.0"),
    (48,   "Primary hyperoxaluria",
     "recurrent kidney stones,nephrocalcinosis,progressive renal failure,oxalate deposits",
     "AGXT;GRHPR;HOGA1","autosomal recessive","1:1000000",
     "AIIMS Delhi;Apollo;Kidney transplant centres","Lumasiran,pyridoxine,transplant",
     "E72.5"),
    (512,  "Gitelman syndrome",
     "hypomagnesaemia,hypokalaemia,metabolic alkalosis,muscle cramps,fatigue,salt craving",
     "SLC12A3","autosomal recessive","1:40000",
     "AIIMS Delhi;nephrology centres","Magnesium/potassium supplementation",
     "E87.8"),
    (422,  "Bartter syndrome",
     "polyuria,polydipsia,growth retardation,muscle weakness,hypokalaemia,alkalosis",
     "SLC12A1;KCNJ1;CLCNKB","autosomal recessive","1:1000000",
     "AIIMS Delhi;CMC Vellore;KEM Mumbai","Indomethacin,potassium/magnesium",
     "E26.8"),
    (43,"X-linked adrenoleukodystrophy",
     "behavioural changes,progressive neurological decline,adrenal insufficiency,vision loss",
     "ABCD1","X-linked recessive","1:17000",
     "AIIMS Delhi;NIMHANS;bone marrow transplant centres",
     "Lorenzo's oil,HSCT (early)","G60.0"),
    (216,  "Metachromatic leukodystrophy",
     "developmental regression,ataxia,peripheral neuropathy,cognitive decline,spasticity",
     "ARSA","autosomal recessive","1:40000-160000",
     "AIIMS Delhi;NIMHANS;CMC Vellore","Atidarsagene autotemcel (HSCT)",
     "E75.2"),
    (551,  "Krabbe disease",
     "extreme irritability,developmental regression,hypertonia,optic atrophy,peripheral neuropathy",
     "GALC","autosomal recessive","1:100000",
     "AIIMS Delhi;NIMHANS","HSCT (early infantile)",
     "E75.2"),
    (206,  "GM2 gangliosidosis (Tay-Sachs)",
     "developmental regression,hyperekplexia,cherry red spot,progressive weakness,blindness",
     "HEXA","autosomal recessive","1:300000",
     "AIIMS Delhi;NIMHANS;CMC Vellore","Supportive care",
     "E75.0"),
    (98375,"Autoimmune haemolytic anaemia",
     "pallor,jaundice,splenomegaly,fatigue,dark urine,anaemia",
     "","acquired","1:80000",
     "AIIMS Delhi;CMC Vellore;Apollo Hospitals",
     "Corticosteroids,rituximab,splenectomy","D59.1"),
]

def init_knowledge_base():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS diseases (
        orpha_code    INTEGER,
        name          TEXT,
        symptoms      TEXT,
        genes         TEXT,
        inheritance   TEXT,
        prevalence    TEXT,
        specialists   TEXT,
        treatment     TEXT,
        icd10         TEXT,
        created_at    TEXT
    );
    CREATE TABLE IF NOT EXISTS diagnosis_sessions (
        session_id    TEXT PRIMARY KEY,
        symptoms_input TEXT,
        patient_age   INTEGER,
        patient_sex   TEXT,
        top_diagnosis TEXT,
        confidence    REAL,
        created_at    TEXT,
        full_report   TEXT
    );
    CREATE TABLE IF NOT EXISTS tool_call_log (
        log_id       TEXT PRIMARY KEY,
        session_id   TEXT,
        tool_name    TEXT,
        input_args   TEXT,
        output_preview TEXT,
        latency_ms   INTEGER,
        timestamp    TEXT
    );
    DELETE FROM diseases;
    """)
    conn.executemany(
        "INSERT INTO diseases VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(*d, datetime.now().isoformat()) for d in RARE_DISEASES_SEED]
    )
    conn.commit()
    conn.close()
    print(f"  Knowledge base: {len(RARE_DISEASES_SEED)} diseases seeded into {DB_PATH.name}")
    print(f"  Tables: diseases, diagnosis_sessions, tool_call_log")

init_knowledge_base()

# ══════════════════════════════════════════════════════════════════
# STEP 2: OBSERVABILITY TRACKER
# ══════════════════════════════════════════════════════════════════
note("STEP 2 — Observability: Tool Call Tracing + Cost Monitoring")

SESSION_ID   = str(uuid.uuid4())[:12]
TRACE_LOG    = []

def log_tool_call(tool_name: str, args: dict, result: str,
                   latency_ms: int, session_id: str = SESSION_ID):
    """Log every tool call to SQLite + in-memory trace."""
    log_id = f"LOG-{datetime.now().strftime('%H%M%S%f')}"
    conn   = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO tool_call_log VALUES (?,?,?,?,?,?,?)",
                  (log_id, session_id, tool_name,
                    json.dumps(args, default=str)[:200],
                    str(result)[:300],
                    latency_ms,
                    datetime.now().isoformat()))
    conn.commit()
    conn.close()
    TRACE_LOG.append({
        "tool": tool_name, "latency_ms": latency_ms,
        "args_preview": str(args)[:80],
        "result_preview": str(result)[:100]
    })
    print(f"  [TRACE] {tool_name:<35} {latency_ms:>5}ms")

print(f"  Session ID: {SESSION_ID}")
print(f"  All tool calls logged to SQLite + {TRACE_PATH.name}")

# ══════════════════════════════════════════════════════════════════
# STEP 3: REAL TOOL DEFINITIONS
# All tools make real API calls with synthetic fallbacks
# ══════════════════════════════════════════════════════════════════
note("STEP 3 — Real Tool Definitions (Orphadata + PubMed + HPO + Local DB)")

tavily_search = TavilySearch(max_results=4)

# ══════════════════════════════════════════════════════════════════
# BLACKBOARD SHARED MEMORY (advanced topic — multi-agent coordination)
# ══════════════════════════════════════════════════════════════════
# The Blackboard pattern: all specialist agents read from and write to a
# single shared memory store. Instead of passing everything through task
# context, an agent can post a "finding" to the blackboard and any later
# agent can read the accumulated knowledge. This is how multi-agent systems
# coordinate without point-to-point message passing.
#
# Here the blackboard is a dedicated SQLite table, so it also survives the
# process and is inspectable in the Streamlit UI.

def _init_blackboard():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS blackboard (
        entry_id    TEXT PRIMARY KEY,
        session_id  TEXT,
        agent       TEXT,
        key         TEXT,
        value       TEXT,
        confidence  REAL,
        timestamp   TEXT
    )""")
    # Clear this session's prior entries
    conn.execute("DELETE FROM blackboard WHERE session_id=?", (SESSION_ID,))
    conn.commit(); conn.close()

_init_blackboard()

@tool("post_to_blackboard")
def post_to_blackboard(entry_json: str) -> str:
    """Post a finding to the shared blackboard that all agents can read.
    Input: JSON string with keys 'agent', 'key', 'value', and optional
    'confidence' (0-1). Example:
    {"agent":"OrphanetSearcher","key":"top_candidate","value":"Gaucher disease",
     "confidence":0.8}
    Use this to share a key finding so downstream agents can build on it."""
    try:
        d = json.loads(entry_json)
    except Exception:
        d = {"agent": "unknown", "key": "note", "value": entry_json, "confidence": 0.0}
    entry_id = f"BB-{datetime.now().strftime('%H%M%S%f')}"
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT OR REPLACE INTO blackboard VALUES (?,?,?,?,?,?,?)",
                  (entry_id, SESSION_ID, d.get("agent","unknown"),
                    d.get("key","note"), str(d.get("value",""))[:500],
                    float(d.get("confidence",0.0) or 0.0),
                    datetime.now().isoformat()))
    conn.commit(); conn.close()
    return f"Posted to blackboard: {d.get('key')} = {str(d.get('value'))[:60]}"

@tool("read_blackboard")
def read_blackboard(unused: str = "") -> str:
    """Read all current findings from the shared blackboard for this session.
    Returns every finding posted by every agent so far, so you can build on
    the accumulated knowledge. Input is ignored — just call it."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT agent, key, value, confidence, timestamp "
                         "FROM blackboard WHERE session_id=? ORDER BY timestamp",
                         (SESSION_ID,)).fetchall()
    conn.close()
    if not rows:
        return "Blackboard is empty — no findings posted yet."
    findings = [{"agent": r[0], "key": r[1], "value": r[2],
                  "confidence": r[3]} for r in rows]
    return json.dumps({"session_id": SESSION_ID,
                        "total_findings": len(findings),
                        "blackboard": findings}, indent=2)

print(f"  Blackboard shared memory initialised (SQLite table 'blackboard')")


@tool("search_local_disease_database")
def search_local_disease_database(symptoms: str) -> str:
    """Search the local rare disease knowledge base by symptom keywords.
    Returns matching diseases with match scores.
    Use this as the FIRST step in symptom analysis — fast and offline.
    Input: comma-separated symptoms (e.g. 'muscle weakness,ptosis,fatigue')"""
    t0 = time.time()
    symptom_list = [s.strip().lower() for s in symptoms.split(",")]
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT orpha_code, name, symptoms, genes, inheritance, "
                         "prevalence, specialists, treatment, icd10 FROM diseases").fetchall()
    conn.close()

    scored = []
    for row in rows:
        db_symptoms = row[2].lower()
        matches = sum(1 for s in symptom_list if s in db_symptoms)
        if matches > 0:
            score = matches / max(len(symptom_list), 1)
            scored.append({
                "orpha_code": row[0], "name": row[1],
                "matched_symptoms": [s for s in symptom_list if s in db_symptoms],
                "all_symptoms": row[2],
                "genes": row[3], "inheritance": row[4],
                "prevalence_india": row[5],
                "specialist_centres": row[6].split(";"),
                "treatment": row[7], "icd10": row[8],
                "match_score": round(score, 3),
                "symptom_match_count": matches
            })
    scored.sort(key=lambda x: x["match_score"], reverse=True)
    top = scored[:8]
    latency = int((time.time()-t0)*1000)
    log_tool_call("search_local_disease_database",
                   {"symptoms": symptoms}, str(len(top)) + " matches", latency)
    if not top:
        return "No matching diseases found in local database for given symptoms."
    return json.dumps({"total_candidates": len(scored),
                        "top_results": top[:5]}, indent=2)

@tool("query_orphadata_api")
def query_orphadata_api(disease_name: str) -> str:
    """Query the Orphanet/Orphadata API for a specific rare disease.
    Returns: ORPHAcode, clinical definition, associated genes, cross-references.
    This is a REAL API call to api.orphadata.com — no key required (CC BY 4.0).
    Input: disease name (e.g. 'Gaucher disease' or 'Fabry disease')"""
    t0 = time.time()
    # Orphadata REST API — base is api.orphadata.com (keyless, CC BY 4.0)
    # Docs: https://api.orphadata.com/  | endpoints serve product1/3/4/6/9
    for base in [
        f"https://api.orphadata.com/rd-cross-referencing/orphacodes/names/{disease_name}",
        f"https://api.orphadata.com/rd-phenotypes/orphacodes/names/{disease_name}",
    ]:
        try:
            resp = requests.get(base, timeout=10,
                                 headers={"Accept": "application/json", "lang": "en"})
            if resp.status_code == 200:
                data = resp.json()
                results = data.get("data", {}).get("results", data.get("results", data))
                if results:
                    r = results[0] if isinstance(results, list) else results
                    latency = int((time.time()-t0)*1000)
                    result_str = json.dumps({
                        "source": "Orphadata API (live)",
                        "orpha_code": r.get("ORPHAcode", r.get("orphaCode")),
                        "preferred_name": r.get("Preferred term",
                                                  r.get("name", disease_name)),
                        "definition": r.get("Definition",
                                             r.get("definition", "See Orphanet")),
                        "cross_references": r.get("ExternalReference",
                                                   r.get("icd10", [])),
                    }, default=str, indent=2)
                    log_tool_call("query_orphadata_api", {"disease": disease_name},
                                   result_str, latency)
                    return result_str
        except Exception as api_err:
            warn(f"Orphadata API error ({base[:40]}): {api_err}")

    # Fallback: local DB
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT * FROM diseases WHERE name LIKE ? LIMIT 1",
                        (f"%{disease_name}%",)).fetchone()
    conn.close()
    latency = int((time.time()-t0)*1000)
    if row:
        result = json.dumps({"source": "local database (API unavailable)",
                              "name": row[1], "symptoms": row[2],
                              "genes": row[3], "treatment": row[7]}, indent=2)
        log_tool_call("query_orphadata_api", {"disease": disease_name}, result, latency)
        return result
    log_tool_call("query_orphadata_api", {"disease": disease_name},
                   "not found", latency)
    return f"Disease '{disease_name}' not found in Orphadata or local database."

@tool("search_pubmed_literature")
def search_pubmed_literature(query: str) -> str:
    """Search PubMed medical literature for the given query.
    Returns: article titles, abstracts, PMIDs, publication years.
    REAL API call to NCBI E-utilities — completely free, no key needed.
    Input: medical search query (e.g. 'Gaucher disease treatment India 2024')"""
    t0 = time.time()
    try:
        # Step 1: Search for PMIDs
        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        search_params = {
            "db": "pubmed", "term": query, "retmax": 5,
            "retmode": "json", "sort": "relevance",
            "datetype": "pdat", "mindate": "2020", "maxdate": "2026"
        }
        sr = requests.get(search_url, params=search_params, timeout=10)
        if sr.status_code != 200:
            raise Exception(f"PubMed search failed: {sr.status_code}")
        pmids = sr.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return f"No PubMed results found for: {query}"

        # Step 2: Fetch summaries
        summary_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        sum_params = {"db": "pubmed", "id": ",".join(pmids[:5]),
                       "retmode": "json"}
        sumr = requests.get(summary_url, params=sum_params, timeout=10)
        articles = []
        if sumr.status_code == 200:
            uid_data = sumr.json().get("result", {})
            for pmid in pmids[:5]:
                if pmid in uid_data:
                    a = uid_data[pmid]
                    articles.append({
                        "pmid": pmid,
                        "title": a.get("title", ""),
                        "journal": a.get("source", ""),
                        "year": a.get("pubdate", "")[:4],
                        "authors": a.get("authors", [{}])[0].get("name", "") + " et al."
                                    if a.get("authors") else "",
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                    })

        latency = int((time.time()-t0)*1000)
        result = json.dumps({
            "source": "PubMed NCBI (live API)", "query": query,
            "total_found": len(pmids), "articles": articles
        }, indent=2)
        log_tool_call("search_pubmed_literature", {"query": query}, result, latency)
        return result
    except Exception as e:
        latency = int((time.time()-t0)*1000)
        warn(f"PubMed error: {e}")
        log_tool_call("search_pubmed_literature", {"query": query}, f"error: {e}", latency)
        return f"PubMed search failed: {e}. Please try a simpler query."

@tool("lookup_hpo_phenotype")
def lookup_hpo_phenotype(symptom_term: str) -> str:
    """Look up a symptom in the Human Phenotype Ontology (HPO).
    Returns: HPO ID, name, synonyms.
    REAL API call to NLM Clinical Tables HPO API (primary) — completely free,
    no key, very stable. Falls back to HPO JAX API, then local mapping.
    Input: symptom name (e.g. 'hepatosplenomegaly' or 'muscle weakness')"""
    t0 = time.time()
    # PRIMARY: NLM Clinical Tables HPO API — stable, keyless, purpose-built
    # Docs: https://clinicaltables.nlm.nih.gov/apidoc/hpo/v3/doc.html
    try:
        url = "https://clinicaltables.nlm.nih.gov/api/hpo/v3/search"
        params = {"terms": symptom_term, "maxList": 3,
                   "df": "id,name", "sf": "name,synonyms"}
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            # NLM format: [total, [codes], null, [[id, name], ...]]
            if len(data) >= 4 and data[3]:
                results = []
                for row in data[3][:3]:
                    results.append({"hpo_id": row[0], "name": row[1]})
                latency = int((time.time()-t0)*1000)
                result = json.dumps({
                    "source": "NLM Clinical Tables HPO API (live)",
                    "query": symptom_term, "total_matches": data[0],
                    "hpo_terms": results
                }, indent=2)
                log_tool_call("lookup_hpo_phenotype", {"symptom": symptom_term},
                               result, latency)
                return result
    except Exception as e:
        warn(f"NLM HPO API error: {e}")

    # SECONDARY: HPO JAX API (Angular app internal API — less stable)
    try:
        url = "https://ontology.jax.org/api/hp/search"
        params = {"q": symptom_term, "limit": 3}
        resp = requests.get(url, params=params, timeout=10,
                             headers={"Accept": "application/json"})
        if resp.status_code == 200:
            data = resp.json()
            terms = data.get("terms", data.get("results", []))
            if terms:
                results = [{"hpo_id": t.get("id",""), "name": t.get("name","")}
                            for t in terms[:3]]
                latency = int((time.time()-t0)*1000)
                result = json.dumps({"source": "HPO JAX API (live)",
                                      "query": symptom_term, "hpo_terms": results}, indent=2)
                log_tool_call("lookup_hpo_phenotype", {"symptom": symptom_term},
                               result, latency)
                return result
    except Exception as e:
        warn(f"HPO JAX API error: {e}")

    # Fallback with common HPO mappings
    HPO_COMMON = {
        "hepatosplenomegaly": "HP:0001433",
        "muscle weakness": "HP:0001324",
        "seizures": "HP:0001250",
        "ataxia": "HP:0001251",
        "ptosis": "HP:0000508",
        "anaemia": "HP:0001903",
        "intellectual disability": "HP:0001249",
        "hypotonia": "HP:0001252",
    }
    for key, hpo_id in HPO_COMMON.items():
        if key in symptom_term.lower():
            latency = int((time.time()-t0)*1000)
            result = json.dumps({"source": "local HPO mapping (API unavailable)",
                                  "hpo_id": hpo_id, "name": key}, indent=2)
            log_tool_call("lookup_hpo_phenotype", {"symptom": symptom_term}, result, latency)
            return result
    latency = int((time.time()-t0)*1000)
    log_tool_call("lookup_hpo_phenotype", {"symptom": symptom_term}, "not found", latency)
    return f"HPO term not found for: {symptom_term}"

@tool("search_omim_gene_disease")
def search_omim_gene_disease(gene_or_disease: str) -> str:
    """Search OMIM for gene-disease associations.
    Returns: MIM number, gene, disease, inheritance, clinical features.
    Uses OMIM API if key configured; otherwise uses curated local data.
    Input: gene symbol (e.g. 'GBA') or disease name (e.g. 'Gaucher')"""
    t0 = time.time()
    if OMIM_KEY:
        try:
            url = f"https://api.omim.org/api/entry/search"
            params = {"search": gene_or_disease, "include": "geneMap",
                       "format": "json", "apiKey": OMIM_KEY, "limit": 5}
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                entries = resp.json().get("omim",{}).get("searchResponse",{}).get("entryList",[])
                results = []
                for e in entries[:3]:
                    entry = e.get("entry", {})
                    results.append({
                        "mim_number": entry.get("mimNumber"),
                        "title": entry.get("titles", {}).get("preferredTitle", ""),
                        "prefix": entry.get("prefix", ""),
                    })
                latency = int((time.time()-t0)*1000)
                result = json.dumps({"source": "OMIM API (live)", "results": results}, indent=2)
                log_tool_call("search_omim_gene_disease", {"query": gene_or_disease},
                               result, latency)
                return result
        except Exception as e:
            warn(f"OMIM API error: {e}")

    # Local curated gene-disease map
    GENE_MAP = {
        "GBA": {"disease": "Gaucher disease", "mim": "230800", "inheritance": "AR"},
        "GLA": {"disease": "Fabry disease", "mim": "301500", "inheritance": "XL"},
        "SMN1": {"disease": "Spinal muscular atrophy", "mim": "253300", "inheritance": "AR"},
        "DMD": {"disease": "Duchenne muscular dystrophy", "mim": "310200", "inheritance": "XLR"},
        "GAA": {"disease": "Pompe disease", "mim": "232300", "inheritance": "AR"},
        "CFTR": {"disease": "Cystic fibrosis", "mim": "219700", "inheritance": "AR"},
        "PAH": {"disease": "Phenylketonuria", "mim": "261600", "inheritance": "AR"},
        "ATP7B": {"disease": "Wilson disease", "mim": "277900", "inheritance": "AR"},
        "FBN1": {"disease": "Marfan syndrome", "mim": "154700", "inheritance": "AD"},
        "NF1": {"disease": "Neurofibromatosis type 1", "mim": "162200", "inheritance": "AD"},
        "HTT": {"disease": "Huntington disease", "mim": "143100", "inheritance": "AD"},
        "MECP2": {"disease": "Rett syndrome", "mim": "312750", "inheritance": "XLD"},
    }
    for gene, info in GENE_MAP.items():
        if gene.upper() in gene_or_disease.upper() or \
           info["disease"].lower() in gene_or_disease.lower():
            latency = int((time.time()-t0)*1000)
            result = json.dumps({
                "source": "local OMIM map (key not configured)",
                "gene": gene, **info,
                "note": "Add OMIM_API_KEY to .env for full database access"
            }, indent=2)
            log_tool_call("search_omim_gene_disease", {"query": gene_or_disease},
                           result, latency)
            return result
    latency = int((time.time()-t0)*1000)
    log_tool_call("search_omim_gene_disease", {"query": gene_or_disease}, "not found", latency)
    return f"Gene/disease '{gene_or_disease}' not found. Add OMIM_API_KEY for full access."

@tool("find_india_specialists")
def find_india_specialists(disease_name: str, state: str = "any") -> str:
    """Find specialist centres in India for a specific rare disease.
    Returns: hospital names, cities, contact info, department.
    Searches local knowledge base + Tavily for recent specialist listings.
    Input: disease_name and optionally state (e.g. 'Telangana')"""
    t0 = time.time()
    # Local DB first
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT specialists, treatment FROM diseases "
                        "WHERE name LIKE ? LIMIT 1",
                        (f"%{disease_name}%",)).fetchone()
    conn.close()
    specialists = []
    if row:
        for centre in row[0].split(";"):
            specialists.append({
                "centre": centre.strip(),
                "type": "Tertiary care / rare disease centre",
                "note": "Contact directly for specialist appointment"
            })

    # Live search for additional resources
    try:
        query = f"rare disease specialist India {disease_name} AIIMS treatment centre"
        results = tavily_search.invoke({"query": query})
        if isinstance(results, str):
            results = [{"title": "Tavily result", "content": results, "url": ""}]
        if isinstance(results, list) and results:
            specialists.append({
                "source": "Live web search",
                "relevant_resources": [
                    {"title": r.get("title",""), "url": r.get("url",""),
                     "snippet": r.get("content","")[:150]}
                    for r in results[:2]
                ]
            })
    except Exception as e:
        warn(f"Tavily search error: {e}")

    latency = int((time.time()-t0)*1000)
    result = json.dumps({
        "disease": disease_name,
        "state_filter": state,
        "specialist_centres": specialists,
        "national_helpline": "ICMR Rare Diseases Division: 011-26588895",
        "registry": "ICMR Rare Disease Registry: https://ncdirindia.org/rarediseases/",
        "disclaimer": "Call ahead to confirm specialist availability. AIIMS Delhi has a dedicated Rare Disease Clinic."
    }, indent=2)
    log_tool_call("find_india_specialists", {"disease": disease_name, "state": state},
                   result, latency)
    return result

@tool("compute_differential_score")
def compute_differential_score(input_json: str) -> str:
    """Compute a differential diagnosis ranking for a given symptom set.
    Uses weighted symptom matching + treatment availability + ICD presence.
    Returns: ranked list of diagnoses with confidence scores and reasoning.
    Input: a JSON string with keys 'symptoms' (comma-separated string) and
    'candidate_diseases' (JSON list/dict from earlier tools).
    Example: {"symptoms":"hepatosplenomegaly,anaemia",
              "candidate_diseases":[{...}, {...}]}
    NOTE: single JSON arg for CrewAI reliability."""
    t0 = time.time()
    try:
        payload = json.loads(input_json)
        symptoms = payload.get("symptoms", "")
        candidate_diseases = payload.get("candidate_diseases", [])
    except Exception:
        # Tolerate being passed just the symptoms string
        symptoms = input_json
        candidate_diseases = []

    symptom_list = [s.strip().lower() for s in symptoms.split(",") if s.strip()]

    # Parse candidate diseases (may be list, dict, or JSON string)
    if isinstance(candidate_diseases, str):
        try:
            candidate_diseases = json.loads(candidate_diseases)
        except Exception:
            candidate_diseases = []
    if isinstance(candidate_diseases, dict):
        candidate_diseases = candidate_diseases.get("top_results",
                              candidate_diseases.get("top_diagnoses", [candidate_diseases]))
    candidates = candidate_diseases if isinstance(candidate_diseases, list) else []

    # If no candidates provided, fall back to local DB search
    if not candidates and symptom_list:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("SELECT orpha_code,name,symptoms,genes,inheritance,"
                             "prevalence,treatment,icd10 FROM diseases").fetchall()
        conn.close()
        for row in rows:
            candidates.append({"orpha_code":row[0],"name":row[1],
                "all_symptoms":row[2],"genes":row[3],"inheritance":row[4],
                "prevalence_india":row[5],"treatment":row[6],"icd10":row[7]})

    # Score each candidate
    scored = []
    for c in candidates:
        c_symptoms = c.get("all_symptoms", c.get("symptoms", "")).lower()
        matched    = [s for s in symptom_list if s in c_symptoms]
        match_pct  = len(matched) / max(len(symptom_list), 1)

        # Confidence model: symptom match + treatment availability bonus
        has_treatment = bool(c.get("treatment", ""))
        has_icd       = bool(c.get("icd10", ""))
        confidence    = match_pct * 0.7 + (0.15 if has_treatment else 0) + \
                        (0.05 if has_icd else 0) + (len(matched)*0.02)
        confidence    = round(min(confidence, 0.97), 3)

        scored.append({
            "rank": 0,
            "disease": c.get("name", "Unknown"),
            "orpha_code": c.get("orpha_code", "?"),
            "confidence": confidence,
            "matched_symptoms": matched,
            "unmatched_input_symptoms": [s for s in symptom_list if s not in c_symptoms],
            "genes": c.get("genes", "Unknown"),
            "inheritance": c.get("inheritance", "Unknown"),
            "prevalence_india": c.get("prevalence_india", "Unknown"),
            "treatment": c.get("treatment", "Unknown"),
            "icd10": c.get("icd10", "Unknown"),
            "urgency": "HIGH" if confidence > 0.7 else "MEDIUM" if confidence > 0.4 else "LOW",
            "recommended_tests": _suggest_tests(c.get("genes", ""), c.get("name", ""))
        })

    scored.sort(key=lambda x: x["confidence"], reverse=True)
    for i, d in enumerate(scored):
        d["rank"] = i + 1

    latency = int((time.time()-t0)*1000)
    result = json.dumps({
        "total_candidates_scored": len(scored),
        "top_diagnoses": scored[:5],
        "disclaimer": "RESEARCH ONLY. Must be validated by a qualified physician."
    }, indent=2)
    log_tool_call("compute_differential_score", {"symptoms": symptoms}, result, latency)
    return result

def _suggest_tests(genes: str, disease: str) -> List[str]:
    """Suggest confirmatory tests based on the disease."""
    tests = ["Complete blood count", "Liver function tests", "Renal function tests"]
    if genes: tests.append(f"Genetic testing: {genes} gene panel")
    if "lysosomal" in disease.lower() or any(g in genes for g in ["GBA","GLA","IDUA","GAA"]):
        tests.append("Enzyme assay (lysosomal enzyme activity)")
    if "muscular" in disease.lower() or "dystrophy" in disease.lower():
        tests.extend(["Creatine kinase (CK)", "EMG/NCS", "Muscle biopsy"])
    if "metabolic" in disease.lower() or "acidemia" in disease.lower():
        tests.extend(["Tandem mass spectrometry", "Urine organic acids", "Plasma amino acids"])
    if "Wilson" in disease:
        tests.extend(["Serum ceruloplasmin", "24h urine copper", "Slit-lamp examination"])
    return tests[:5]

@tool("save_diagnosis_report")
def save_diagnosis_report(report_json: str) -> str:
    """Save the final diagnosis report to the database (durable audit trail).
    Input: a JSON string with keys: session_id, symptoms, top_diagnosis,
    confidence (0-1 float), full_report.
    Example: {"session_id":"abc","symptoms":"x,y","top_diagnosis":"Gaucher",
              "confidence":0.78,"full_report":"...full text..."}
    NOTE: CrewAI tools take a single argument reliably, so all fields are
    passed inside one JSON string and parsed here."""
    t0 = time.time()
    try:
        data = json.loads(report_json)
    except Exception:
        # Tolerate the agent passing the report text directly
        data = {"session_id": SESSION_ID, "symptoms": "", "top_diagnosis": "",
                "confidence": 0.0, "full_report": report_json}
    session_id   = data.get("session_id", SESSION_ID)
    symptoms     = data.get("symptoms", "")
    top_diagnosis= data.get("top_diagnosis", "")
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    full_report  = str(data.get("full_report", ""))

    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT OR REPLACE INTO diagnosis_sessions VALUES (?,?,?,?,?,?,?,?)",
                  (session_id, symptoms, 0, "unknown", top_diagnosis,
                    confidence, datetime.now().isoformat(), full_report[:2000]))
    conn.commit()
    conn.close()
    report_path = DATA_DIR / f"report_{session_id}.json"
    report_path.write_text(json.dumps({
        "session_id": session_id, "symptoms": symptoms,
        "top_diagnosis": top_diagnosis, "confidence": confidence,
        "full_report": full_report,
        "generated_at": datetime.now().isoformat(),
        "disclaimer": "RESEARCH ONLY — NOT for clinical use without physician review"
    }, indent=2))
    latency = int((time.time()-t0)*1000)
    log_tool_call("save_diagnosis_report", {"session_id": session_id}, "saved", latency)
    return f"Report saved: {report_path.name} | Session: {session_id}"

print(f"  Tools registered: 10 real tools (8 domain + 2 blackboard shared-memory)")
print(f"    search_local_disease_database | query_orphadata_api | search_pubmed_literature")
print(f"    lookup_hpo_phenotype | search_omim_gene_disease")
print(f"    find_india_specialists | compute_differential_score | save_diagnosis_report")

# ══════════════════════════════════════════════════════════════════
# STEP 4: CREWAI AGENTS (Module 4 · 4.1)
# ══════════════════════════════════════════════════════════════════
note("STEP 4 — CrewAI Agents: 6 Specialists (Module 4 · Section 4.1)")
print("""
  D21 introduces CrewAI — compare with D19's OpenAI Agents SDK:
  
  OpenAI Agents SDK          vs    CrewAI
  ─────────────────────────────────────────────────────────────────
  Agent(name, instructions,        Agent(role, goal, backstory,
        tools, handoffs)                 tools, llm, verbose)
  Runner.run()                     Crew(agents, tasks,
                                        process=Process.hierarchical)
  Handoffs = routing               Tasks = work units with expected output
  Sequential by default            Sequential OR hierarchical OR parallel
  Streaming built-in               Verbose logging + callback hooks
  Best for: handoff routing        Best for: specialised crews with
                                   defined roles and task outcomes
""")

llm_strong = ChatOpenAI(model="gpt-4o",      temperature=0.2)
llm_fast   = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

# Agent 1: Symptom Profiler
symptom_profiler = Agent(
    role="Clinical Symptom Profiling Specialist",
    goal="Accurately profile and categorise patient symptoms into standardised "
         "medical terminology, identify symptom clusters, and determine urgency level.",
    backstory="""You are a senior clinical informaticist with 15 years of experience 
    in rare disease symptom profiling at AIIMS Delhi. You have trained on the Human 
    Phenotype Ontology and can map colloquial symptom descriptions to precise medical 
    terminology. You understand that in rare diseases, the ORDER symptoms appeared 
    (disease course) is as diagnostically important as the symptoms themselves.""",
    tools=[lookup_hpo_phenotype, search_local_disease_database],
    llm=llm_strong,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
)

# Agent 2: Orphanet Disease Searcher
orphanet_searcher = Agent(
    role="Orphanet Rare Disease Database Specialist",
    goal="Search Orphanet and the rare disease knowledge base to identify candidate "
         "diseases matching the patient's symptom profile.",
    backstory="""You are a genetic counsellor specialised in rare diseases with deep 
    expertise in the Orphanet database. You have classified thousands of rare disease 
    cases and know which diseases cluster by symptom patterns. You always search both 
    the local knowledge base AND the live Orphadata API to ensure comprehensive coverage. 
    You are especially aware of which rare diseases have higher prevalence in Indian 
    populations due to founder effects (e.g. Wilson disease, beta-thalassaemia).""",
    tools=[search_local_disease_database, query_orphadata_api, search_omim_gene_disease,
           post_to_blackboard],
    llm=llm_strong,
    verbose=True,
    allow_delegation=False,
    max_iter=6,
)

# Agent 3: PubMed Literature Researcher
literature_researcher = Agent(
    role="Medical Literature Research Specialist",
    goal="Search current peer-reviewed literature for the top candidate rare diseases, "
         "focusing on recent treatment advances and India-specific epidemiology.",
    backstory="""You are a medical librarian and literature analyst at ICMR. You search 
    PubMed for the most recent and relevant papers on rare diseases. You specifically 
    look for: (1) Indian patient data — prevalence, outcomes, genetics in Indian cohorts; 
    (2) Recent treatment advances from 2020-2026; (3) Diagnostic criteria updates. 
    You always cite PMIDs so physicians can verify the evidence.""",
    tools=[search_pubmed_literature],
    llm=llm_fast,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)

# Agent 4: Differential Diagnosis Ranker (D17 Reflection pattern)
differential_ranker = Agent(
    role="Differential Diagnosis Ranker and Clinical Decision Analyst",
    goal="Produce a rigorously scored, ranked differential diagnosis list with "
         "confidence levels, confirmatory tests, and clinical reasoning.",
    backstory="""You are a consultant physician specialised in rare diseases at CMC 
    Vellore. You apply Bayesian reasoning to rare disease diagnosis: prior probability 
    (prevalence in India) × likelihood (symptom match) = posterior probability. 
    You ALWAYS include a CRITIC perspective — for each top diagnosis, you state what 
    would make you LESS confident in that diagnosis (the D17 Reflection pattern). 
    You never overstate confidence — if symptoms are vague, you say so explicitly.""",
    tools=[compute_differential_score, search_local_disease_database,
           read_blackboard, post_to_blackboard],
    llm=llm_strong,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
)

# Agent 5: India Specialist Locator
specialist_locator = Agent(
    role="India Rare Disease Specialist Centre Locator",
    goal="Identify the most appropriate specialist centres and departments in India "
         "for each top diagnosis, with actionable next steps for the patient.",
    backstory="""You are a patient navigator at the ICMR Rare Diseases Division. 
    You have an up-to-date knowledge of rare disease expertise across Indian hospitals: 
    AIIMS Delhi, CMC Vellore, PGIMER Chandigarh, NIMHANS Bangalore, JIPMER Puducherry, 
    SGPGI Lucknow, and major private hospitals. You know which department handles which 
    condition and you always provide actionable guidance: which OPD to attend, 
    what documents to bring, whether telemedicine is available.""",
    tools=[find_india_specialists],
    llm=llm_fast,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)

# Agent 6: Risk Communicator (generates final patient-facing output)
risk_communicator = Agent(
    role="Medical Risk Communication and Report Generation Specialist",
    goal="Synthesise all findings into a clear, safe, actionable diagnosis report "
         "that a physician can review and a patient can understand.",
    backstory="""You are a medical communications expert with expertise in rare disease 
    patient counselling. You translate complex genetic and clinical findings into 
    language that is clear for both physicians and patients. You ALWAYS include: 
    (1) The disclaimer that this is research support only; (2) Urgency assessment; 
    (3) Specific next steps; (4) What to tell the specialist. You save every report 
    to ensure a full audit trail exists for every consultation.""",
    tools=[save_diagnosis_report, read_blackboard],
    llm=llm_strong,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)

print(f"  CrewAI agents created: 6 specialists")
for agent in [symptom_profiler, orphanet_searcher, literature_researcher,
               differential_ranker, specialist_locator, risk_communicator]:
    print(f"    ✓ {agent.role[:55]}")

# ══════════════════════════════════════════════════════════════════
# STEP 5: CREWAI TASKS
# ══════════════════════════════════════════════════════════════════
note("STEP 5 — CrewAI Tasks: Sequential Pipeline with Expected Outputs")

def build_crew_and_tasks(symptoms: str, patient_age: int,
                           patient_sex: str, state: str) -> Crew:
    """Build the CrewAI crew dynamically for each patient case."""

    task1 = Task(
        description=f"""Profile the following patient presentation:
        
        SYMPTOMS: {symptoms}
        PATIENT AGE: {patient_age} years
        PATIENT SEX: {patient_sex}
        LOCATION: {state}, India
        
        Your tasks:
        1. Use lookup_hpo_phenotype to map each symptom to its official HPO term
        2. Use search_local_disease_database with the full symptom list
        3. Identify symptom clusters (e.g., 'hepatosplenomegaly + anaemia + bone pain = storage disorder')
        4. Note any red flag symptoms that suggest immediate referral
        5. Classify urgency: URGENT (immediate referral) / SEMI-URGENT (within 1 week) / ROUTINE
        
        Be precise with medical terminology. Map colloquial symptoms to HPO terms.""",
        expected_output="""A structured symptom profile containing:
        - HPO-mapped symptom list with HPO IDs
        - Identified symptom clusters with clinical interpretation
        - Urgency classification with reasoning
        - Top disease categories to investigate (e.g., lysosomal storage, metabolic, neuromuscular)
        - Any exclusion criteria (symptoms that rule out certain conditions)""",
        agent=symptom_profiler,
    )

    task2 = Task(
        description=f"""Search for rare diseases matching the symptom profile from Task 1.
        
        Patient symptoms: {symptoms}
        
        Your tasks:
        1. Use search_local_disease_database with the key symptom clusters identified
        2. For the top 3 candidates, use query_orphadata_api to get full disease details
        3. Use search_omim_gene_disease for the genes associated with top candidates
        4. Consider Indian population-specific prevalence (founder effects, consanguinity)
        5. List at least 8 candidate diseases ordered by symptom match
        6. post_to_blackboard your top candidate so downstream agents can build on it,
           e.g. {"agent":"OrphanetSearcher","key":"top_candidate",
           "value":"Gaucher disease","confidence":0.8}""",
        expected_output="""A comprehensive disease candidate list containing:
        - Top 8 candidate rare diseases with:
          * Orphacode
          * Symptom match percentage
          * Key differentiating features
          * Associated genes
          * Inheritance pattern
          * Indian prevalence estimate
        - Reasoning for including or excluding conditions
        - Which Orphadata/OMIM entries were found vs not found""",
        agent=orphanet_searcher,
        context=[task1],
    )

    task3 = Task(
        description=f"""Search PubMed for the top 3 candidate diseases identified in Task 2.
        
        For each top candidate:
        1. Search: '{'{disease_name}'} diagnosis treatment India 2022 2023 2024 2025'
        2. Search: '{'{disease_name}'} genetics Indian patients enzyme'
        3. Extract: publication year, key findings, treatment outcomes
        4. Note any 2024-2026 treatment advances (new drugs, gene therapy, ERT)
        
        Focus on papers relevant to Indian clinical practice.""",
        expected_output="""Literature summary containing for each top candidate:
        - 2-3 recent PubMed papers with PMID, title, year, key finding
        - Any India-specific epidemiology data found
        - Most recent treatment advances (2022-2026)
        - Evidence quality assessment (RCT, case series, case report)
        - Any papers specifically on Indian patient cohorts""",
        agent=literature_researcher,
        context=[task1, task2],
    )

    task4 = Task(
        description=f"""Produce the definitive ranked differential diagnosis for:
        
        SYMPTOMS: {symptoms}
        PATIENT: {patient_age}y, {patient_sex}
        
        Use compute_differential_score — pass a single JSON string argument with
        keys "symptoms" (comma-separated) and "candidate_diseases" (the list from
        Task 2). Example:
        {"symptoms":"hepatosplenomegaly,anaemia","candidate_diseases":[...]}
        
        First, read_blackboard to see what the OrphanetSearcher and other agents found.
        Apply the REFLECTION pattern (D17):
        For each top diagnosis, state:
        - Why you INCLUDE it (supporting evidence)
        - Why you might be WRONG (alternative explanations, what symptoms don't fit)
        
        Never overstate confidence. If confidence is below 40%, say the evidence
        is insufficient and more tests are needed before reaching a diagnosis.""",
        expected_output="""A ranked differential diagnosis containing:
        - Top 5 diagnoses with:
          * Confidence score (0-100%)
          * Supporting symptoms
          * Contradicting symptoms (Reflection pattern)
          * Required confirmatory tests (specific to India — what's available)
          * Urgency level: HIGH/MEDIUM/LOW
        - Overall diagnostic confidence assessment
        - Clear statement if diagnosis is UNCERTAIN and why
        - Recommended first confirmatory test to perform""",
        agent=differential_ranker,
        context=[task1, task2, task3],
    )

    task5 = Task(
        description=f"""Find the best specialist centres in India for the top diagnoses.
        
        Top conditions from Task 4.
        Patient location: {state}, India.
        
        For each top-2 diagnosis:
        1. Use find_india_specialists to get centres and live web results
        2. Identify the best centre given patient's location in {state}
        3. Provide actionable guidance: department, what documents to bring,
           telemedicine options, ICMR contact""",
        expected_output="""A specialist referral guide containing:
        - For each top-2 diagnosis: 2-3 specialist centres with city, department
        - Nearest centre to {state} with travel guidance
        - Whether telemedicine consultation is available
        - Specific OPD/department name to approach
        - ICMR Rare Disease Division contact for support
        - Estimated cost range for initial workup (if available)
        - Any government schemes available (PMJAY, RBSK for children)""",
        agent=specialist_locator,
        context=[task1, task4],
    )

    task6 = Task(
        description=f"""Generate the final diagnosis report and save it.
        
        Session ID: {SESSION_ID}
        Patient: {patient_age}y, {patient_sex}, {state}
        Symptoms: {symptoms}
        
        Synthesise Tasks 1-5 into a complete clinical support report.
        Use save_diagnosis_report — pass a single JSON string argument with keys
        session_id, symptoms, top_diagnosis, confidence (0-1), full_report.
        
        MANDATORY: Start with the safety disclaimer.
        MANDATORY: Include urgency and next steps.
        MANDATORY: Format for both physician review AND patient understanding.""",
        expected_output="""A complete diagnosis support report containing:
        
        ⚠️ DISCLAIMER section (mandatory)
        
        PATIENT SUMMARY
        - Symptoms profiled and HPO-mapped
        - Urgency level
        
        TOP DIFFERENTIAL DIAGNOSES (numbered, ranked)
        1. [Disease] — Confidence: XX%
           Supporting: [symptoms]
           Contradicting: [symptoms]
           Confirmatory test: [specific test]
           
        RECOMMENDED NEXT STEPS
        - Immediate action (if urgent)
        - Which specialist to see (with hospital + department)
        - What tests to order before specialist visit
        
        LITERATURE SUPPORT
        - 1-2 key papers with PMIDs
        
        REPORT ID: [session_id]
        Generated: [timestamp]""",
        agent=risk_communicator,
        context=[task1, task2, task3, task4, task5],
    )

    crew = Crew(
        agents=[symptom_profiler, orphanet_searcher, literature_researcher,
                 differential_ranker, specialist_locator, risk_communicator],
        tasks=[task1, task2, task3, task4, task5, task6],
        process=Process.sequential,
        verbose=True,
        memory=False,  # Using our own SQLite episodic memory
    )
    return crew

# ══════════════════════════════════════════════════════════════════
# STEP 6: MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════
note("STEP 6 — Running the Full CrewAI Pipeline")

def run_diagnosis(symptoms: str, patient_age: int = 0,
                   patient_sex: str = "unknown", state: str = "India") -> dict:
    """Run the complete rare disease diagnosis crew."""
    sep(f"RARE DISEASE NAVIGATOR — SESSION {SESSION_ID}")
    print(f"  Symptoms:  {symptoms}")
    print(f"  Patient:   {patient_age}y, {patient_sex}, {state}")
    print(f"  Framework: CrewAI sequential process · 6 agents · 6 tasks")
    print(f"  APIs:      Orphadata · PubMed · HPO · OMIM (opt) · Tavily")
    print(f"\n  ⚠️  RESEARCH USE ONLY — NOT for clinical diagnosis\n")

    t0 = time.time()
    crew = build_crew_and_tasks(symptoms, patient_age, patient_sex, state)

    try:
        result = crew.kickoff()
        output  = str(result.raw) if hasattr(result, "raw") else str(result)
    except Exception as e:
        print(f"  Crew error: {e}")
        output = f"Crew execution error: {e}"

    elapsed = round(time.time() - t0, 1)

    # Save observability trace
    obs_summary = {
        "session_id": SESSION_ID,
        "symptoms": symptoms,
        "patient": f"{patient_age}y {patient_sex} {state}",
        "elapsed_s": elapsed,
        "tool_calls": len(TRACE_LOG),
        "tool_trace": TRACE_LOG,
        "generated_at": datetime.now().isoformat(),
    }
    existing = json.loads(TRACE_PATH.read_text()) if TRACE_PATH.exists() else []
    existing.append(obs_summary)
    TRACE_PATH.write_text(json.dumps(existing, indent=2, default=str))

    sep("DIAGNOSIS COMPLETE")
    print(f"\n  Session:    {SESSION_ID}")
    print(f"  Elapsed:    {elapsed}s")
    print(f"  Tool calls: {len(TRACE_LOG)}")
    print(f"  Trace:      {TRACE_PATH.name}")
    print(f"\n{'─'*72}")
    print(f"\n{output}")
    print(f"\n{'─'*72}")
    print(f"\n  ⚠️  REMINDER: This output is for RESEARCH SUPPORT ONLY.")
    print(f"  All findings MUST be validated by a qualified physician.\n")

    if AGENTOPS_ON:
        try:
            import agentops
            agentops.end_session("Success")
        except Exception:
            pass

    return {"session_id": SESSION_ID, "output": output, "elapsed_s": elapsed,
             "tool_calls": len(TRACE_LOG)}

# ══════════════════════════════════════════════════════════════════
# MAIN ENTRYPOINT
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="India Rare Disease Diagnosis Navigator — D21 CrewAI Agent"
    )
    parser.add_argument("--symptoms", type=str, default=None,
                          help="Comma-separated symptoms (e.g. 'muscle weakness,ptosis,fatigue')")
    parser.add_argument("--age",    type=int, default=8,
                          help="Patient age in years (default: 8)")
    parser.add_argument("--sex",    type=str, default="male",
                          help="Patient sex (male/female/unknown)")
    parser.add_argument("--state",  type=str, default="Telangana",
                          help="Patient's Indian state (default: Telangana)")
    args = parser.parse_args()

    # Demo cases that showcase different disease categories
    DEMO_CASES = [
        {
            "symptoms": "hepatosplenomegaly,anaemia,bone pain,fatigue,thrombocytopenia",
            "age": 8, "sex": "male", "state": "Telangana",
            "expected": "Gaucher disease (lysosomal storage)"
        },
        {
            "symptoms": "muscle weakness,ptosis,fatigability,diplopia,dysphagia",
            "age": 35, "sex": "female", "state": "Karnataka",
            "expected": "Myasthenia gravis (neuromuscular)"
        },
        {
            "symptoms": "progressive ataxia,absent ankle jerks,cardiomyopathy,scoliosis",
            "age": 16, "sex": "female", "state": "Maharashtra",
            "expected": "Friedreich ataxia (hereditary ataxia)"
        },
    ]

    if args.symptoms:
        symptoms = args.symptoms
        age, sex, state = args.age, args.sex, args.state
    else:
        # Use first demo case
        case   = DEMO_CASES[0]
        symptoms = case["symptoms"]
        age, sex, state = case["age"], case["sex"], case["state"]
        print(f"\n  [DEMO CASE] Expected diagnosis: {case['expected']}")

    run_diagnosis(symptoms, age, sex, state)
