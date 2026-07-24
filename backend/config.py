# ══════════════════════════════════════════════════════
# Configuration centrale — PFE Reviewer
# Modifie ce fichier pour changer le comportement
# de tout le système sans toucher aux agents
# ══════════════════════════════════════════════════════

# ── Modèle LLM ─────────────────────────────────────
# Changer ici = change dans TOUS les agents automatiquement
# Options : "llama3.1", "llama3.2", "mistral"
LLM_MODEL = "qwen3:8b"

# ── Paramètres du LLM ──────────────────────────────
# temperature=0 → réponses cohérentes et reproductibles
# Essentiel pour avoir du JSON valide à chaque fois
LLM_TEMPERATURE = 0.0

# Graine fixe pour le générateur interne d'Ollama : même avec
# temperature=0, deux tokens à probabilité quasi égale peuvent basculer
# d'un run à l'autre à cause d'arrondis flottants. Fixer un seed réduit
# (sans l'éliminer totalement) cette variance résiduelle.
LLM_SEED = 42

# Nombre maximum de tokens dans la réponse
# 1000 = suffisant pour un JSON structuré
LLM_MAX_TOKENS = 1000

# ── Taille des chunks ──────────────────────────────
# Nombre de caractères analysés par appel LLM
# Réduire si le JSON est souvent coupé
CHUNK_SIZE = 8000

# ── Poids des agents dans le score final ───────────
# Doit totaliser exactement 1.0
# Ajuster selon l'importance de chaque critère
POIDS_AGENTS = {
    "bibliographie": 0.30,  # 30%
    "structure":     0.30,  # 30%
    "langue":        0.20,  # 20%
    "contenu":       0.20,  # 20%
}
# ── Chemins absolus ─────────────────────────────────
# IMPORTANT : ces chemins étaient relatifs ("./chroma_db"), donc résolus
# par rapport au dossier DEPUIS LEQUEL le processus Python est lancé —
# pas par rapport à l'emplacement de ce fichier. Si server.py est lancé
# depuis frontend/ (cas du frontend web), "./chroma_db" pointait vers
# frontend/chroma_db/ (un dossier vide, jamais indexé) au lieu de
# backend/chroma_db/ (les vraies collections indexées). On calcule donc
# ces chemins à partir de l'emplacement de CE fichier (backend/config.py),
# pour qu'ils soient corrects peu importe d'où le serveur est démarré.
import os
DOSSIER_BACKEND = os.path.dirname(os.path.abspath(__file__))

EMBEDDING_MODEL = "nomic-embed-text"
CHROMA_DB_PATH = os.path.join(DOSSIER_BACKEND, "chroma_db")

# ── RAG guides institutionnels (agent structure) ───
# Dossier où déposer les guides (.txt / .pdf) décrivant la structure
# attendue par chaque institution (ISET, ISGIS, ...).
# Lancer `python ingest_guides.py` après y avoir ajouté des fichiers.
GUIDES_DIR = os.path.join(DOSSIER_BACKEND, "knowledge_base", "struct")

# Nombre de passages récupérés du RAG pour construire le contexte
# injecté dans le prompt LLM de l'agent structure.
RAG_TOP_K = 4

# ── Poids des sections dans le score de l'agent structure ─────
# Doit totaliser exactement 1.0. Utilisé pour calculer le score en
# Python (reproductible) plutôt que de laisser le LLM l'inventer.
POIDS_SECTIONS_STRUCTURE = {
    "page_garde":            0.15,
    "sommaire":               0.10,
    "resume_abstract":        0.10,
    "remerciements":          0.05,
    "introduction":           0.15,
    "chapitres_numerotes":    0.20,
    "conclusion_generale":    0.15,
    "transitions_coherentes": 0.10,
}

# Sections dont l'obligation n'est pas universelle (elle dépend du
# guide propre à chaque institution). Quand l'institution n'a PAS été
# identifiée avec certitude (repli sur la collection "structure_generique"
# plutôt qu'une collection propre à une institution précise), ces
# sections ne sont PAS pénalisées si absentes — on n'a aucune preuve
# qu'elles soient obligatoires pour CE rapport précis. Si l'institution
# est identifiée, la pénalité normale s'applique.
SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION = ["resume_abstract"]
# ── Vérification réseau des liens (agent bibliographie) ───────────
VERIFICATION_LIENS_ACTIVEE = True
VERIFICATION_LIENS_TIMEOUT = 6        # secondes par lien
VERIFICATION_LIENS_MAX = 30           # plafond de liens vérifiés par rapport