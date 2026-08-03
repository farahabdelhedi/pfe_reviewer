# ══════════════════════════════════════════════════════
# Configuration centrale — PFE Reviewer
# Modifie ce fichier pour changer le comportement
# de tout le système sans toucher aux agents
# ══════════════════════════════════════════════════════

# ── Modèle LLM ─────────────────────────────────────
# Changer ici = change dans TOUS les agents automatiquement
# Options : "llama3.1", "llama3.2", "mistral"
LLM_MODEL = "llama3.1"

# ── Paramètres du LLM ──────────────────────────────
# temperature=0 → réponses cohérentes et reproductibles
# Essentiel pour avoir du JSON valide à chaque fois
LLM_TEMPERATURE = 0.0

# Graine fixe pour le générateur interne d'Ollama : même avec
# temperature=0, deux tokens à probabilité quasi égale peuvent basculer
# d'un run à l'autre à cause d'arrondis flottants. Fixer un seed réduit
# (sans l'éliminer totalement) cette variance résiduelle.
LLM_SEED = 42

# ── Taille du contexte (num_ctx) ───────────────────
# PIÈGE OLLAMA CONNU : si num_ctx n'est PAS explicitement fixé, Ollama
# charge le modèle avec un contexte de 2048 tokens PAR DÉFAUT — quel que
# soit le contexte max réellement supporté par le modèle (ex: 128k pour
# llama3.1). Au-delà de cette limite, Ollama TRONQUE SILENCIEUSEMENT le
# début du contexte, sans erreur ni avertissement.
#
# Cas observé en prod (assistant_chat.py) : le seul PROMPT_SYSTEME du
# chatbot fait ~3250 tokens à lui seul — en ajoutant les schémas des 7
# outils, l'historique de conversation et le résultat d'un agent
# d'analyse (ToolMessage), la limite de 2048 est dépassée en quelques
# tours. Conséquence : des instructions de format (RÈGLE 3) ou le
# résultat de l'outil lui-même peuvent être coupés du contexte réellement
# vu par le modèle, qui produit alors une réponse générique déconnectée
# du vrai contenu ("Désolé, je ne peux pas répondre... informations
# incomplètes ou incorrectes"), quelle que soit la question posée.
#
# 8192 couvre confortablement le prompt système + outils + un historique
# raisonnable + un résultat d'agent. À augmenter si le système prompt
# grossit encore, ou si des rapports très longs sont un jour injectés
# directement dans le chat (pas le cas actuellement : les agents résument
# déjà leur résultat avant de le renvoyer au chat). Une valeur plus
# grande consomme plus de VRAM/RAM — ajuster selon le matériel disponible.
LLM_NUM_CTX = 8192

# Nombre maximum de tokens dans la réponse
# 1000 = suffisant pour un JSON structuré... avec un modèle qui répond
# directement (llama3.1). Avec Qwen3 (modèle "thinking"), le modèle
# génère D'ABORD tout son raisonnement interne dans un bloc
# <think>...</think> AVANT la vraie réponse JSON — ce raisonnement
# consomme lui aussi le budget num_predict. Sur les prompts longs
# (ex: agent bibliographie avec règles APA + vérification de liens
# injectées), 1000 tokens peuvent être intégralement absorbés par le
# <think>, ne laissant plus aucun token pour écrire le JSON final —
# la réponse brute est alors vide et json.loads() plante avec
# "Expecting value: line 1 column 1 (char 0)" (cas observé en prod).
# Relevé à 3000 pour laisser assez de marge au raisonnement ET à la
# réponse structurée. Sans effet négatif avec llama3.1 (qui ne produit
# pas de <think> et ne consommera jamais tout ce budget).
LLM_MAX_TOKENS = 4000

# ── Taille des chunks ──────────────────────────────
# Nombre de caractères analysés par appel LLM
# Réduire si le JSON est souvent coupé
CHUNK_SIZE = 8000

# ── Poids des agents dans le score final ───────────
# Doit totaliser exactement 1.0
# Ajuster selon l'importance de chaque critère
POIDS_AGENTS = {
    "biblio": 0.30,  # 30%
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
# sections ne sont PAS pénalisées si absentes — on n'a alors aucune preuve
# qu'elles soient obligatoires pour CE rapport précis, seulement pour
#   les institutions dont on connaît le guide.
SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION = ["resume_abstract"]

# ── Vérification réseau des liens (agent bibliographie) ───────────
VERIFICATION_LIENS_ACTIVEE = True
VERIFICATION_LIENS_TIMEOUT = 6        # secondes par lien
# CORRECTIF : relevé de 30 à 60. Depuis que agent_biblio.py localise la
# zone bibliographie/webographie PAGE PAR PAGE (voir utils.detection_zones),
# la zone captée est complète et fiable (plus limitée par un nombre de
# caractères arbitraire) — un rapport avec une longue webographie peut
# légitimement contenir 40 à 60 liens réels (cas observé : 52 liens sur
# un seul rapport). Avec l'ancien plafond de 30, une bonne partie de ces
# liens n'étaient JAMAIS vérifiés par une vraie requête HTTP, alors même
# qu'ils étaient bien présents dans le texte soumis au LLM — 60 couvre
# confortablement ce cas sans risquer de bloquer le pipeline sur un
# rapport pathologique à plusieurs centaines de liens.
VERIFICATION_LIENS_MAX = 60           # plafond de liens vérifiés par rapport