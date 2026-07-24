"""
Agent d'analyse du CONTENU d'un rapport PFE : pertinence, cohérence,
adéquation au sujet.

Version 2 — ce qui change par rapport à la v1 :
  1. Extraction du sujet plus robuste (cherche des marqueurs explicites
     + la problématique), au lieu de "texte[:1000]".
  2. Le rapport ENTIER est découpé en sections, au lieu de 3 extraits
     positionnels fixes (début/milieu/fin) qui pouvaient rater des
     chapitres hors sujet ailleurs dans le document.
  3. Détection "hors sujet" OBJECTIVE via embeddings + similarité
     cosinus (RAG interne au document) : chaque section est comparée
     sémantiquement au sujet, et les moins similaires sont signalées
     comme candidates. Le LLM ne devine plus à l'aveugle.
  4. Grille RAG externe ("grille_evaluation_pfe") injectée dans le
     prompt : des critères académiques écrits, comme pour agent_biblio.
  5. Filtre déterministe anti-hallucination : rejette un "hors_sujet"
     du LLM qui ne correspond à aucun candidat détecté par embeddings.
  6. Score recalculé par pondération en Python (pas par le LLM), même
     logique que agent_biblio.py — reproductible et ajustable sans
     dépendre du LLM.
"""
import json
import re

from langchain_ollama import OllamaLLM
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_SEED
from pydantic import BaseModel

from utils import rag

# ── Constantes propres à cet agent ──────────────────────────────
COLLECTION_CONTENU = "grille_evaluation_pfe"
SEUIL_SIMILARITE_HORS_SUJET = 0.35   # en dessous de ce score, une section est "candidate" hors sujet
NB_CANDIDATS_HORS_SUJET_MAX = 5      # on ne montre au LLM que les N sections les plus suspectes
TAILLE_SECTION_MAX = 1800
TAILLE_SECTION_MIN = 300
NB_ERREURS_MAX = 5           # plafond appliqué à la pénalité (pas à la liste affichée)
NB_INCOHERENCES_MAX = 3      # idem — évite qu'un LLM bavard fasse s'effondrer le score


# ── 1. Le modèle de sortie structurée ──────────────────────────
class ResultatContenu(BaseModel):
    score: int
    priorite: str
    nombre_erreurs: int
    erreurs: list[str]
    points_forts: list[str]
    incoherences: list[str]
    hors_sujet: list[str]
    resume: str


# ── 2. Extraction robuste du sujet (étape 2) ─────────────────────

MOTIFS_SUJET = [
    r"sujet\s*:\s*(.+)",
    r"th[eè]me\s*:\s*(.+)",
    r"intitul[ée]\s*:\s*(.+)",
    r"projet\s+de\s+fin\s+d'[ée]tudes?\s*:\s*(.+)",
]


def extraire_sujet(texte_rapport: str) -> str:
    """
    Extrait le sujet du rapport de façon plus robuste qu'un simple
    "texte[:1000]" :
      1. Cherche des marqueurs explicites ("Sujet :", "Thème :",
         "Intitulé :") dans la zone de la page de garde (3000 premiers
         caractères).
      2. Si rien n'est trouvé, se rabat sur la première ligne "longue"
         tout en majuscules (souvent le titre sur une page de garde).
      3. Complète TOUJOURS avec le paragraphe contenant "problématique"
         trouvé dans les 6000 premiers caractères (zone d'introduction),
         car la problématique précise beaucoup mieux le sujet réel que
         le seul titre — un titre est souvent générique, la
         problématique est spécifique.
    """
    zone_garde = texte_rapport[:3000]
    zone_intro = texte_rapport[:6000]

    sujet_trouve = ""
    for motif in MOTIFS_SUJET:
        m = re.search(motif, zone_garde, re.IGNORECASE)
        if m:
            candidat = m.group(1).strip().split("\n")[0].strip()
            if len(candidat) > 10:
                sujet_trouve = candidat
                break

    if not sujet_trouve:
        lignes = [l.strip() for l in zone_garde.split("\n") if l.strip()]
        candidats_titre = [l for l in lignes if len(l) > 25 and l.upper() == l]
        sujet_trouve = candidats_titre[0] if candidats_titre else zone_garde[:300].strip()

    m_problematique = re.search(
        r"probl[ée]matique.{0,1200}", zone_intro, re.IGNORECASE | re.DOTALL
    )
    problematique_trouvee = m_problematique.group(0).strip() if m_problematique else ""

    sujet_complet = sujet_trouve
    if problematique_trouvee:
        sujet_complet += "\n\n" + problematique_trouvee

    return sujet_complet.strip() or zone_garde[:500].strip()


# ── 3. Découpage en sections + détection hors-sujet (étape 3) ───

MOTIF_TITRE_CHAPITRE = re.compile(
    r'^\s*(?:chapitre\s+\d+|partie\s+\d+'
    r'|[0-9]{1,2}\.[0-9]{0,2}\s+[A-ZÉÈÀÙÂÊÎÔÛ]'
    r'|[IVXLC]{1,4}\.\s+[A-ZÉÈÀÙÂÊÎÔÛ])',
    re.IGNORECASE | re.MULTILINE
)


def decouper_en_sections(texte_rapport: str) -> list[dict]:
    """
    Découpe l'INTÉGRALITÉ du rapport en sections, pour permettre une
    analyse "hors sujet" complète — contrairement à l'ancienne version
    qui n'analysait que début/milieu/fin (~9000 caractères sur un
    rapport qui peut en faire 60 000+, donc des chapitres entiers
    jamais vus par le LLM).

    Stratégie :
      1. Cherche des titres de chapitre/section numérotés.
      2. Si au moins 3 titres sont trouvés, découpe le texte à ces
         frontières (sections = vrais chapitres).
      3. Sinon (rapport sans titres détectables automatiquement), se
         rabat sur un découpage par paragraphes fusionnés en blocs de
         taille régulière, mais SUR TOUT LE TEXTE (pas 3 extraits).

    Retourne une liste de dicts : {"titre", "texte", "position"}.
    """
    texte_rapport = texte_rapport.strip()
    if not texte_rapport:
        return []

    positions_titres = [m.start() for m in MOTIF_TITRE_CHAPITRE.finditer(texte_rapport)]
    sections = []

    if len(positions_titres) >= 3:
        positions_titres.append(len(texte_rapport))
        for i in range(len(positions_titres) - 1):
            debut, fin = positions_titres[i], positions_titres[i + 1]
            bloc = texte_rapport[debut:fin].strip()
            if len(bloc) < TAILLE_SECTION_MIN:
                continue
            premiere_ligne = bloc.split("\n", 1)[0][:80].strip()
            sections.append({"titre": premiere_ligne, "texte": bloc, "position": i})

    # Repli : soit aucun titre de chapitre trouvé, soit trop peu de blocs
    # valides après filtrage par taille minimale (ex: chapitres courts,
    # faux positifs de titres) -> on découpe par paragraphes sur TOUT
    # le texte plutôt que de renvoyer une liste quasi vide.
    if len(sections) < 2:
        sections = []
        paragraphes = [p.strip() for p in texte_rapport.split("\n\n") if p.strip()]

        # Certains PDF extraits ne conservent pas de double retour à la
        # ligne entre paragraphes (dépend de la librairie d'extraction) :
        # split("\n\n") renvoie alors UN SEUL bloc géant, ce qui produisait
        # une unique "section" couvrant tout le rapport et rendait la
        # détection hors-sujet par embeddings inopérante (rien à comparer
        # entre sections). On se rabat alors sur un simple retour à la
        # ligne, plus permissif.
        if len(paragraphes) < 2:
            paragraphes = [p.strip() for p in texte_rapport.split("\n") if p.strip()]

        # Dernier filet de sécurité : si même ce découpage plus fin ne
        # donne toujours qu'un unique (ou très gros) bloc — ex: un PDF
        # extrait comme un mur de texte sans AUCUN retour à la ligne —
        # on force un découpage brut par taille fixe, pour ne jamais
        # renvoyer une section géante qui rendrait l'analyse hors-sujet
        # inopérante.
        paragraphes_eclates = []
        for p in paragraphes:
            if len(p) <= TAILLE_SECTION_MAX:
                paragraphes_eclates.append(p)
            else:
                for i in range(0, len(p), TAILLE_SECTION_MAX):
                    paragraphes_eclates.append(p[i:i + TAILLE_SECTION_MAX])
        paragraphes = paragraphes_eclates

        tampon = ""
        idx = 0
        for p in paragraphes:
            candidat = f"{tampon}\n\n{p}".strip() if tampon else p
            if len(candidat) <= TAILLE_SECTION_MAX:
                tampon = candidat
            else:
                if tampon:
                    sections.append({"titre": f"Section {idx + 1}", "texte": tampon, "position": idx})
                    idx += 1
                tampon = p
        if tampon:
            sections.append({"titre": f"Section {idx + 1}", "texte": tampon, "position": idx})

    return sections


def detecter_sections_hors_sujet(
    sections: list[dict],
    sujet: str,
    seuil: float = SEUIL_SIMILARITE_HORS_SUJET,
    max_candidats: int = NB_CANDIDATS_HORS_SUJET_MAX,
) -> list[dict]:
    """
    Calcule la similarité sémantique (embeddings + cosinus) entre
    chaque section du rapport et le sujet annoncé, pour repérer
    OBJECTIVEMENT les sections qui s'en éloignent le plus — au lieu de
    laisser le LLM deviner "à l'œil" en lisant des extraits.

    Ne retient que les sections sous `seuil`, limité à `max_candidats`
    (les plus faibles en premier), pour ne pas noyer le prompt.

    Dégradation propre : si le calcul d'embeddings échoue, retourne une
    liste vide plutôt que de faire planter l'agent (comme rag.rechercher()).
    """
    if not sections or not sujet:
        return []

    embedding_sujet = rag.obtenir_embedding_requete(sujet)
    if embedding_sujet is None:
        print("   ⚠️  Embedding du sujet indisponible — détection hors-sujet désactivée pour ce run.")
        return []

    textes_sections = [s["texte"] for s in sections]
    embeddings_sections = rag.obtenir_embeddings(textes_sections)
    if not embeddings_sections or len(embeddings_sections) != len(sections):
        print("   ⚠️  Embeddings des sections indisponibles — détection hors-sujet désactivée pour ce run.")
        return []

    candidats = []
    for section, embedding_section in zip(sections, embeddings_sections):
        similarite = rag.similarite_cosinus(embedding_sujet, embedding_section)
        if similarite < seuil:
            candidats.append({**section, "similarite": round(similarite, 3)})

    candidats.sort(key=lambda c: c["similarite"])
    return candidats[:max_candidats]


def _formater_resume_sections(sections: list[dict], candidats: list[dict]) -> str:
    """Vue d'ensemble compacte de TOUTES les sections, avec leur similarité si connue."""
    if not sections:
        return "(aucune section détectée)"
    similarites_par_position = {c["position"]: c["similarite"] for c in candidats}
    lignes = []
    for s in sections:
        sim = similarites_par_position.get(s["position"])
        sim_txt = f"{sim:.2f}" if sim is not None else "n/a"
        lignes.append(f"- {s['titre']} (similarité au sujet : {sim_txt})")
    return "\n".join(lignes)


def _formater_candidats(candidats: list[dict]) -> str:
    if not candidats:
        return "(aucune section suspecte détectée par l'analyse sémantique)"
    blocs = []
    for c in candidats:
        extrait = c["texte"][:800]
        blocs.append(f"### {c['titre']} (similarité au sujet : {c['similarite']:.2f})\n{extrait}")
    return "\n\n".join(blocs)


# ── 4/5. Prompt révisé avec RAG + candidats hors-sujet ───────────

PROMPT_CONTENU = """
Tu es un expert en évaluation de rapports académiques PFE (Projet de Fin d'Études).
Analyse la pertinence, la cohérence et l'adéquation au sujet de ce rapport PFE.

SUJET DU RAPPORT (page de garde + problématique détectée automatiquement) :
{sujet}
{contexte_rag}

VUE D'ENSEMBLE DE TOUTES LES SECTIONS DU RAPPORT (similarité sémantique
au sujet — plus le chiffre est bas, plus la section s'éloigne du sujet
annoncé ; "n/a" = section non signalée comme suspecte) :
{resume_sections}

SECTIONS LES PLUS SUSPECTES selon l'analyse sémantique (vérifie si elles
sont VRAIMENT hors sujet, ou si l'éloignement est normal — par exemple
une section méthodologie très technique peut avoir un vocabulaire
différent du sujet sans être hors sujet pour autant) :
{texte_candidats}

INTRODUCTION COMPLÈTE :
{intro}

CONCLUSION COMPLÈTE :
{conclusion}

Vérifie ces points précis :

PERTINENCE :
- Le contenu traite-t-il bien le sujet annoncé en page de garde ?
- Les chapitres sont-ils en rapport direct avec la problématique ?
- Les exemples et cas pratiques sont-ils pertinents ?

COHÉRENCE :
- Y a-t-il des contradictions entre les chapitres ?
- Les conclusions découlent-elles logiquement de l'analyse ?
- Les données citées sont-elles cohérentes entre elles ?

ADÉQUATION AU SUJET :
- La profondeur d'analyse est-elle suffisante pour un rapport PFE ?
- Les concepts théoriques sont-ils bien expliqués avant d'être utilisés ?
- Le rapport répond-il à la problématique posée en introduction ?

IMPORTANT - Ignore complètement ces sections, elles sont normales dans tout rapport PFE :
- Les remerciements et dédicaces → c'est obligatoire dans un PFE
- La page de garde → c'est juste une présentation
- Le sommaire et la table des matières → c'est de l'organisation
- La bibliographie → elle sera vérifiée séparément
Ne les mentionne JAMAIS, dans AUCUN champ de la réponse ("erreurs",
"incoherences", "hors_sujet", "resume" ou ailleurs) — pas même pour dire
qu'elles sont "trop longues" ou "pourraient être vues comme hors sujet".
Ce sont des sections obligatoires d'un PFE, leur longueur ou contenu
n'est jamais un problème de fond à signaler, y compris dans la phrase
de résumé final.

RÈGLE STRICTE POUR "hors_sujet" :
- Ne signale QUE des sections qui apparaissent dans la liste
  "SECTIONS LES PLUS SUSPECTES" ci-dessus.
- N'invente JAMAIS une section hors sujet qui n'y figure pas.
- Si aucune section suspecte n'est réellement hors sujet après lecture,
  laisse "hors_sujet" VIDE.

RÈGLE STRICTE POUR "erreurs" ET "incoherences" (ne pas contourner la
règle ci-dessus) :
- N'écris JAMAIS dans "erreurs" ou "incoherences" un jugement du type
  "le rapport ne traite pas le sujet", "hors sujet", "ne répond pas à
  la problématique", "chapitre non pertinent" ou toute formulation
  équivalente sur la pertinence globale du contenu par rapport au sujet.
- ATTENTION : reformuler un jugement de pertinence sous un autre angle
  ("le rapport ne traite pas directement de la problématique") est
  toujours un jugement de pertinence, même sans le mot "hors sujet" —
  il doit aller dans "hors_sujet", pas dans "erreurs".
- Ce type de jugement va UNIQUEMENT dans "hors_sujet", et seulement
  s'il correspond à une section listée dans "SECTIONS LES PLUS
  SUSPECTES" ci-dessus. S'il n'y a pas de section suspecte
  correspondante, n'exprime PAS ce jugement du tout, dans aucun champ.
- "erreurs" est réservé aux problèmes de fond ponctuels (affirmation
  non justifiée, erreur factuelle, explication incomplète, exemple mal
  choisi). "incoherences" est réservé aux contradictions factuelles
  concrètes entre deux passages identifiables (donne les deux passages
  ou chapitres concernés, pas une impression générale).

VALIDATION DU CONTENU :
- Les affirmations importantes sont-elles justifiées par des sources ?
- Y a-t-il des affirmations trop générales sans preuve ?
- Les résultats présentés sont-ils bien interprétés ?

Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni après.
Chaque élément de chaque liste ci-dessous doit être une PHRASE (string),
jamais un objet/dictionnaire :
{{
    "score": <nombre entier entre 0 et 10>,
    "priorite": <"haute" si score < 5, "moyenne" si score entre 5 et 7, "basse" si score > 7>,
    "nombre_erreurs": <nombre entier>,
    "erreurs": [<liste de strings décrivant chaque problème de contenu trouvé>],
    "points_forts": [<liste de strings décrivant les points positifs du contenu>],
    "incoherences": [<liste de strings, chaque string décrivant une contradiction en toutes lettres, ex: "Le chapitre 2 affirme X alors que la conclusion affirme Y" — jamais un objet {{"chapitre1": ..., "chapitre2": ...}}>],
    "hors_sujet": [<liste des parties qui s'éloignent du sujet principal, UNIQUEMENT parmi les sections suspectes listées ci-dessus>],
    "resume": <une seule phrase résumant la qualité du contenu>
}}
"""


# ── 5. Filtre déterministe anti-hallucination ────────────────────

def _est_hors_sujet_non_confirme(item_hors_sujet: str, candidats: list[dict]) -> bool:
    """
    Rejette une entrée "hors_sujet" renvoyée par le LLM si elle ne
    correspond à AUCUNE des sections réellement signalées comme peu
    similaires au sujet par le calcul d'embeddings (candidats) —
    empêche le LLM d'inventer un "hors sujet" sur une section qui, en
    réalité, est bien alignée avec le sujet (hallucination classique
    des LLM sur les tâches de jugement ouvert).

    Comparaison souple par mots-clés (pas de texte exact), car le LLM
    reformule toujours à sa façon.
    """
    if not candidats:
        return True  # aucun candidat détecté par embeddings -> tout "hors_sujet" du LLM est suspect

    item_lower = item_hors_sujet.lower()
    for c in candidats:
        mots_candidat = [m for m in c["texte"][:200].lower().split() if len(m) > 4]
        mots_titre = [m for m in c["titre"].lower().split() if len(m) > 3]
        mots_a_verifier = mots_titre + mots_candidat[:15]
        if any(m in item_lower for m in mots_a_verifier):
            return False  # correspondance trouvée -> confirmé, on garde

    return True  # aucune correspondance -> probablement halluciné -> à rejeter


# ── 6. Score recalculé par pondération en Python ──────────────────

def _recalculer_score_et_priorite(
    nb_erreurs: int, nb_incoherences: int, nb_hors_sujet: int
) -> tuple[int, str]:
    """
    Recalcule le score de façon déterministe et reproductible, plutôt
    que de faire confiance au chiffre renvoyé par le LLM (qui peut être
    incohérent avec le nombre réel de problèmes listés — même défaut
    corrigé dans agent_biblio.py).

    Pondération : un "hors sujet" est jugé plus grave qu'une simple
    erreur de contenu (ça remet en cause la pertinence même du
    chapitre), une incohérence est intermédiaire.

    Chaque catégorie est plafonnée avant pondération (NB_ERREURS_MAX,
    NB_INCOHERENCES_MAX) : au-delà d'un certain nombre de problèmes, le
    rapport est déjà clairement "priorité haute" — laisser la pénalité
    grimper sans limite ne fait qu'amplifier la variance du LLM (un run
    qui liste 3 erreurs vs un run qui en liste 8 sur le même rapport ne
    devrait pas faire varier le score de façon disproportionnée). Le
    hors-sujet n'est PAS plafonné ici car il est déjà borné en amont par
    NB_CANDIDATS_HORS_SUJET_MAX et filtré par embeddings, donc son
    nombre est déjà fiable.
    """
    nb_erreurs_plafonne = min(nb_erreurs, NB_ERREURS_MAX)
    nb_incoherences_plafonne = min(nb_incoherences, NB_INCOHERENCES_MAX)

    penalite = (
        (nb_erreurs_plafonne * 1.0)
        + (nb_incoherences_plafonne * 1.5)
        + (nb_hors_sujet * 2.0)
    )
    score = round(10 - penalite)
    score = max(0, min(10, score))

    if score < 5:
        priorite = "haute"
    elif score <= 7:
        priorite = "moyenne"
    else:
        priorite = "basse"

    return score, priorite


# ── 7. La fonction principale de l'agent ────────────────────────

def analyser_contenu(texte_rapport: str) -> ResultatContenu:
    """
    Analyse la pertinence, cohérence et adéquation au sujet du rapport
    PFE, avec RAG (grille d'évaluation + détection hors-sujet par
    embeddings) et filtres déterministes anti-hallucination.
    """
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_TOKENS,
        seed=LLM_SEED,
    )

    print("🔍 Agent contenu en cours d'analyse...")

    # 1. Sujet (extraction robuste)
    sujet = extraire_sujet(texte_rapport)

    # 2. Découpage en sections sur TOUT le rapport
    sections = decouper_en_sections(texte_rapport)
    print(f"   📑 {len(sections)} section(s) détectée(s) dans le rapport.")

    # 3. Détection hors-sujet par embeddings (RAG interne au document)
    print("   🧭 Analyse sémantique des sections (embeddings)...")
    candidats = detecter_sections_hors_sujet(sections, sujet)
    if candidats:
        print(f"   🎯 {len(candidats)} section(s) suspecte(s) détectée(s) sémantiquement.")
    else:
        print("   ✅ Aucune section suspecte détectée sémantiquement.")

    # 4. Grille RAG externe (critères académiques)
    print("   📚 Recherche de la grille d'évaluation (RAG)...")
    chunks_grille = rag.rechercher(COLLECTION_CONTENU, sujet, k=5)
    contexte_rag = rag.formater_contexte_rag(chunks_grille, titre="GRILLE D'ÉVALUATION PFE")
    if chunks_grille:
        print(f"   ✅ {len(chunks_grille)} critère(s) de la grille injecté(s).")
    else:
        print("   ⚠️  Grille RAG non trouvée — l'agent continue sans (collection indexée ?).")

    # 5. Construction du prompt
    intro = sections[0]["texte"][:2500] if sections else texte_rapport[:2500]
    conclusion = sections[-1]["texte"][:2000] if sections else texte_rapport[-2000:]

    prompt_final = PROMPT_CONTENU.format(
        sujet=sujet,
        contexte_rag=contexte_rag,
        resume_sections=_formater_resume_sections(sections, candidats),
        texte_candidats=_formater_candidats(candidats),
        intro=intro,
        conclusion=conclusion,
    )

    reponse_brute = llm.invoke(prompt_final)

    print("📥 Réponse reçue, parsing JSON...")

    try:
        debut_json = reponse_brute.find("{")
        fin_json = reponse_brute.rfind("}") + 1
        json_propre = reponse_brute[debut_json:fin_json]
        donnees = json.loads(json_propre)

        # Normalisation défensive : le LLM ne respecte pas toujours le
        # schéma demandé (ex: "incoherences" renvoyé comme une liste de
        # dicts {"chapitre1": ..., "chapitre2": ...} au lieu d'une liste
        # de strings). On force chaque élément de chaque liste en texte
        # AVANT tout filtrage/traitement, plutôt que de supposer que le
        # JSON est bien formé — évite un crash du type
        # "'dict' object has no attribute 'lower'" et rend l'agent
        # robuste aux variations de formulation du LLM.
        def _normaliser_en_str(item) -> str:
            if isinstance(item, str):
                return item
            if isinstance(item, dict):
                return " / ".join(f"{k} : {v}" for k, v in item.items())
            return str(item)

        for champ in ("erreurs", "points_forts", "incoherences", "hors_sujet"):
            if champ in donnees and isinstance(donnees[champ], list):
                donnees[champ] = [_normaliser_en_str(it) for it in donnees[champ]]

        # Filtre 1 (hérité v1, étendu) : les sections normales
        # (remerciements, dédicaces, sommaire, page de garde,
        # bibliographie...) ne doivent jamais être signalées comme
        # problématiques — ni dans "hors_sujet" (cas d'origine), ni en
        # se glissant dans "erreurs"/"incoherences" pour contourner la
        # règle (ex: "les remerciements sont trop longs, hors sujet").
        # Le prompt l'interdit déjà, mais on le vérifie aussi côté code
        # pour ne pas dépendre uniquement du LLM sur ce point.
        sections_normales = [
            "remerciement", "dédicace", "dedicace",
            "sommaire", "table des matières", "page de garde",
            "bibliographie", "abstract", "résumé",
        ]

        def _sans_sections_normales(items: list[str]) -> list[str]:
            return [it for it in items if not any(mot in it.lower() for mot in sections_normales)]

        # Filtre 1ter : rejette les jugements de pertinence/adéquation au
        # sujet déguisés dans "erreurs"/"incoherences" au lieu de passer
        # par "hors_sujet" — le prompt l'interdit déjà explicitement,
        # mais le LLM contourne régulièrement cette règle en reformulant
        # ("ne traite pas directement la problématique", "s'éloigne du
        # sujet", etc.). Ce jugement doit UNIQUEMENT vivre dans
        # "hors_sujet", où il est vérifié par embeddings — s'il apparaît
        # ailleurs, on le retire plutôt que de laisser un jugement de
        # pertinence non vérifié peser sur le score.
        MOTIFS_JUGEMENT_PERTINENCE = [
            "hors sujet", "hors-sujet",
            "ne traite pas", "ne traitent pas",
            "ne répond pas à la problématique", "ne répondent pas à la problématique",
            "ne répond pas au sujet",
            "s'éloigne du sujet", "s'éloignent du sujet",
            "sans rapport avec le sujet", "sans lien avec le sujet",
            "pas pertinent par rapport au sujet", "pas pertinents par rapport au sujet",
            "ne concerne pas le sujet", "ne concernent pas le sujet",
        ]

        def _sans_jugement_pertinence(items: list[str]) -> list[str]:
            return [it for it in items if not any(mot in it.lower() for mot in MOTIFS_JUGEMENT_PERTINENCE)]

        # Filtre 1bis : rejette les mentions d'un numéro de section qui
        # n'existe pas réellement dans le découpage (ex: "la section 70"
        # alors que le rapport n'en compte que 51) — hallucination
        # classique du LLM sur les références précises. On ne peut pas
        # vérifier les titres de chapitre libres, mais les références
        # numériques explicites sont, elles, vérifiables directement.
        nb_sections_totales = len(sections)

        def _reference_section_inexistante(texte: str) -> bool:
            for numero in re.findall(r'(?:section|chapitre)\s+n?°?\s*(\d+)', texte, re.IGNORECASE):
                if int(numero) > nb_sections_totales:
                    return True
            return False

        def _sans_sections_inexistantes(items: list[str]) -> list[str]:
            return [it for it in items if not _reference_section_inexistante(it)]

        hors_sujet_bruts = donnees.get("hors_sujet", [])
        hors_sujet_filtres = _sans_sections_normales(hors_sujet_bruts)

        erreurs_filtrees = _sans_sections_inexistantes(_sans_jugement_pertinence(_sans_sections_normales(donnees.get("erreurs", []))))
        incoherences_filtrees = _sans_sections_inexistantes(_sans_jugement_pertinence(_sans_sections_normales(donnees.get("incoherences", []))))
        nb_normales_retirees = (
            len(donnees.get("erreurs", [])) - len(erreurs_filtrees)
            + len(donnees.get("incoherences", [])) - len(incoherences_filtrees)
        )
        if nb_normales_retirees:
            print(f"   🧹 {nb_normales_retirees} problème(s) retiré(s) d'erreurs/incohérences "
                  f"(section normale, jugement de pertinence déguisé, ou section inexistante).")
        donnees["erreurs"] = erreurs_filtrees
        donnees["incoherences"] = incoherences_filtrees

        # Filtre 2 (nouveau) : anti-hallucination via embeddings
        nb_avant_filtre2 = len(hors_sujet_filtres)
        hors_sujet_filtres = [
            hs for hs in hors_sujet_filtres
            if not _est_hors_sujet_non_confirme(hs, candidats)
        ]
        nb_rejetes = nb_avant_filtre2 - len(hors_sujet_filtres)
        if nb_rejetes:
            print(f"   🧹 {nb_rejetes} 'hors sujet' halluciné(s) retiré(s) (non confirmé par l'analyse sémantique).")

        donnees["hors_sujet"] = hors_sujet_filtres

        # Score recalculé de façon déterministe
        score, priorite = _recalculer_score_et_priorite(
            nb_erreurs=len(donnees.get("erreurs", [])),
            nb_incoherences=len(donnees.get("incoherences", [])),
            nb_hors_sujet=len(hors_sujet_filtres),
        )
        donnees["score"] = score
        donnees["priorite"] = priorite
        donnees["nombre_erreurs"] = len(donnees.get("erreurs", []))

        # Le "resume" est un champ de texte libre du LLM, jamais passé
        # dans les filtres ci-dessus (qui ne s'appliquent qu'aux
        # listes) — il peut donc, lui aussi, mentionner une section
        # normale interdite (ex: "des dédicaces trop longues"). Comme
        # on ne peut pas "nettoyer" une phrase libre sans un nouvel
        # appel LLM, on la remplace par un résumé généré de façon
        # déterministe à partir du score dans ce cas précis.
        resume_llm = donnees.get("resume", "") or ""
        if any(mot in resume_llm.lower() for mot in sections_normales):
            print("   🧹 Résumé reformulé (mentionnait une section normale interdite).")
            if priorite == "haute":
                donnees["resume"] = "Le rapport présente des problèmes de fond importants à corriger."
            elif priorite == "moyenne":
                donnees["resume"] = "Le rapport est globalement correct mais nécessite quelques corrections."
            else:
                donnees["resume"] = "Le rapport est de bonne qualité, sans problème majeur détecté."

        resultat = ResultatContenu(**donnees)
        return resultat

    except Exception as e:
        print(f"⚠️ Erreur parsing JSON : {e}")
        print(f"Réponse brute : {reponse_brute}")
        return ResultatContenu(
            score=0,
            priorite="haute",
            nombre_erreurs=0,
            erreurs=["Erreur d'analyse - réessayer"],
            points_forts=[],
            incoherences=[],
            hors_sujet=[],
            resume="Impossible d'analyser le contenu",
        )


# ── 8. Test direct ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_contenu(texte)

    print("\n" + "=" * 50)
    print("📊 RÉSULTAT DE L'AGENT CONTENU")
    print("=" * 50)
    print(f"🎯 Score              : {resultat.score}/10")
    print(f"⚡ Priorité           : {resultat.priorite}")
    print(f"❌ Nb problèmes       : {resultat.nombre_erreurs}")
    print(f"📝 Résumé             : {resultat.resume}")

    print(f"\n✅ Points forts :")
    if resultat.points_forts:
        for i, point in enumerate(resultat.points_forts, 1):
            print(f"   {i}. {point}")
    else:
        print("   Aucun point fort détecté")

    print(f"\n🔎 Problèmes de contenu :")
    if resultat.erreurs:
        for i, erreur in enumerate(resultat.erreurs, 1):
            print(f"   {i}. {erreur}")
    else:
        print("   ✅ Aucun problème détecté !")

    print(f"\n⚡ Incohérences détectées :")
    if resultat.incoherences:
        for i, inc in enumerate(resultat.incoherences, 1):
            print(f"   {i}. {inc}")
    else:
        print("   ✅ Aucune incohérence !")

    print(f"\n🚫 Parties hors sujet :")
    if resultat.hors_sujet:
        for i, hs in enumerate(resultat.hors_sujet, 1):
            print(f"   {i}. {hs}")
    else:
        print("   ✅ Tout est en rapport avec le sujet !")