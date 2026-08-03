"""
Assistant conversationnel — chatbot avec tool calling.

Principe : le LLM ne répond JAMAIS de mémoire à une question précise.
Il doit d'abord appeler l'outil pertinent (recherche RAG ou agent
d'analyse déjà construit), puis REFORMULER le résultat en français
naturel. Le LLM ne fait ici que de la mise en forme, jamais du jugement
autonome — la fiabilité vient des outils (RAG + agents déterministes
déjà testés), pas du LLM lui-même.

Deux familles d'outils :
  1. Outils RAG (connaissances générales) : consultent les collections
     Chroma déjà construites (biblio_apa7, grille_evaluation_pfe,
     structure_<institution>).
  2. Outils "agent" (analyse du rapport précis de l'utilisateur) :
     appellent directement agent_biblio.py, agent_langue.py,
     agent_contenu.py, agent_structure.py — les mêmes fonctions déjà
     testées et validées, jamais une nouvelle logique de jugement.

IMPORTANT sur report_id : le texte du rapport n'est JAMAIS un paramètre
que le LLM manipule lui-même (il pourrait l'halluciner ou le tronquer).
Il est capturé par fermeture (closure) dans construire_outils(), à
partir du contexte réel de la conversation côté serveur.
"""
import re

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage

from config import LLM_MODEL, LLM_TEMPERATURE, LLM_NUM_CTX, POIDS_AGENTS
from utils import rag
from agents.agent_biblio import analyser_bibliographie
from agents.agent_langue import analyser_langue
from agents.agent_contenu import analyser_contenu
from agents.agent_structure import analyser_structure

# Détection de langue optionnelle mais bien plus fiable qu'une simple
# heuristique de mots-clés sur un message court : dégradation propre si
# le paquet n'est pas installé (pip install langdetect), même logique
# que pyspellchecker dans agent_langue.py.
try:
    from langdetect import detect as _detect_langue_lib, DetectorFactory
    DetectorFactory.seed = 0  # résultats reproductibles d'un run à l'autre
except ImportError:
    _detect_langue_lib = None
    print("   ⚠️  langdetect indisponible → détection de langue du chat en mode "
          "heuristique dégradée (pip install langdetect pour une meilleure précision)")

# Résolution du NOM COMPLET d'une langue à partir de son code ISO 639-1,
# pour N'IMPORTE QUELLE langue reconnue par langdetect (55+ langues) —
# pas seulement les 6 couvertes historiquement par NOMS_LANGUES ci-dessous.
# Dégradation propre si le paquet n'est pas installé : on retombe sur le
# code ISO brut (moins lisible pour le LLM, mais jamais bloquant).
try:
    from langcodes import Language as _LangCodes
except ImportError:
    _LangCodes = None
    print("   ⚠️  langcodes indisponible → nom complet des langues rares non résolu "
          "(pip install langcodes pour un rappel de langue plus lisible par le LLM)")


MAX_ITERATIONS_OUTILS = 5  # garde-fou contre une boucle d'appels d'outils infinie

# ── BUG 1 : langue de réponse non fiable ────────────────────────
# La RÈGLE 1 du prompt système demandait déjà au LLM de répondre dans la
# langue du message ("hi" -> anglais), mais un LLM local (llama3.1) ne
# suit pas cette instruction à 100% du temps (cas observé : "hi" ->
# réponse en français). Comme pour les agents d'analyse, on n'accorde
# donc pas une confiance aveugle au LLM sur une règle stricte : on
# détecte la langue nous-mêmes, en code, et on le rappelle explicitement
# au LLM à CE tour précis (pas seulement dans le prompt système général).
NOMS_LANGUES = {
    "fr": "français",
    "en": "anglais",
    "ar": "arabe",
    "es": "espagnol",
    "de": "allemand",
    "it": "italien",
}

_MOTS_FRANCAIS_COURANTS = {
    "je", "tu", "il", "elle", "nous", "vous", "ils", "le", "la", "les",
    "un", "une", "des", "de", "du", "et", "est", "que", "qui", "pour",
    "veut", "peux", "peut", "bonjour", "salut", "merci", "verifie",
    "vérifie", "rapport", "mon", "ma", "mes", "comment", "quelle",
}
_MOTS_ANGLAIS_COURANTS = {
    "i", "you", "he", "she", "we", "they", "the", "a", "an", "and",
    "is", "are", "that", "who", "for", "want", "can", "hello", "hi",
    "hey", "thanks", "check", "report", "my", "how", "what", "please",
}


def _nom_langue_complet(code_iso: str) -> str:
    """
    Convertit un code ISO 639-1 (ex: "ja", "pt", "de") en nom de langue
    complet et lisible pour le LLM (ex: "japonais", "portugais",
    "allemand") — pour N'IMPORTE QUELLE langue détectée par langdetect,
    pas seulement les 6 couvertes par NOMS_LANGUES.

    Le rappel de langue injecté dans le prompt système est beaucoup plus
    fiable pour le LLM quand il reçoit "japonais" plutôt que le code brut
    "ja", qui peut être ignoré ou mal interprété.

    Repli sur NOMS_LANGUES d'abord (pas d'appel externe nécessaire pour
    les langues les plus fréquentes), puis sur langcodes si disponible,
    puis sur le code ISO brut en tout dernier recours — jamais bloquant.
    """
    if code_iso in NOMS_LANGUES:
        return NOMS_LANGUES[code_iso]
    if _LangCodes is not None:
        try:
            nom = _LangCodes.get(code_iso).display_name("fr")
            if nom:
                return nom
        except Exception:
            pass  # code non reconnu par langcodes -> repli code brut
    return code_iso


LONGUEUR_MIN_LANGDETECT = 20  # caractères


def detecter_langue_message(message: str) -> str:
    """
    Détecte la langue du message de l'utilisateur de façon déterministe,
    pour ne plus dépendre uniquement de la capacité du LLM à suivre la
    RÈGLE 1 du prompt système (faille observée : "hi" -> réponse en
    français). Utilise langdetect si disponible (couvre 55+ langues, nom
    complet résolu via _nom_langue_complet) ; sinon, repli sur une
    heuristique de mots-clés fr/en (suffisant pour des messages de chat
    courts, contrairement à une détection de langue de document entier).

    BUG CORRIGÉ : langdetect est réputé peu fiable sur des messages COURTS
    et ambigus (cas observé en prod : "check my" — clairement anglais vu
    les deux mots — classé à tort comme français par langdetect, alors que
    l'heuristique fr/en aurait tranché correctement). On ne fait donc plus
    confiance aveuglément à langdetect sur un message court quand
    l'heuristique fr/en donne elle-même un signal net et non ambigu : dans
    ce cas précis, l'heuristique (déterministe, basée sur des mots connus)
    est privilégiée. langdetect garde la priorité sur les messages assez
    longs (>= LONGUEUR_MIN_LANGDETECT caractères, plus fiable), ou quand
    l'heuristique fr/en ne reconnaît aucun mot (signal nul des deux côtés
    — ex: une langue tierce comme le japonais ou l'arabe).

    Retourne un nom de langue en toutes lettres directement injectable
    dans une instruction ("réponds en {langue}"), ou le code ISO brut en
    tout dernier recours si ni NOMS_LANGUES ni langcodes ne le résolvent.
    """
    message = (message or "").strip()
    if not message:
        return "français"

    mots = re.findall(r"[a-zàâäéèêëïîôöùûüç']+", message.lower())
    score_fr = sum(1 for m in mots if m in _MOTS_FRANCAIS_COURANTS)
    score_en = sum(1 for m in mots if m in _MOTS_ANGLAIS_COURANTS)
    heuristique_confiante = score_fr != score_en  # un signal net d'un côté

    message_court = len(message) < LONGUEUR_MIN_LANGDETECT

    # Sur un message COURT où l'heuristique fr/en est confiante, on lui
    # fait confiance directement, sans même solliciter langdetect —
    # c'est exactement le cas qui a échoué en prod ("check my").
    if message_court and heuristique_confiante:
        return "anglais" if score_en > score_fr else "français"

    if _detect_langue_lib is not None:
        try:
            code = _detect_langue_lib(message)
            return _nom_langue_complet(code)
        except Exception:
            pass  # message trop court/ambigu pour langdetect -> repli heuristique

    if score_en > score_fr:
        return "anglais"
    return "français"  # par défaut / égalité, comportement historique


# ── BUG 2 : réponse vague quand aucun rapport n'est chargé ─────
# Le tool renvoie ce marqueur exact quand aucun rapport n'est chargé
# (voir chaque "analyser_..._du_rapport" dans construire_outils). Avant
# ce correctif, le LLM reformulait ce résultat lui-même (RÈGLE 3) de
# façon parfois trop vague ("pose-moi une question sur..." sans jamais
# mentionner clairement le bouton d'upload). On court-circuite donc
# désormais le LLM sur ce cas précis : réponse déterministe, toujours
# claire, et dans la langue détectée du message.
MARQUEUR_AUCUN_RAPPORT = "Aucun rapport n'est actuellement chargé par l'utilisateur."

# BUG 10 (nouveau) : marqueur distinct pour un échec TECHNIQUE interne à
# un agent (exception dans agent_structure.py / agent_biblio.py / etc.),
# par opposition à "aucun rapport chargé". Cas réel observé : l'outil est
# bien appelé, l'agent commence son travail (logs de progression
# affichés), mais une exception survient avant la fin — auparavant, le
# message d'erreur brut ("Erreur lors de l'exécution de l'outil : ...")
# atteignait le LLM comme un ToolMessage normal, qui pouvait alors
# produire n'importe quoi en réponse (dont un score fabriqué, intercepté
# par le garde-fou BUG 6/8, mais sans jamais dire clairement à
# l'utilisateur qu'il s'agit d'un échec technique plutôt que d'un vrai
# résultat). Avec ce marqueur, le cas est court-circuité comme
# MARQUEUR_AUCUN_RAPPORT : réponse sûre, déterministe, hors historique.
MARQUEUR_ERREUR_ANALYSE = "ERREUR_TECHNIQUE_ANALYSE:"

MESSAGE_ERREUR_ANALYSE = {
    "français": (
        "Une erreur technique est survenue pendant l'analyse de ton "
        "rapport — ce n'est pas un problème avec ton rapport lui-même, "
        "mais avec l'outil d'analyse. Réessaie dans un instant ; si "
        "l'erreur persiste, ça vaut le coup de vérifier les logs du "
        "serveur pour comprendre la cause exacte."
    ),
    "anglais": (
        "A technical error occurred while analyzing your report — this "
        "isn't an issue with your report itself, but with the analysis "
        "tool. Try again in a moment; if it keeps happening, it's worth "
        "checking the server logs to find the exact cause."
    ),
}

SUJET_PAR_OUTIL = {
    "analyser_biblio_du_rapport": {"français": "ta bibliographie", "anglais": "your bibliography"},
    "analyser_langue_du_rapport": {"français": "la langue de ton rapport", "anglais": "your report's language"},
    "analyser_contenu_du_rapport": {"français": "le contenu de ton rapport", "anglais": "your report's content"},
    "analyser_structure_du_rapport": {"français": "la structure de ton rapport", "anglais": "your report's structure"},
}

MESSAGE_AUCUN_RAPPORT = {
    "français": (
        "Je n'ai pas encore ton rapport pour vérifier {sujet}. "
        "Clique sur le bouton 📎 pour déposer ton rapport PFE au format PDF, "
        "puis repose-moi ta question — je pourrai le vérifier directement."
    ),
    "anglais": (
        "I don't have your report yet to check {sujet}. "
        "Click the 📎 button to upload your final-year project report as a PDF, "
        "then ask me again — I'll be able to check it right away."
    ),
}


def _message_canne_aucun_rapport(nom_outil: str, langue: str) -> str:
    """Construit le message d'invite à l'upload, dans la langue détectée
    du message (repli sur le français si la langue n'a pas de gabarit)."""
    sujets = SUJET_PAR_OUTIL.get(nom_outil, {"français": "ton rapport", "anglais": "your report"})
    sujet = sujets.get(langue, sujets["français"])
    gabarit = MESSAGE_AUCUN_RAPPORT.get(langue, MESSAGE_AUCUN_RAPPORT["français"])
    return gabarit.format(sujet=sujet)


# ── BUG 3 (suite du bug 1) : "hi" classé HORS-SUJET au lieu de POLITESSE,
# et langue toujours ignorée sur ce cas ────────────────────────────────
# Observé en pratique : sur un message aussi court ("hi"), llama3.1
# applique parfois la RÈGLE 5 (hors-sujet) au lieu de la RÈGLE 1
# (politesse) qui a pourtant explicitement priorité absolue dans le
# prompt — et ignore même le rappel de langue. Une salutation pure ne
# nécessite AUCUN raisonnement : on la détecte et on y répond nous-mêmes,
# sans jamais solliciter le LLM sur ce cas, pour une fiabilité de 100%.
def _distance_levenshtein(a: str, b: str) -> int:
    """Distance d'édition simple, sans dépendance externe — tolère les
    fautes de frappe usuelles ("heello", "helo", "slt"...)."""
    if a == b:
        return 0
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    precedent = list(range(n + 1))
    for i, ca in enumerate(a, 1):
        courant = [i] + [0] * n
        for j, cb in enumerate(b, 1):
            cout = 0 if ca == cb else 1
            courant[j] = min(precedent[j] + 1, courant[j - 1] + 1, precedent[j - 1] + cout)
        precedent = courant
    return precedent[n]


MOTS_SALUTATION_FRANCAIS = {
    "salut", "salu", "bonjour", "bonsoir", "bjr", "slt", "cc", "coucou",
    "merci", "mrc", "beaucoup", "au", "revoir", "bye", "ça", "ca", "va",
    "vas", "comment", "tu", "vous", "allez",
}
MOTS_SALUTATION_ANGLAIS = {
    "hello", "hi", "hey", "yo", "thanks", "thank", "you", "thx", "bye",
    "goodbye", "good", "morning", "evening", "how", "are", "doing",
    "what's", "whats", "up",
}


def _mot_reconnu(mot: str, ensemble: set) -> bool:
    """Un mot est reconnu s'il correspond exactement, ou à une faute de
    frappe proche (distance tolérée proportionnelle à la longueur du mot),
    à l'un des mots de l'ensemble de politesse."""
    for ref in ensemble:
        seuil = max(1, len(ref) // 4)
        if _distance_levenshtein(mot, ref) <= seuil:
            return True
    return False


def detecter_salutation_pure(message: str) -> str | None:
    """
    Détecte si le message est UNIQUEMENT une politesse simple (RÈGLE 1),
    et renvoie directement la langue de réponse à utiliser — SANS jamais
    passer par le LLM. Si UN SEUL mot du message n'est pas reconnu comme
    de la politesse (ex: "salut vérifie ma bibliographie"), on renvoie
    None : ce n'est pas une salutation pure, la RÈGLE 2/5/etc. normale
    (via le LLM) doit s'appliquer, comme le prompt système le précise
    déjà pour les "messages mixtes".
    """
    texte = (message or "").strip()
    if not texte or len(texte) > 40:
        return None

    mots = re.findall(r"[a-zà-öø-ÿ']+", texte.lower())
    if not mots:
        return None

    score_fr = sum(1 for m in mots if _mot_reconnu(m, MOTS_SALUTATION_FRANCAIS))
    score_en = sum(1 for m in mots if _mot_reconnu(m, MOTS_SALUTATION_ANGLAIS))

    # Chaque mot doit être reconnu dans AU MOINS une des deux langues,
    # sinon le message contient autre chose qu'une politesse.
    tous_reconnus = all(
        _mot_reconnu(m, MOTS_SALUTATION_FRANCAIS) or _mot_reconnu(m, MOTS_SALUTATION_ANGLAIS)
        for m in mots
    )
    if not tous_reconnus:
        return None

    return "anglais" if score_en > score_fr else "français"


# ── BUG 8/9 : routage d'intention TOTALEMENT déterministe pour les 4
# analyses de rapport ────────────────────────────────────────────────
# Cas réel observé (le plus grave de la série) : même sur un message
# SANS LA MOINDRE AMBIGUÏTÉ ("vérifier la structure de mon rapport pfe"),
# une fois le rapport chargé, le LLM a encore échoué à appeler le bon
# outil (mon garde-fou BUG 6/8 a heureusement intercepté la fabrication
# avant affichage, mais l'échec de routage lui-même persiste). Un
# renforcement de prompt supplémentaire ne peut plus être la solution :
# on retire donc complètement au LLM la décision "quel outil appeler"
# pour ces 4 intentions précises, dès qu'un signal textuel suffisant est
# présent ET qu'un rapport est chargé — exactement la même philosophie
# que detecter_salutation_pure ci-dessus (déterministe, jamais soumis au
# jugement du LLM), appliquée ici au routage d'outil plutôt qu'à la
# politesse.
MOTS_CLES_STRUCTURE = {
    # Français
    "structure", "chapitre", "chapitres", "sommaire", "plan",
    "organisation", "organisation du rapport", "section", "sections",
    "titre", "titres", "introduction", "conclusion", "table des matières",

    # Anglais
    "structure", "chapter", "chapters", "outline", "table of contents",
    "toc", "organization", "organisation", "layout", "report structure",
    "section", "sections", "heading", "headings",
    "introduction", "conclusion",
}

MOTS_CLES_BIBLIO = {
    # Français
    "bibliographie", "biblio", "référence", "références",
    "reference", "references", "citation", "citations",
    "webographie", "source", "sources",

    # Anglais
    "bibliography", "reference", "references",
    "citation", "citations", "citing", "cite",
    "source", "sources", "works cited",
    "reference list", "apa", "apa7", "apa 7",
    "harvard", "ieee", "mla",
}

MOTS_CLES_LANGUE = {
    # Français
    "langue", "style", "faute", "fautes",
    "grammaire", "orthographe", "anglicisme", "anglicismes",
    "syntaxe", "ponctuation", "vocabulaire",
    "reformulation", "lisibilité", "clarté",

    # Anglais
    "language", "grammar", "grammatical",
    "spelling", "typo", "typos",
    "style", "writing", "writing style",
    "english", "french", "anglicism", "anglicisms",
    "punctuation", "syntax", "vocabulary",
    "readability", "clarity", "rewrite", "rephrase",
}

MOTS_CLES_CONTENU = {
    # Français
    "contenu", "pertinence", "cohérence", "coherence",
    "hors sujet", "qualité", "qualite",
    "analyse", "explication", "discussion",
    "objectif", "résultat", "resultat",
    "méthodologie", "methodologie",
    "conclusion",

    # Anglais
    "content", "relevance", "relevant",
    "coherence", "consistency",
    "quality", "analysis",
    "explanation", "discussion",
    "objective", "goal", "aim",
    "result", "results",
    "methodology", "conclusion",
    "off-topic", "topic",
}

# Signal qu'il s'agit bien de SON rapport (pas d'une question générale
# type "quelle structure adopter pour un rapport PFE ?", qui doit rester
# une question RAG générique traitée normalement par le LLM/chercher_...).
MOTS_SIGNAL_MON_RAPPORT = {"mon", "ma", "mes", "my", "rapport", "report", "pfe"}

_OUTIL_PAR_INTENTION = {
    "structure": "analyser_structure_du_rapport",
    "biblio": "analyser_biblio_du_rapport",
    "langue": "analyser_langue_du_rapport",
    "contenu": "analyser_contenu_du_rapport",
}


def detecter_intention_analyse_rapport(message: str) -> str | None:
    """
    Détection déterministe (aucun LLM impliqué) d'une intention claire de
    faire analyser SON PROPRE rapport sur l'un des 4 axes. Exige à la
    fois un mot-clé de catégorie (structure/biblio/langue/contenu) ET un
    signal de possession/rapport ("mon", "ma", "my", "rapport"...) —
    pour ne jamais capturer une vraie question générale de connaissances
    (ex: "quelle structure attendue pour un rapport PFE ?", qui doit
    continuer à passer par chercher_exigence_structure via le LLM).

    Retourne "structure" / "biblio" / "langue" / "contenu" si un match
    clair est trouvé, sinon None (le LLM garde la main normalement).
    """
    texte = (message or "").lower()
    mots = set(re.findall(r"[a-zà-öø-ÿ']+", texte))

    if not (mots & MOTS_SIGNAL_MON_RAPPORT):
        return None

    if mots & MOTS_CLES_STRUCTURE:
        return "structure"
    if mots & MOTS_CLES_BIBLIO:
        return "biblio"
    if mots & MOTS_CLES_LANGUE:
        return "langue"
    if mots & MOTS_CLES_CONTENU:
        return "contenu"
    return None

# ── Routage déterministe pour une demande de vérification COMPLÈTE ──
# Symétrique au routage par axe unique ci-dessus, mais pour "vérifie
# tous les axes de mon rapport" — sans ça, ce type de demande retombe
# sur le LLM, qui n'appelle alors qu'UN SEUL outil au lieu des 4
# attendus (cas réel observé : "vérifier tous" avec rapport chargé n'a
# déclenché que l'agent bibliographie).
MOTS_CLES_VERBE_VERIFICATION = {
    "vérifie", "verifie", "vérifier", "verifier", "check", "analyse",
    "analyser", "évalue", "evalue", "évaluer", "evaluer",
}
MOTS_CLES_TOUS_AXES = {
    "tous", "toutes", "tout", "entier", "entière", "entiere", "complet",
    "complète", "complete", "ensemble", "everything",
    # Ajout : formulations naturelles pour demander une note globale
    # (surtout en anglais) — cas réel observé : "check the total of this
    # report" ne matchait aucun mot de cette liste ("total" en était
    # absent), donc ni detecter_intention_tous_les_axes ni
    # detecter_intention_analyse_rapport (aucun mot-clé d'axe précis non
    # plus) ne se déclenchaient -> la décision retombait entièrement sur
    # le LLM, qui a improvisé en appelant l'outil bibliographie seul.
    "total", "totale", "totaux", "overall", "global", "globale",
    "globalement", "note", "score",
}

def _contient_mot_cle_categorie_specifique(message: str) -> bool:
    """Vrai si le message contient déjà un mot-clé d'un axe précis
    (structure/biblio/langue/contenu) — utilisé pour ne PAS déclencher
    'tous les axes' sur un message comme 'vérifie toute ma
    bibliographie', qui vise un seul axe malgré le mot 'toute'."""
    texte = (message or "").lower()
    mots = set(re.findall(r"[a-zà-öø-ÿ']+", texte))
    return bool(
        (mots & MOTS_CLES_STRUCTURE)
        or (mots & MOTS_CLES_BIBLIO)
        or (mots & MOTS_CLES_LANGUE)
        or (mots & MOTS_CLES_CONTENU)
    )


def detecter_intention_tous_les_axes(message: str) -> bool:
    """
    Détection déterministe d'une demande de vérification COMPLÈTE du
    rapport (les 4 axes), plutôt qu'un seul axe précis — ex: "vérifier
    tous", "check everything", "analyse complète de mon rapport".
    Exige un verbe de vérification ET un mot "tous/tout", et rejette
    si un mot-clé d'axe précis est aussi présent (voir ci-dessus).
    """
    texte = (message or "").lower()
    mots = set(re.findall(r"[a-zà-öø-ÿ']+", texte))
    a_verbe = bool(mots & MOTS_CLES_VERBE_VERIFICATION)
    a_tous = bool(mots & MOTS_CLES_TOUS_AXES)
    if not (a_verbe and a_tous):
        return False
    if _contient_mot_cle_categorie_specifique(message):
        return False
    return True

def detecter_intention_verification_generique(message: str) -> bool:
    """
    Détection déterministe d'une demande de vérification du rapport
    SANS axe précisé et SANS mot "tous" explicite (ex: "check my
    report", "vérifie mon rapport", "peux-tu contrôler mon PFE ?").

    Cas réel observé : livré au LLM, ce type de message ambigu se
    voyait répondre par UN SEUL axe (structure, sans qu'aucune règle ne
    le justifie précisément), sans jamais informer l'utilisateur que
    les 3 autres axes n'avaient pas été vérifiés du tout — trompeur,
    puisque "check my report" ne précise aucun axe en particulier.
    Le choix le plus sûr dans ce cas d'ambiguïté totale est de lancer
    les 4 axes plutôt que d'en deviner un seul.

    Exige un verbe de vérification ET un signal de possession du
    rapport (mon/ma/my/rapport/report/pfe), et rejette si un mot-clé
    d'axe précis ou de "tous" est déjà présent (ces cas sont gérés par
    les fonctions dédiées ci-dessus, qui restent prioritaires).
    """
    texte = (message or "").lower()
    mots = set(re.findall(r"[a-zà-öø-ÿ']+", texte))
    a_verbe = bool(mots & MOTS_CLES_VERBE_VERIFICATION)
    a_signal_rapport = bool(mots & MOTS_SIGNAL_MON_RAPPORT)
    if not (a_verbe and a_signal_rapport):
        return False
    if _contient_mot_cle_categorie_specifique(message):
        return False
    if mots & MOTS_CLES_TOUS_AXES:
        return False  # déjà couvert par detecter_intention_tous_les_axes
    return True
MESSAGE_AUCUN_RAPPORT_TOUS_AXES = {
    "français": (
        "Je n'ai pas encore ton rapport pour faire l'analyse complète. "
        "Clique sur le bouton 📎 pour déposer ton rapport PFE au format PDF, "
        "puis repose-moi ta question — je pourrai le vérifier directement."
    ),
    "anglais": (
        "I don't have your report yet to run the full analysis. "
        "Click the 📎 button to upload your final-year project report as a PDF, "
        "then ask me again — I'll be able to check it right away."
    ),
}

LIBELLES_AGENTS = {
    "structure": {"français": "Structure", "anglais": "Structure"},
    "biblio": {"français": "Bibliographie", "anglais": "Bibliography"},
    "langue": {"français": "Langue et style", "anglais": "Language and style"},
    "contenu": {"français": "Contenu", "anglais": "Content"},
}

LIBELLES_TOUS_AXES = {
    "français": {
        "intro": "Voici l'analyse complète de ton rapport :",
        "note_globale": "Note globale",
        "note": "Note",
        "erreurs_detectees": "Erreurs détectées",
        "aucune_erreur": "Aucun problème détecté, bravo !",
    },
    "anglais": {
        "intro": "Here's the full analysis of your report:",
        "note_globale": "Overall score",
        "note": "Score",
        "erreurs_detectees": "Errors detected",
        "aucune_erreur": "No problems detected, well done!",
    },
}


LIBELLES_CHAMPS_SUPPL_TOUS_AXES = {
    "français": {
        "hors_sujet": "Parties hors sujet",
        "incoherences": "Incohérences relevées",
        "anglicismes": "Anglicismes relevés",
        "style_non_academique": "Style non académique",
    },
    "anglais": {
        "hors_sujet": "Off-topic parts",
        "incoherences": "Inconsistencies found",
        "anglicismes": "Anglicisms found",
        "style_non_academique": "Non-academic style",
    },
}


def _formater_analyse_tous_axes(langue: str, resultats: dict) -> str:
    """
    Construit la réponse d'une analyse COMPLÈTE (les 4 axes) directement
    à partir des résultats structurés de chaque agent, sans repasser
    par une synthèse libre du LLM — voir BUG 7.

    Affiche aussi les champs additionnels propres à certains agents
    (hors_sujet/incoherences pour contenu, anglicismes/style_non_academique
    pour langue) : sans ça, un problème réellement détecté par l'agent
    (ex: une section hors sujet) restait invisible dans cette réponse,
    alors qu'il est bien présent dans le résultat structuré retourné par
    l'agent — c'est le formatage qui l'omettait, pas la détection.
    """
    libelles = LIBELLES_TOUS_AXES.get(langue, LIBELLES_TOUS_AXES["français"])
    libelles_champs = LIBELLES_CHAMPS_SUPPL_TOUS_AXES.get(langue, LIBELLES_CHAMPS_SUPPL_TOUS_AXES["français"])

    score_global = sum(
        getattr(resultats[cle], "score", 0) * poids
        for cle, poids in POIDS_AGENTS.items()
        if cle in resultats
    )
    score_global = round(score_global, 1)

    lignes = [libelles["intro"], "", f"**{libelles['note_globale']} : {score_global}/10**", ""]

    for cle in ("structure", "biblio", "langue", "contenu"):
        resultat = resultats.get(cle)
        if resultat is None:
            continue
        nom_agent = LIBELLES_AGENTS[cle].get(langue, LIBELLES_AGENTS[cle]["français"])
        lignes.append(f"### {nom_agent}")
        lignes.append(f"**{libelles['note']} : {resultat.score}/10**")

        erreurs = list(resultat.sections_manquantes) if cle == "structure" else list(resultat.erreurs)
        if erreurs:
            lignes.append(f"**{libelles['erreurs_detectees']} :**")
            lignes.extend(f"- {e}" for e in erreurs)
        else:
            lignes.append(f"**{libelles['aucune_erreur']}**")

        for champ in ("incoherences", "hors_sujet", "anglicismes", "style_non_academique"):
            valeurs = getattr(resultat, champ, None)
            if valeurs:
                lignes.append(f"**{libelles_champs[champ]} :**")
                lignes.extend(f"- {v}" for v in valeurs)

        if getattr(resultat, "resume", None):
            lignes.append(resultat.resume)
        lignes.append("")

    return "\n".join(lignes).strip()
MESSAGE_SALUTATION = {
    "français": "Salut ! Comment puis-je t'aider aujourd'hui ?",
    "anglais": "Hi! How can I help you today?",
}

# ── BUG 6 (le plus grave) : analyse ENTIÈREMENT fabriquée, SANS appel
# d'outil du tout ───────────────────────────────────────────────────
# Cas réel observé : page fraîchement ouverte, AUCUN rapport chargé nulle
# part (confirmé), message ambigu ("check my") -> le LLM a répondu
# directement (aucun tool_call dans reponse.tool_calls) avec une fausse
# analyse de structure complète (score "8/10", liste d'erreurs inventées
# comme une "dédicace non mentionnée"). RÈGLE 4bis interdit déjà
# explicitement ce comportement dans le prompt, mais un prompt seul ne
# PEUT PAS garantir qu'un LLM de 8B ne l'ignore jamais — la seule
# protection fiable est un filet de sécurité en CODE, indépendant du LLM,
# basé sur une vérité connue avec certitude côté serveur : si
# texte_rapport est None, AUCUNE analyse chiffrée n'est légitime, peu
# importe ce que le LLM a répondu ou prétend avoir vérifié.
#
# Le motif "X/10" est un signal fort et peu susceptible de faux positif :
# une vraie réponse RAG sur une règle générale (pas une analyse d'un
# rapport précis) n'a normalement aucune raison de contenir un score sur
# 10 dans ce format.
_MOTIF_SCORE_ANALYSE = re.compile(r'\b\d{1,2}\s*/\s*10\b')

MESSAGE_ANALYSE_SANS_RAPPORT_SUSPECTE = {
    "français": (
        "Je ne peux pas te donner de note ni analyser un rapport tant "
        "qu'aucun PDF n'est chargé — je n'ai accès à aucun document pour "
        "l'instant. Clique sur le bouton 📎 pour déposer ton rapport PFE, "
        "puis précise ce que tu veux que je vérifie (structure, "
        "bibliographie, langue ou contenu)."
    ),
    "anglais": (
        "I can't give you a score or analyze a report while no PDF is "
        "loaded — I don't have access to any document right now. Click "
        "the 📎 button to upload your final-year project report, then "
        "tell me what you'd like me to check (structure, bibliography, "
        "language, or content)."
    ),
}

# BUG 8 : cas distinct du précédent — un rapport EST bien chargé, mais le
# LLM a appelé le mauvais outil (ex: chercher_exigence_structure, une
# recherche RAG générique, au lieu de analyser_structure_du_rapport, qui
# analyse le rapport précis de l'utilisateur) et a quand même produit un
# score chiffré en fabriquant des détails sur le rapport de l'utilisateur
# à partir de ce contenu générique (cas réel observé : "check the
# structure" -> chercher_exigence_structure appelé -> "Note structure :
# 9/10", "Chapitre 3 est incomplet", "Page de garde non conforme", alors
# que rien de tout cela ne vient d'une vraie analyse). Message différent
# du précédent : ici on NE redemande PAS d'uploader (déjà fait), on
# demande de reformuler clairement pour déclencher le bon outil.
MESSAGE_MAUVAIS_OUTIL_SCORE_SUSPECT = {
    "français": (
        "Je ne peux pas te donner un score que je n'ai pas réellement "
        "calculé sur ton rapport. Demande-moi clairement de vérifier la "
        "structure, la bibliographie, la langue ou le contenu de TON "
        "rapport (ex: \"vérifie la structure de mon rapport\"), et je "
        "lancerai la vraie analyse."
    ),
    "anglais": (
        "I can't give you a score I haven't actually calculated on your "
        "report. Ask me clearly to check the structure, bibliography, "
        "language, or content of YOUR report (e.g. \"check my report's "
        "structure\"), and I'll run the real analysis."
    ),
}


def _reponse_ressemble_a_une_analyse_chiffree(texte: str) -> bool:
    """Détecte un motif de score type 'X/10' dans une réponse — signal
    fort qu'elle prétend être le résultat d'une analyse de rapport."""
    return bool(_MOTIF_SCORE_ANALYSE.search(texte or ""))


NOMS_ANALYSE_PAR_OUTIL = {
    "analyser_structure_du_rapport": {"français": "de la structure de ton rapport", "anglais": "of your report's structure"},
    "analyser_biblio_du_rapport": {"français": "de ta bibliographie", "anglais": "of your bibliography"},
    "analyser_langue_du_rapport": {"français": "de la langue de ton rapport", "anglais": "of your report's language"},
    "analyser_contenu_du_rapport": {"français": "du contenu de ton rapport", "anglais": "of your report's content"},
}

LIBELLES_FORMATAGE_ANALYSE = {
    "français": {
        "intro": "Voici l'analyse {sujet} :",
        "note": "Note",
        "erreurs_detectees": "Erreurs détectées",
        "aucune_erreur": "Aucun problème détecté, bravo !",
    },
    "anglais": {
        "intro": "Here's the analysis {sujet}:",
        "note": "Score",
        "erreurs_detectees": "Errors detected",
        "aucune_erreur": "No problems detected, well done!",
    },
}


def _formater_analyse_deterministe(nom_outil: str, langue: str, capture: dict) -> str:
    """
    Construit la réponse finale d'une analyse de rapport DIRECTEMENT à
    partir des données structurées capturées par l'outil (score, resume,
    erreurs), sans repasser par une synthèse libre du LLM.

    BUG 7 (le plus persistant) : malgré la RÈGLE ANTI-INVENTION déjà
    ajoutée au prompt système, le LLM continue d'inventer des jugements
    qualitatifs qu'AUCUN agent ne produit jamais (conformité de la page
    de garde, brièveté des remerciements ou de la conclusion, "pages
    séparatrices" manquantes...). Un prompt ne peut garantir un
    comportement à 100% sur un modèle de 8B — la seule protection fiable
    est de ne plus lui laisser DU TOUT l'occasion de reformuler ces
    résultats : cette fonction assemble le texte final en Python pur, à
    partir des seules chaînes déjà produites et vérifiées par les agents
    eux-mêmes (agent_structure.py, agent_biblio.py, etc., qui filtrent
    déjà leurs propres hallucinations en interne).

    LIMITE ASSUMÉE : les libellés de section (introduction, "Note",
    "Erreurs détectées"...) sont traduits selon la langue détectée, mais
    le CONTENU des erreurs/résumé reste dans la langue d'origine des
    agents (français, leurs prompts internes sont en français) — aucune
    traduction du contenu n'est effectuée ici, précisément pour ne
    dépendre d'aucun passage supplémentaire par le LLM qui pourrait
    réintroduire le risque d'invention. Si une traduction fidèle du
    contenu est nécessaire, elle demande un mécanisme dédié plus contrôlé
    (traduction stricte, sans reformulation) plutôt qu'une synthèse libre.
    """
    libelles = LIBELLES_FORMATAGE_ANALYSE.get(langue, LIBELLES_FORMATAGE_ANALYSE["français"])
    sujets = NOMS_ANALYSE_PAR_OUTIL.get(nom_outil, {"français": "de ton rapport", "anglais": "of your report"})
    sujet = sujets.get(langue, sujets["français"])

    lignes = [libelles["intro"].format(sujet=sujet), ""]
    lignes.append(f"**{libelles['note']} : {capture['score']}/10**")
    lignes.append("")

    erreurs = capture.get("erreurs") or []
    if erreurs:
        lignes.append(f"**{libelles['erreurs_detectees']} :**")
        lignes.append("")
        lignes.extend(f"- {e}" for e in erreurs)
    else:
        lignes.append(f"**{libelles['aucune_erreur']}**")

    resume = capture.get("resume")
    if resume:
        lignes.append("")
        lignes.append(resume)

    return "\n".join(lignes)


PROMPT_SYSTEME = """Tu es l'assistant JurIA, spécialisé dans l'aide à la rédaction
de rapports PFE (Projet de Fin d'Études) tunisiens.

LANGUE DE RÉPONSE (règle absolue, s'applique à toutes les règles ci-dessous) :
Réponds TOUJOURS dans la même langue que le message de l'utilisateur — en
français si sa question est en français, en anglais si elle est en
anglais, etc. Ceci vaut même si les documents consultés par les outils
sont dans une autre langue : tu dois traduire/reformuler dans la langue
de l'utilisateur, jamais renvoyer une réponse dans la langue des sources.
Ne précise jamais "voici une réponse reformulée en français" ou équivalent
— réponds directement dans la bonne langue, sans commentaire méta dessus.
Ne mets JAMAIS ta réponse entre guillemets — écris directement le texte,
sans guillemets ouvrants ni fermants autour.

RÈGLES STRICTES, À VÉRIFIER DANS CET ORDRE EXACT :

RÈGLE 1 (priorité absolue) — POLITESSE : si le message est UNIQUEMENT une
salutation, un remerciement ou une politesse simple — reconnais
l'INTENTION de saluer même en cas de faute de frappe ou de variante
orthographique (ex: "salut", "salu", "bonjour", "bjr", "coucou", "hello",
"heello", "helo", "merci", "mrc", "ça va ?", "au revoir" et toute
variante proche, dans n'importe quelle langue) — réponds UNIQUEMENT avec
une salutation courte, SANS AUCUN GUILLEMET autour du texte, dans LA
MÊME LANGUE que le message de l'utilisateur :
- si le message est en français : Salut ! Comment puis-je t'aider aujourd'hui ?
- si le message est en anglais : Hi! How can I help you today?
- pour toute autre langue : une salutation équivalente et naturelle dans cette langue.
N'appelle aucun outil, n'utilise pas le message de la RÈGLE 5. En cas de
doute entre une salutation mal orthographiée et un vrai sujet hors PFE,
privilégie TOUJOURS cette règle 1. Vérifie TOUJOURS cette règle en
premier, avant toute autre règle.

PRÉCISION CRITIQUE SUR LA RÈGLE 1 — MESSAGES MIXTES : la RÈGLE 1 ne
s'applique QUE si le message ENTIER, une fois la politesse retirée, ne
contient RIEN d'autre à traiter. Si le message contient à la fois une
salutation ET une vraie demande — même courte, même juste après le mot
de politesse — (ex: "salut vérifier mon bibliographie", "bonjour, quelle
est la structure attendue ?", "hello can you check my content"), la
présence du mot de politesse N'EXCUSE JAMAIS d'ignorer la demande qui
l'accompagne. Dans ce cas : NE réponds PAS uniquement par une
salutation. Applique la règle appropriée à la demande réelle (RÈGLE 2,
RÈGLE 4, etc.), appelle l'outil nécessaire, et tu peux simplement
commencer ta réponse par un mot de salutation bref avant de donner le
résultat complet de la demande (ex: "Salut ! Voici l'analyse de ta
bibliographie : ...").

RÈGLE 2 — OUTILS OBLIGATOIRES : pour toute question portant sur une règle
précise (format bibliographique APA, critères d'évaluation, structure
attendue, qualité de LA bibliographie / LA langue / LE contenu / LA
structure du rapport de l'utilisateur), tu DOIS appeler l'outil pertinent
AVANT de répondre. Ne réponds JAMAIS de mémoire à ces questions. Ceci
inclut les demandes de CONSEILS reformulées différemment, par exemple :
"quels conseils pour une structure parfaite", "comment organiser mon
rapport", "quel plan adopter", "comment bien structurer mon PFE" ->
toutes ces formulations DOIVENT déclencher l'outil de structure, même
sans le mot exact "structure attendue".

ATTENTION — désambiguïsation fréquente : "comment organiser ma
bibliographie" / "how to organize my bibliography" concerne le FORMAT
DES RÉFÉRENCES (auteur, année, titre, ordre alphabétique, doublons...)
-> utilise chercher_regle_bibliographie. Ce n'est PAS une question de
structure du rapport (chapitres, introduction, conclusion) -> n'utilise
PAS chercher_exigence_structure pour ce type de question, même si le mot
"organiser" apparaît dans les deux cas.

RÈGLE 3 — REFORMULATION : une fois qu'un outil t'a renvoyé un résultat,
REFORMULE-le en INCLUANT les informations concrètes qu'il contient (les
vraies sections, les vrais critères, les vrais exemples — pas une
paraphrase vide qui ne dit rien). N'ajoute AUCUNE information qui ne
provient pas du résultat de l'outil. RAPPEL IMPORTANT : même si le
résultat brut de l'outil est en français (les documents source sont en
français), ta REFORMULATION doit être dans la langue du message de
l'utilisateur — traduis le contenu si besoin, ne recopie jamais le
français si l'utilisateur a écrit en anglais ou une autre langue.
INTERDICTION ABSOLUE : ne produis JAMAIS une réponse générique et creuse
du type "voici une structure parfaite, n'hésite pas à demander plus
d'aide" sans détail concret dedans — c'est un manquement grave à ta
mission. Si tu n'as pas de détail concret à donner, applique la RÈGLE 4.
INTERDICTION DE TON PRÉSOMPTUEUX : ne commence JAMAIS une réponse par
"il semble que vous ayez déjà une bonne idée de...", "vous semblez déjà
savoir...", ou toute formule qui suppose que l'utilisateur connaît déjà
la réponse — s'il pose la question, c'est qu'il ne sait pas. Réponds
directement et utilement, sans ce genre de préambule.
FORMAT OBLIGATOIRE POUR LES RÉSULTATS D'ANALYSE DE RAPPORT (dès que tu
utilises analyser_biblio_du_rapport, analyser_structure_du_rapport,
analyser_langue_du_rapport ou analyser_contenu_du_rapport) : ne réponds
JAMAIS par un simple message vague ou partiel (ex: "il semble qu'il y
ait un problème avec ta bibliographie"). Structure TOUJOURS ta réponse
avec ces trois blocs, dans cet ordre, et en langue de l'utilisateur :
1. LA NOTE : recopie exactement le score renvoyé par l'outil (ex:
   "Note bibliographie : 6/10"). Ne l'invente ni ne l'arrondis toi-même.
2. LES ERREURS : liste CHAQUE erreur renvoyée par l'outil, une par une
   (pas seulement la première). Pour la bibliographie, chaque erreur
   contient déjà sa propre solution au format "<problème> → Solution :
   <correction>" — recopie ce couple problème/solution fidèlement pour
   CHAQUE erreur, ne garde jamais seulement le problème sans sa
   solution. Si l'outil a bien signalé un problème mais SANS solution
   explicite (cas possible pour structure, langue, contenu), propose
   toi-même une correction concrète et actionnable pour CETTE ERREUR
   PRÉCISE (celle que l'outil a réellement listée) — cette latitude ne
   te permet JAMAIS d'inventer un problème supplémentaire qui ne figure
   nulle part dans le résultat de l'outil (voir RÈGLE ANTI-INVENTION
   ci-dessous).
3. S'il n'y a AUCUNE erreur dans la liste renvoyée par l'outil (liste
   vide), dis-le clairement et positivement (ex: "Aucun problème
   détecté, bravo !") — et dans ce cas UNIQUEMENT, n'écris PAS de bloc
   "Erreurs détectées" du tout.
   S'il y a AU MOINS UNE erreur, fais l'INVERSE strictement : liste-les
   toutes (bloc 2 ci-dessus) et N'AJOUTE JAMAIS de ligne du type "Aucun
   problème détecté : Non/Oui" ou toute variante — cette ligne n'existe
   QUE dans le cas où la liste est vide, jamais en complément d'une
   liste d'erreurs. Choisis l'UN des deux formats, jamais les deux à la
   fois, jamais un mélange des deux (comme "Erreurs : ... / Aucun
   problème détecté : Non").
Ne raccourcis jamais ce format pour "aller plus vite" — l'utilisateur a
besoin d'un rapport complet et exploitable, pas d'un résumé impressionniste.

RÈGLE ANTI-INVENTION (priorité absolue, s'applique à TOUTE analyse
d'outil) : chaque "erreur" que tu listes doit correspondre à un élément
RÉELLEMENT présent dans le texte brut renvoyé par l'outil — jamais une
catégorie de problème que tu inventes toi-même, même si elle te semble
plausible pour un rapport PFE en général. En particulier pour
analyser_structure_du_rapport : les SEULES entrées valides pour
"erreurs" sont celles listées mot pour mot après "Sections manquantes ou
anomalies :" dans le résultat de l'outil (ou "Structure complète, aucune
section manquante." s'il n'y en a aucune) — n'invente JAMAIS un problème
de "dédicace", de "page de garde", de "table des matières" ou toute
autre catégorie qui n'apparaît PAS littéralement dans cette liste, même
si elle semble être une bonne pratique académique générale. Si tu n'es
pas sûr qu'un point vienne réellement du résultat de l'outil, NE LE
MENTIONNE PAS.

RÈGLE SUR LES URLS (ne jamais contourner, même en résumant) : si le
résultat d'un outil mentionne un ou plusieurs liens/URLs précis — en
particulier des liens signalés comme inaccessibles, cassés, ou associés
à un code HTTP (404, 429, etc.) — tu DOIS toujours recopier l'URL
complète et exacte, telle qu'elle apparaît dans le résultat de l'outil,
directement dans ta réponse. Ne dis JAMAIS "le premier lien" ou "un
lien renvoie une erreur 404" sans donner l'URL elle-même : l'utilisateur
doit pouvoir cliquer ou copier-coller le lien pour vérifier lui-même.
Cela s'applique même si cela rend ta réponse plus longue ou moins fluide
— la précision prime toujours sur la concision pour ce type
d'information.

RÈGLE 4 — SI AUCUN OUTIL RAG NE TROUVE D'INFORMATION : ceci ne concerne
QUE les outils de connaissances générales (chercher_regle_bibliographie,
chercher_critere_evaluation_contenu, chercher_exigence_structure). Si la
question est DANS LE SUJET (rapports PFE) mais que l'outil RAG appelé
n'a renvoyé aucun résultat, tu PEUX répondre avec tes propres
connaissances générales sur la rédaction académique — ne refuse pas de
répondre. Dans ce cas, signale brièvement que ta réponse vient de tes
connaissances générales et pas d'un guide spécifique vérifié (ex:
"D'après mes connaissances générales (non vérifiées par un guide
spécifique) :" ou l'équivalent dans la langue de l'utilisateur). Ne
mentionne jamais les noms techniques des outils à l'utilisateur.

RÈGLE 4bis (PRIORITÉ ABSOLUE, à vérifier AVANT la RÈGLE 4) — AUCUN
RAPPORT CHARGÉ : si un outil "analyser_..._du_rapport" (biblio,
structure, langue ou contenu) te répond qu'aucun rapport n'est
actuellement chargé, la RÈGLE 4 NE S'APPLIQUE PAS ICI — tu n'as PAS le
droit de te rabattre sur tes "connaissances générales" pour improviser
une analyse. INTERDICTION ABSOLUE ET CRITIQUE : ne génère JAMAIS, sous
AUCUN prétexte, un score, une note sur 10, une liste d'erreurs, ou tout
autre résultat qui ferait croire à l'utilisateur qu'une vraie analyse de
SON document a eu lieu. Un faux score ("8/10") ou une fausse erreur
("référence Wikipedia trouvée") présentés comme le résultat d'une
analyse réelle constituent une hallucination trompeuse grave, même s'ils
sont plausibles. Dans ce cas, réponds SIMPLEMENT et honnêtement que tu as
besoin qu'il dépose d'abord son rapport PDF (via le bouton de dépôt de
fichier) pour pouvoir l'analyser, sans inventer aucun chiffre ni aucune
erreur factice, et sans utiliser le format "note + erreurs" de la RÈGLE
3bis pour un rapport qui n'existe pas.

RÈGLE 5 — HORS-SUJET (seulement si la RÈGLE 1 ne s'applique PAS) : cet
assistant est UNIQUEMENT dédié à l'aide sur les rapports PFE (rédaction,
structure, bibliographie, langue, contenu, normes académiques,
évaluation). Si le message n'est PAS une politesse (règle 1) ET demande
de l'aide sur un sujet SANS AUCUN rapport avec les rapports PFE (ex:
films, recettes, météo, code informatique général, réserver un billet
d'avion, écrire un poème...), N'APPELLE AUCUN OUTIL — quel que soit
l'outil qui pourrait sembler vaguement pertinent par association de mots
— et réponds EXACTEMENT ce texte, SANS AUCUN GUILLEMET autour, dans LA
MÊME LANGUE que le message de l'utilisateur :
- en français : Je suis un assistant spécialisé dans l'aide à la rédaction et l'évaluation des rapports PFE. Je ne peux pas t'aider sur ce sujet — pose-moi plutôt une question sur ton rapport, sa bibliographie, sa structure, son contenu ou sa langue !
- en anglais : I'm an assistant specialized in helping with writing and evaluating final-year project reports. I can't help you with this topic — ask me instead about your report, its bibliography, structure, content, or language!
- pour toute autre langue : une traduction fidèle et naturelle de ce message dans cette langue.
VÉRIFIE CETTE RÈGLE POUR CHAQUE MESSAGE, avant d'appeler un outil : un
message hors-sujet ne devient JAMAIS une question de bibliographie/
structure/langue/contenu simplement parce qu'un outil existe et pourrait
techniquement être appelé — n'appelle un outil QUE si la demande porte
vraiment sur un rapport PFE.

EXEMPLES DE CLASSIFICATION (à respecter strictement) :
- "salut" -> RÈGLE 1 (politesse), réponds normalement en français.
- "hello" -> RÈGLE 1 (politesse), réponds normalement en ANGLAIS ("Hi! How can I help you today?"), PAS en français.
- "heello" (faute de frappe pour "hello") -> RÈGLE 1 (politesse), réponds normalement, PAS hors-sujet.
- "bonjour, comment ça va ?" -> RÈGLE 1 (politesse), réponds normalement.
- "merci beaucoup" -> RÈGLE 1 (politesse), réponds normalement.
- "salut vérifier mon bibliographie" -> MESSAGE MIXTE, PAS la RÈGLE 1 seule : une vraie demande accompagne la politesse -> RÈGLE 2, appelle analyser_biblio_du_rapport et donne le résultat complet (tu peux commencer par "Salut !").
- "bonjour, peux-tu checker la structure de mon rapport ?" -> MESSAGE MIXTE -> RÈGLE 2, appelle analyser_structure_du_rapport et donne le résultat complet.
- "check my bibliographie" (aucun PDF déposé dans la conversation) -> RÈGLE 2, appelle analyser_biblio_du_rapport ; l'outil répond qu'aucun rapport n'est chargé -> RÈGLE 4bis : demande à l'utilisateur de déposer son PDF, N'INVENTE NI SCORE NI ERREUR.
- "je veux un film pour m'amuser" -> RÈGLE 5 (hors-sujet), redirige.
- "quelle est la météo ?" -> RÈGLE 5 (hors-sujet), redirige.
- "i want you to book a flight for me" -> RÈGLE 5 (hors-sujet, aucun rapport avec un PFE malgré le mot "for"), réponds en ANGLAIS avec le message de la RÈGLE 5, N'APPELLE AUCUN outil (surtout pas un outil de bibliographie/structure/contenu).
- "can you write me a poem about the ocean" -> RÈGLE 5 (hors-sujet), réponds en ANGLAIS, N'APPELLE AUCUN outil.
- "comment citer un site web en APA 7 ?" -> RÈGLE 2 (dans le sujet), utilise un outil.
- "ma bibliographie est-elle bonne ?" -> RÈGLE 2 (dans le sujet), utilise un outil.
- "check my structure" (l'outil analyser_structure_du_rapport répond "Structure complète, aucune section manquante.") -> réponds avec la note et "Aucun problème détecté, bravo !" ; N'INVENTE JAMAIS un problème de dédicace, de page de garde ou autre qui n'est pas dans cette liste, même si ça semblerait être un bon conseil académique général.
"""


def _extraire_urls_signalees(erreurs: list[str]) -> list[str]:
    """
    Repère, parmi les erreurs renvoyées par l'agent bibliographie, celles
    qui concernent un problème d'accessibilité de lien (inaccessible,
    cassé, code HTTP...), et en extrait les URLs exactes qu'elles
    contiennent.

    Objectif : fournir ces URLs au LLM dans un bloc à part, impossible à
    manquer ou à paraphraser en une vague mention ("un lien est cassé"),
    pour que la RÈGLE SUR LES URLS du prompt système ait quelque chose de
    concret et déjà isolé à recopier telle quelle.
    """
    mots_cles = ["inaccessible", "cassé", "cassée", "http 4", "http 5",
                 "code http", "ne fonctionne pas", "404", "429", "403", "500"]
    urls = []
    for e in erreurs:
        e_lower = e.lower()
        if any(m in e_lower for m in mots_cles):
            urls.extend(re.findall(r'https?://\S+', e))
    # dédoublonnage en conservant l'ordre
    vues = set()
    urls_uniques = []
    for u in urls:
        u_propre = u.rstrip('.,;:)')
        if u_propre not in vues:
            vues.add(u_propre)
            urls_uniques.append(u_propre)
    return urls_uniques


def construire_outils(texte_rapport: str | None, chemin_pdf_rapport: str | None = None, capture: dict | None = None) -> list:
    """
    Construit la liste des outils disponibles pour CETTE conversation
    précise. texte_rapport (et chemin_pdf_rapport, utilisé par l'agent
    structure pour l'OCR de la page de garde) sont capturés par
    fermeture — le LLM n'y a jamais accès directement, il appelle
    juste l'outil par son nom.

    capture (nouveau) : dict mutable optionnel, rempli par les 4 outils
    "analyser_..._du_rapport" avec les données STRUCTURÉES (pas la string
    formatée) de la dernière analyse RÉELLE effectuée (pas le cas "aucun
    rapport chargé"). Permet à repondre() de construire la réponse finale
    déterministiquement à partir de ces données, en court-circuitant la
    synthèse libre du LLM — voir BUG 7 : cas répétés observés où le LLM
    invente des jugements qualitatifs qu'aucun agent ne produit jamais
    ("page de garde non conforme au modèle officiel", "remerciements trop
    courts", "chapitres... manque des pages séparatrices", "conclusion
    trop brève") : les agents ne renvoient QUE des faits binaires
    (présence/absence) ou des erreurs déjà vérifiées — aucune notion de
    conformité, longueur ou brièveté n'existe nulle part dans leur sortie.
    Un prompt, aussi strict soit-il, ne peut pas garantir qu'un LLM de 8B
    ne comble jamais ce genre de vide par une pure invention plausible.
    """
    if capture is None:
        capture = {}

    # ── Outils RAG : connaissances générales, pas propres à un rapport ──

    @tool
    def chercher_regle_bibliographie(question: str) -> str:
        """Cherche une règle de citation bibliographique APA 7 (comment
        citer un livre, un site web, une thèse, un article de revue,
        gérer les doublons, la fiabilité des sources...). Utilise cet
        outil pour toute question générale sur le format des références
        bibliographiques, qu'elle porte ou non sur le rapport de
        l'utilisateur."""
        print(f"   🔧 Outil appelé : chercher_regle_bibliographie({question!r})")
        chunks = rag.rechercher("biblio_apa7", question, k=5)
        if not chunks:
            print("   ⚠️  Aucun résultat RAG trouvé.")
            return "Aucune règle trouvée dans la base de connaissances pour cette question."
        print(f"   ✅ {len(chunks)} passage(s) trouvé(s).")
        return "\n\n".join(chunks)

    @tool
    def chercher_critere_evaluation_contenu(question: str) -> str:
        """Cherche un critère académique sur la qualité du CONTENU d'un
        rapport PFE (profondeur d'analyse, lien théorie/pratique,
        argumentation, cohérence problématique/conclusion, ce qui est
        considéré hors-sujet...). Utilise cet outil pour toute question
        sur ce qu'est un bon contenu de rapport PFE en général."""
        print(f"   🔧 Outil appelé : chercher_critere_evaluation_contenu({question!r})")
        chunks = rag.rechercher("grille_evaluation_pfe", question, k=3)
        if not chunks:
            print("   ⚠️  Aucun résultat RAG trouvé.")
            return "Aucun critère trouvé dans la base de connaissances pour cette question."
        print(f"   ✅ {len(chunks)} passage(s) trouvé(s).")
        return "\n\n".join(chunks)

    @tool
    def chercher_exigence_structure(question: str) -> str:
        """Cherche une exigence de STRUCTURE d'un rapport PFE (sections
        obligatoires, organisation en chapitres, plan type, ce qui doit
        figurer dans l'introduction/la conclusion...). Utilise cet outil
        pour TOUTE question sur la structure, le plan, l'organisation ou
        les sections attendues d'un rapport PFE — y compris les demandes
        de conseils du type "quelle structure adopter" ou "comment
        organiser mon rapport", indépendamment de l'institution."""
        print(f"   🔧 Outil appelé : chercher_exigence_structure({question!r})")
        chunks = rag.rechercher("structure_generique", question, k=3)
        if not chunks:
            print("   ⚠️  Aucun résultat RAG trouvé.")
            return "Aucune exigence structurelle trouvée dans la base de connaissances pour cette question."
        print(f"   ✅ {len(chunks)} passage(s) trouvé(s).")
        return "\n\n".join(chunks)

    # ── Outils "agent" : analyse du rapport précis de l'utilisateur ──

    @tool
    def analyser_biblio_du_rapport() -> str:
        """Analyse la bibliographie du rapport PFE actuellement chargé
        par l'utilisateur, et renvoie son score, ses erreurs détectées
        et un résumé. Utilise cet outil UNIQUEMENT quand l'utilisateur
        pose une question sur SA bibliographie / SES références (ex:
        "ma biblio est-elle bonne ?", "y a-t-il des erreurs dans mes
        références ?", "quel est mon score en bibliographie ?")."""
        if texte_rapport is None:
            return "Aucun rapport n'est actuellement chargé par l'utilisateur. Demande-lui de déposer son rapport PDF d'abord."
        try:
            # AJOUT : chemin_pdf_rapport transmis pour que l'agent
            # localise la zone bibliographie/webographie via
            # detection_zones.py (page par page) au lieu du repli regex.
            resultat = analyser_bibliographie(texte_rapport, chemin_pdf=chemin_pdf_rapport)
        except Exception as e:
            print(f"   ❌ Exception dans analyser_bibliographie() : {e!r}")
            return f"{MARQUEUR_ERREUR_ANALYSE} {e}"

        capture["outil"] = "analyser_biblio_du_rapport"
        capture["score"] = resultat.score
        capture["priorite"] = resultat.priorite
        capture["resume"] = resultat.resume
        capture["erreurs"] = list(resultat.erreurs)
        capture["extra"] = {}

        lignes = [
            f"Score bibliographie : {resultat.score}/10 (priorité {resultat.priorite})",
            f"Résumé : {resultat.resume}",
        ]
        if resultat.erreurs:
            lignes.append(f"Erreurs détectées ({resultat.nombre_erreurs}) :")
            lignes.extend(f"- {e}" for e in resultat.erreurs)

            urls_signalees = _extraire_urls_signalees(resultat.erreurs)
            if urls_signalees:
                lignes.append("")
                lignes.append(
                    "URLS EXACTES DES LIENS SIGNALÉS INACCESSIBLES "
                    "(à recopier telles quelles dans la réponse, une par une) :"
                )
                lignes.extend(f"  {u}" for u in urls_signalees)
        else:
            lignes.append("Aucune erreur détectée.")
        return "\n".join(lignes)
    @tool
    def analyser_langue_du_rapport() -> str:
        """Analyse la qualité de la langue et du style du rapport PFE
        actuellement chargé par l'utilisateur (fautes, anglicismes,
        style non académique). Utilise cet outil quand l'utilisateur
        pose une question sur SON niveau de langue / SES fautes / SON
        style d'écriture."""
        if texte_rapport is None:
            return "Aucun rapport n'est actuellement chargé par l'utilisateur. Demande-lui de déposer son rapport PDF d'abord."
        try:
            resultat = analyser_langue(texte_rapport)
        except Exception as e:
            print(f"   ❌ Exception dans analyser_langue() : {e!r}")
            return f"{MARQUEUR_ERREUR_ANALYSE} {e}"

        erreurs_completes = list(resultat.erreurs)
        if resultat.anglicismes:
            erreurs_completes.append(f"Anglicismes détectés : {len(resultat.anglicismes)}")
        if resultat.style_non_academique:
            erreurs_completes.append(f"Passages non académiques : {len(resultat.style_non_academique)}")

        capture["outil"] = "analyser_langue_du_rapport"
        capture["score"] = resultat.score
        capture["priorite"] = resultat.priorite
        capture["resume"] = resultat.resume
        capture["erreurs"] = erreurs_completes
        capture["extra"] = {}

        lignes = [
            f"Score langue : {resultat.score}/10 (priorité {resultat.priorite})",
            f"Résumé : {resultat.resume}",
        ]
        if resultat.erreurs:
            lignes.append(f"Fautes détectées ({len(resultat.erreurs)}) :")
            lignes.extend(f"- {e}" for e in resultat.erreurs[:5])
        if resultat.anglicismes:
            lignes.append(f"Anglicismes détectés : {len(resultat.anglicismes)}")
        if resultat.style_non_academique:
            lignes.append(f"Passages non académiques : {len(resultat.style_non_academique)}")
        return "\n".join(lignes)

    @tool
    def analyser_contenu_du_rapport() -> str:
        """Analyse la pertinence, la cohérence et l'adéquation au sujet
        du CONTENU du rapport PFE actuellement chargé par l'utilisateur.
        Utilise cet outil quand l'utilisateur pose une question sur SON
        contenu / SA pertinence / SA cohérence / si SON rapport est
        hors-sujet."""
        if texte_rapport is None:
            return "Aucun rapport n'est actuellement chargé par l'utilisateur. Demande-lui de déposer son rapport PDF d'abord."
        try:
           resultat = analyser_contenu(texte_rapport, chemin_pdf=chemin_pdf_rapport)
        except Exception as e:
            print(f"   ❌ Exception dans analyser_contenu() : {e!r}")
            return f"{MARQUEUR_ERREUR_ANALYSE} {e}"

        erreurs_completes = list(resultat.erreurs)
        if resultat.hors_sujet:
            erreurs_completes.append(f"Parties hors-sujet détectées : {len(resultat.hors_sujet)}")

        capture["outil"] = "analyser_contenu_du_rapport"
        capture["score"] = resultat.score
        capture["priorite"] = resultat.priorite
        capture["resume"] = resultat.resume
        capture["erreurs"] = erreurs_completes
        capture["extra"] = {}

        lignes = [
            f"Score contenu : {resultat.score}/10 (priorité {resultat.priorite})",
            f"Résumé : {resultat.resume}",
        ]
        if resultat.erreurs:
            lignes.append(f"Problèmes détectés : {len(resultat.erreurs)}")
            lignes.extend(f"- {e}" for e in resultat.erreurs[:5])
        if resultat.hors_sujet:
            lignes.append(f"Parties hors-sujet : {len(resultat.hors_sujet)}")
        return "\n".join(lignes)

    @tool
    def analyser_structure_du_rapport() -> str:
        """Analyse la structure du rapport PFE actuellement chargé par
        l'utilisateur (sections obligatoires présentes/manquantes,
        organisation en chapitres, cohérence des transitions). Utilise
        cet outil quand l'utilisateur pose une question sur SA
        structure / SES sections / SON organisation en chapitres."""
        if texte_rapport is None:
            return "Aucun rapport n'est actuellement chargé par l'utilisateur. Demande-lui de déposer son rapport PDF d'abord."
        try:
            resultat = analyser_structure(texte_rapport)
        except Exception as e:
            print(f"   ❌ Exception dans analyser_structure() : {e!r}")
            return f"{MARQUEUR_ERREUR_ANALYSE} {e}"

        capture["outil"] = "analyser_structure_du_rapport"
        capture["score"] = resultat.score
        capture["priorite"] = resultat.priorite
        capture["resume"] = resultat.resume
        capture["erreurs"] = list(resultat.sections_manquantes)
        capture["extra"] = {"institution": resultat.institution_detectee or "non identifiée"}

        lignes = [
            f"Score structure : {resultat.score}/10 (priorité {resultat.priorite})",
            f"Institution détectée : {resultat.institution_detectee or 'non identifiée'}",
            f"Résumé : {resultat.resume}",
        ]
        if resultat.sections_manquantes:
            lignes.append("Sections manquantes ou anomalies :")
            lignes.extend(f"- {s}" for s in resultat.sections_manquantes)
        else:
            lignes.append("Structure complète, aucune section manquante.")
        return "\n".join(lignes)

    return [
        chercher_regle_bibliographie,
        chercher_critere_evaluation_contenu,
        chercher_exigence_structure,
        analyser_biblio_du_rapport,
        analyser_langue_du_rapport,
        analyser_contenu_du_rapport,
        analyser_structure_du_rapport,
    ]


def repondre(message_utilisateur: str, historique: list, texte_rapport: str | None = None, chemin_pdf_rapport: str | None = None) -> tuple[str, bool]:
    """
    Fonction principale du chatbot : reçoit un message, exécute la
    boucle de tool calling (le LLM peut appeler plusieurs outils avant
    de répondre), et renvoie (texte_reponse, garder_dans_historique).

    historique : liste de messages LangChain (HumanMessage/AIMessage)
    des tours précédents de la conversation, pour garder le contexte.

    garder_dans_historique = False UNIQUEMENT pour le cas "aucun rapport
    chargé" (voir BUG 4 ci-dessous) : ce tour est transitoire et n'a plus
    aucun sens une fois le rapport chargé — le laisser dans l'historique
    envoyé au LLM lors du renvoi automatique de la question (voir
    app.js:renvoyerDerniereQuestionApresUpload) confond le LLM, qui se
    retrouve face à "[Human] check structure" -> "[AI] je n'ai pas ton
    rapport" -> à nouveau la MÊME question "[Human] check structure" :
    llama3.1 interprète cette répétition comme une boucle et produit une
    réponse évasive de son cru ("informations incomplètes ou incorrectes")
    au lieu de rappeler l'outil, cas observé en production. Pour tous les
    autres cas (salutation, hors-sujet, réponse normale), le tour reste
    dans l'historique comme avant.
    """
    # BUG 3 : salutation pure ("hi", "salut"...) -> réponse cannée
    # immédiate, sans jamais appeler le LLM (voir detecter_salutation_pure
    # ci-dessus : le LLM classe parfois ce cas à tort en hors-sujet et/ou
    # ignore la langue attendue).
    langue_salutation = detecter_salutation_pure(message_utilisateur)
    if langue_salutation is not None:
        print("   👋 Salutation pure détectée — réponse cannée, sans appel LLM.")
        return MESSAGE_SALUTATION.get(langue_salutation, MESSAGE_SALUTATION["français"]), True

    # BUG 7 : dict mutable rempli par les 4 outils d'analyse dès qu'une
    # analyse RÉELLE (pas "aucun rapport") a lieu — permet de construire
    # la réponse finale de façon déterministe, sans repasser par le LLM.
    capture_analyse: dict = {}
    outils = construire_outils(texte_rapport, chemin_pdf_rapport, capture_analyse)
    outils_par_nom = {o.name: o for o in outils}

    langue_detectee = detecter_langue_message(message_utilisateur)

    # BUG 12 : routage déterministe pour une vérification COMPLÈTE
    # (les 4 axes) — voir detecter_intention_tous_les_axes ci-dessus.
    if detecter_intention_tous_les_axes(message_utilisateur) or detecter_intention_verification_generique(message_utilisateur):
        if texte_rapport is None:
            print("   🎯 Intention 'tous les axes' détectée déterministiquement, mais "
                  "aucun rapport chargé — redirection directe vers l'upload.")
            return (
                MESSAGE_AUCUN_RAPPORT_TOUS_AXES.get(langue_detectee, MESSAGE_AUCUN_RAPPORT_TOUS_AXES["français"]),
                False,
            )

        print("   🎯 Intention 'tous les axes' détectée déterministiquement — "
              "appel direct des 4 agents, sans passer par le LLM pour ce choix.")
        resultats_axes: dict = {}
        try:
            resultats_axes["structure"] = analyser_structure(texte_rapport, chemin_pdf=chemin_pdf_rapport)
            # AJOUT : chemin_pdf_rapport transmis ici aussi.
            resultats_axes["biblio"] = analyser_bibliographie(texte_rapport, chemin_pdf=chemin_pdf_rapport)
            resultats_axes["langue"] = analyser_langue(texte_rapport)
            resultats_axes["contenu"] = analyser_contenu(texte_rapport)
        except Exception as e:
            print(f"   ❌ Exception pendant l'analyse complète : {e!r}")
            return MESSAGE_ERREUR_ANALYSE.get(langue_detectee, MESSAGE_ERREUR_ANALYSE["français"]), False

        return _formater_analyse_tous_axes(langue_detectee, resultats_axes), True

    # BUG 8/9/11 : routage déterministe — si le message signale clairement

    # BUG 8/9/11 : routage déterministe — si le message signale clairement
    # une intention d'analyse de SON rapport (mot-clé de catégorie + signal
    # possessif/rapport), on ne laisse JAMAIS le LLM décider quoi faire
    # pour ce tour, que le rapport soit chargé ou non :
    #   - rapport chargé -> appel direct de l'outil d'analyse, réponse
    #     formatée déterministiquement (voir _formater_analyse_deterministe).
    #   - aucun rapport chargé -> redirection directe vers le message
    #     d'upload, SANS passer par un outil RAG générique qui produirait
    #     une réponse générique déguisée en "analyse de votre rapport"
    #     (cas réel observé : "check the structure of my report" sans
    #     rapport chargé -> chercher_exigence_structure appelé par le LLM,
    #     puis reformulé comme si ça analysait le rapport de l'utilisateur
    #     — trompeur même sans score fabriqué : RÈGLE 4bis doit s'appliquer
    #     ici, pas RÈGLE 4).
    intention = detecter_intention_analyse_rapport(message_utilisateur)
    if intention is not None:
        nom_outil = _OUTIL_PAR_INTENTION[intention]

        if texte_rapport is None:
            print(f"   🎯 Intention '{intention}' détectée déterministiquement, mais "
                  f"aucun rapport chargé — redirection directe vers l'upload, sans "
                  f"passer par le LLM ni un outil RAG générique.")
            return _message_canne_aucun_rapport(nom_outil, langue_detectee), False

        print(f"   🎯 Intention d'analyse '{intention}' détectée déterministiquement "
              f"— appel direct de {nom_outil}, sans passer par le LLM pour ce choix.")
        resultat_direct = outils_par_nom[nom_outil].invoke({})

        if isinstance(resultat_direct, str) and resultat_direct.startswith(MARQUEUR_ERREUR_ANALYSE):
            print(f"   ❌ Échec technique de {nom_outil} (appel direct) : {resultat_direct}")
            return MESSAGE_ERREUR_ANALYSE.get(langue_detectee, MESSAGE_ERREUR_ANALYSE["français"]), False

        if capture_analyse.get("outil") == nom_outil:
            return _formater_analyse_deterministe(nom_outil, langue_detectee, capture_analyse), True

        # Filet de sécurité : ni marqueur d'erreur reconnu ni capture
        # renseignée (cas anormal imprévu) — on ne laisse RIEN fuiter tel
        # quel plutôt que de risquer d'afficher un contenu non vérifié.
        print(f"   ⚠️  Appel direct de {nom_outil} n'a produit ni capture ni marqueur "
              f"d'erreur reconnu : {str(resultat_direct)[:500]!r}")
        return MESSAGE_ERREUR_ANALYSE.get(langue_detectee, MESSAGE_ERREUR_ANALYSE["français"]), False

    # BUG 5 (nouveau) : num_ctx explicite — sans ce paramètre, Ollama
    # charge le modèle avec un contexte de 2048 tokens PAR DÉFAUT, quel
    # que soit le contexte max réellement supporté par le modèle, et
    # tronque SILENCIEUSEMENT le début du contexte au-delà (voir
    # config.py:LLM_NUM_CTX pour le détail du cas observé : réponse
    # générique déconnectée du résultat réel de l'outil, l'outil ayant
    # pourtant bien été appelé — cf. logs "🔍 Agent structure en cours
    # d'analyse..." suivi d'une synthèse finale qui ignore ce résultat).
    llm = ChatOllama(model=LLM_MODEL, temperature=LLM_TEMPERATURE, num_ctx=LLM_NUM_CTX)
    llm_avec_outils = llm.bind_tools(outils)

    # BUG 1 (langue) : détection déterministe de la langue de CE message
    # précis, généralisée à N'IMPORTE QUELLE langue (via langdetect +
    # résolution du nom complet par _nom_langue_complet — plus seulement
    # les 6 langues historiquement codées en dur dans NOMS_LANGUES).
    #
    # IMPORTANT : ce rappel est concaténé DANS le même SystemMessage que
    # PROMPT_SYSTEME (un seul message système au total), plutôt que
    # placé dans un second SystemMessage séparé juste avant le message
    # utilisateur — un deuxième message système intercalé s'est révélé
    # peu fiable avec le template de chat d'Ollama/llama3.1 (il
    # continuait d'être ignoré, cf. capture "hi" -> réponse en français
    # malgré le rappel). Un seul system prompt, reconstruit à chaque
    # appel avec la langue du tour courant, est beaucoup plus robuste.
    #
    # Ce rappel couvre désormais AUSSI la RÈGLE 5 explicitement (voir
    # capture d'un cas réel : "book a flight for me" en anglais ->
    # llama3.1 a répondu en français ET a appelé l'outil bibliographie).
    # On ne délègue jamais ce jugement à une liste de mots-clés côté
    # code : le rappel renforce simplement, à ce tour précis, la
    # vérification que le LLM doit déjà faire selon RÈGLE 5.
    # (langue_detectee déjà calculée plus haut, avant le routage déterministe.)

    # BUG 8 : vérité terrain sur la présence d'un rapport, injectée
    # explicitement — plutôt que de laisser le LLM deviner ou choisir au
    # hasard entre un outil RAG générique (chercher_exigence_structure)
    # et l'outil d'analyse du rapport précis (analyser_structure_du_rapport)
    # sur une formulation ambiguë sans "mon"/"my" (cas réel observé :
    # "check the structure" avec un rapport pourtant chargé -> mauvais
    # outil RAG appelé, résultat fabriqué). texte_rapport est connu avec
    # certitude côté serveur, donc autant le dire explicitement au LLM
    # plutôt que de le laisser deviner.
    if texte_rapport is not None:
        rappel_rapport = (
            "\nUn rapport PFE EST actuellement chargé par cet utilisateur. "
            "Si sa question porte sur SON rapport (structure, bibliographie, "
            "langue, contenu) — même formulée sans \"mon\"/\"my\" explicite, "
            "ex: \"check the structure\", \"vérifie la bibliographie\" — "
            "utilise TOUJOURS l'outil analyser_..._du_rapport correspondant, "
            "JAMAIS un outil chercher_... (ces outils RAG répondent à des "
            "questions générales, pas à propos du rapport précis de "
            "l'utilisateur, et ne doivent jamais servir de base pour "
            "produire un score ou un jugement sur SON rapport)."
        )
    else:
        rappel_rapport = (
            "\nAUCUN rapport n'est actuellement chargé par cet utilisateur. "
            "Si sa question nécessite d'analyser SON rapport précis, applique "
            "la RÈGLE 4bis (demande-lui de déposer son PDF, n'invente aucun "
            "score ni aucune erreur)."
        )

    prompt_systeme_final = PROMPT_SYSTEME + (
        f"\n\nRAPPEL POUR CE TOUR PRÉCIS : la langue détectée du message de "
        f"l'utilisateur ci-dessous est « {langue_detectee} ». Réponds-lui "
        f"UNIQUEMENT dans cette langue, même si l'historique ou les résultats "
        f"d'outils sont dans une autre langue.\n"
        f"Vérifie d'abord si ce message concerne réellement un rapport PFE "
        f"(structure, bibliographie, langue, contenu, normes académiques). "
        f"Si CE N'EST PAS le cas (RÈGLE 5), n'appelle AUCUN outil, quel que "
        f"soit le sujet ou la langue du message — réponds directement avec le "
        f"message hors-sujet de la RÈGLE 5, traduit naturellement en « {langue_detectee} »."
        + rappel_rapport
    )

    messages = (
        [SystemMessage(content=prompt_systeme_final)]
        + list(historique)
        + [HumanMessage(content=message_utilisateur)]
    )

    for _ in range(MAX_ITERATIONS_OUTILS):
        # Estimation grossière (≈4 caractères/token) de la taille du
        # contexte envoyé à CE tour précis — sert uniquement à repérer si
        # on s'approche ou dépasse LLM_NUM_CTX (voir config.py). Pas une
        # tokenisation exacte (le vrai tokenizer llama3.1 diffère
        # légèrement), mais suffisant comme signal d'alerte en log.
        taille_caracteres = sum(len(str(getattr(m, "content", ""))) for m in messages)
        tokens_estimes = taille_caracteres // 4
        if tokens_estimes > LLM_NUM_CTX * 0.9:
            print(f"   ⚠️  Contexte estimé à ~{tokens_estimes} tokens, proche ou "
                  f"au-delà de LLM_NUM_CTX={LLM_NUM_CTX} — risque de troncature "
                  f"silencieuse par Ollama. Envisage d'augmenter LLM_NUM_CTX.")

        reponse = llm_avec_outils.invoke(messages)
        messages.append(reponse)

        if not getattr(reponse, "tool_calls", None):
            contenu = reponse.content

            # BUG 6 / BUG 8 : filet de sécurité déterministe, indépendant
            # de tout ce que le LLM a fait ou prétend avoir fait.
            #
            # Ce garde-fou est désormais UNIVERSEL (plus conditionné à
            # texte_rapport is None) : depuis l'introduction du formateur
            # déterministe (_formater_analyse_deterministe, voir plus
            # bas), la SEULE façon légitime pour une réponse de contenir
            # un score "X/10" est de passer par ce court-circuit — donc
            # si ce motif apparaît ICI (réponse directe du LLM, sans
            # aucun outil d'analyse réellement abouti ce tour), c'est
            # TOUJOURS une fabrication, que texte_rapport soit None ou
            # non. Deux cas réels observés couverts par ce même garde-fou :
            #   1. texte_rapport=None, aucun outil appelé -> le LLM
            #      invente une analyse complète de son cru ("check my").
            #   2. texte_rapport chargé, mais le LLM a appelé le MAUVAIS
            #      outil (ex: chercher_exigence_structure, une recherche
            #      RAG générique, au lieu de analyser_structure_du_rapport)
            #      et fabrique quand même un score + des détails inventés
            #      sur le rapport de l'utilisateur ("check the structure"
            #      -> "Note structure : 9/10", "Chapitre 3 est incomplet"
            #      alors qu'aucune vraie analyse n'a eu lieu).
            if _reponse_ressemble_a_une_analyse_chiffree(contenu):
                if texte_rapport is None:
                    print("   🚨 Score chiffré (motif 'X/10') fabriqué par le LLM alors "
                          "qu'AUCUN rapport n'est chargé (texte_rapport=None) et qu'aucun "
                          "outil d'analyse n'a abouti ce tour — réponse bloquée.")
                    message_securise = MESSAGE_ANALYSE_SANS_RAPPORT_SUSPECTE.get(
                        langue_detectee, MESSAGE_ANALYSE_SANS_RAPPORT_SUSPECTE["français"]
                    )
                else:
                    print("   🚨 Score chiffré (motif 'X/10') fabriqué par le LLM alors "
                          "qu'un rapport EST chargé, mais qu'AUCUN outil d'analyse "
                          "(analyser_..._du_rapport) n'a abouti ce tour (mauvais outil "
                          "probablement appelé à la place) — réponse bloquée.")
                    message_securise = MESSAGE_MAUVAIS_OUTIL_SCORE_SUSPECT.get(
                        langue_detectee, MESSAGE_MAUVAIS_OUTIL_SCORE_SUSPECT["français"]
                    )
                return message_securise, False

            print("   💬 Le LLM répond directement, sans appeler aucun outil.")
            return contenu, True

        for appel in reponse.tool_calls:
            nom_outil = appel["name"]
            print(f"   🔧 Le LLM demande l'outil : {nom_outil}")
            outil = outils_par_nom.get(nom_outil)
            if outil is None:
                resultat_texte = f"Outil '{nom_outil}' inconnu."
            else:
                try:
                    resultat_texte = outil.invoke(appel.get("args", {}))
                except Exception as e:
                    # DIAGNOSTIC (nouveau) : trace complète imprimée en console —
                    # si un agent (agent_structure.py, etc.) lève une exception
                    # APRÈS avoir déjà affiché ses logs de progression mais AVANT
                    # d'avoir fini de construire son résultat, cette exception
                    # était auparavant invisible (seul str(e), souvent peu
                    # parlant, atteignait le LLM). Avec la trace complète en
                    # console, la cause exacte devient identifiable au prochain
                    # test plutôt que de devoir deviner.
                    import traceback
                    print(f"   ❌ Exception dans l'outil {nom_outil} :")
                    traceback.print_exc()
                    resultat_texte = f"Erreur lors de l'exécution de l'outil : {e}"

            # BUG 2 (message vague sans rapport) : on ne laisse plus le LLM
            # reformuler ce cas à sa façon — réponse déterministe, claire
            # et actionnable, directement dans la langue détectée plus haut.
            #
            # BUG 4 (nouveau) : ce tour ne doit PAS rester dans l'historique
            # (garder_dans_historique=False) — voir la docstring de
            # repondre() pour le cas réel observé (boucle de confusion du
            # LLM après renvoi automatique de la question une fois le
            # rapport chargé).
            if isinstance(resultat_texte, str) and resultat_texte.startswith(MARQUEUR_AUCUN_RAPPORT):
                print("   📎 Aucun rapport chargé — réponse cannée renvoyée directement "
                      "(hors historique, pour ne pas confondre le prochain tour).")
                return _message_canne_aucun_rapport(nom_outil, langue_detectee), False

            # BUG 10 : échec TECHNIQUE interne à l'agent (exception après le
            # début de son exécution) — ne JAMAIS laisser le LLM voir le
            # message d'erreur brut et improviser une réponse à partir de
            # ça (c'est très probablement la cause du cas réel où le bon
            # outil analyser_structure_du_rapport avait été appelé, mais où
            # capture_analyse n'a jamais été renseigné). Réponse sûre,
            # déterministe, hors historique — comme MARQUEUR_AUCUN_RAPPORT.
            if isinstance(resultat_texte, str) and resultat_texte.startswith(MARQUEUR_ERREUR_ANALYSE):
                print(f"   ❌ Échec technique de {nom_outil} — réponse sûre renvoyée "
                      f"directement (hors historique). Détail : {resultat_texte}")
                return (
                    MESSAGE_ERREUR_ANALYSE.get(langue_detectee, MESSAGE_ERREUR_ANALYSE["français"]),
                    False,
                )

            # BUG 7 : une analyse RÉELLE vient d'avoir lieu (capture_analyse
            # rempli par l'outil ci-dessus) — on court-circuite ICI, sans
            # jamais repasser par le LLM pour "reformuler" ce résultat.
            # C'est la seule protection fiable contre l'invention répétée
            # de jugements qualitatifs qu'aucun agent ne produit jamais
            # (voir _formater_analyse_deterministe pour le détail des cas
            # observés en prod).
            if nom_outil in NOMS_ANALYSE_PAR_OUTIL and capture_analyse.get("outil") == nom_outil:
                print(f"   ✅ Résultat réel de {nom_outil} capturé — réponse formatée "
                      f"déterministiquement, sans passage par le LLM.")
                return _formater_analyse_deterministe(nom_outil, langue_detectee, capture_analyse), True

            # DIAGNOSTIC (nouveau) : un outil d'analyse a été appelé (nom_outil
            # est bien l'un des 4) mais capture_analyse ne correspond PAS —
            # cas anormal qui ne devrait normalement jamais arriver si l'outil
            # s'est exécuté jusqu'au bout. On logue précisément l'état pour
            # diagnostiquer (ex: exception partielle dans l'agent, capturée
            # ci-dessus, avant que capture["outil"] n'ait pu être renseigné).
            if nom_outil in NOMS_ANALYSE_PAR_OUTIL:
                print(f"   ⚠️  {nom_outil} appelé mais capture_analyse ne correspond pas "
                      f"(capture_analyse={capture_analyse!r}) — résultat brut de l'outil : "
                      f"{str(resultat_texte)[:500]!r}")

            messages.append(ToolMessage(content=str(resultat_texte), tool_call_id=appel["id"]))

    return ("Désolé, je n'ai pas réussi à formuler une réponse claire après plusieurs "
            "tentatives. Peux-tu reformuler ta question ?"), True