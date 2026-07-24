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

from config import LLM_MODEL, LLM_TEMPERATURE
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


def detecter_langue_message(message: str) -> str:
    """
    Détecte la langue du message de l'utilisateur de façon déterministe,
    pour ne plus dépendre uniquement de la capacité du LLM à suivre la
    RÈGLE 1 du prompt système (faille observée : "hi" -> réponse en
    français). Utilise langdetect si disponible ; sinon, repli sur une
    heuristique de mots-clés fr/en (suffisant pour des messages de chat
    courts, contrairement à une détection de langue de document entier).

    Retourne un nom de langue en toutes lettres directement injectable
    dans une instruction ("réponds en {langue}"), ou le code ISO brut
    si la langue détectée n'est pas dans NOMS_LANGUES.
    """
    message = (message or "").strip()
    if not message:
        return "français"

    if _detect_langue_lib is not None:
        try:
            code = _detect_langue_lib(message)
            return NOMS_LANGUES.get(code, code)
        except Exception:
            pass  # message trop court/ambigu pour langdetect -> repli heuristique

    mots = re.findall(r"[a-zàâäéèêëïîôöùûüç']+", message.lower())
    score_fr = sum(1 for m in mots if m in _MOTS_FRANCAIS_COURANTS)
    score_en = sum(1 for m in mots if m in _MOTS_ANGLAIS_COURANTS)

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


MESSAGE_SALUTATION = {
    "français": "Salut ! Comment puis-je t'aider aujourd'hui ?",
    "anglais": "Hi! How can I help you today?",
}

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
   solution. Si l'outil ne fournit pas de solution explicite pour un
   point (structure, langue, contenu), propose toi-même une correction
   concrète et actionnable pour cette erreur précise, jamais un conseil
   générique.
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
films, recettes, météo, code informatique général...), n'appelle aucun
outil et réponds EXACTEMENT ce texte, SANS AUCUN GUILLEMET autour, dans
LA MÊME LANGUE que le message de l'utilisateur :
- en français : Je suis un assistant spécialisé dans l'aide à la rédaction et l'évaluation des rapports PFE. Je ne peux pas t'aider sur ce sujet — pose-moi plutôt une question sur ton rapport, sa bibliographie, sa structure, son contenu ou sa langue !
- en anglais : I'm an assistant specialized in helping with writing and evaluating final-year project reports. I can't help you with this topic — ask me instead about your report, its bibliography, structure, content, or language!
- pour toute autre langue : une traduction fidèle et naturelle de ce message dans cette langue.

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
- "comment citer un site web en APA 7 ?" -> RÈGLE 2 (dans le sujet), utilise un outil.
- "ma bibliographie est-elle bonne ?" -> RÈGLE 2 (dans le sujet), utilise un outil.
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


def construire_outils(texte_rapport: str | None, chemin_pdf_rapport: str | None = None) -> list:
    """
    Construit la liste des outils disponibles pour CETTE conversation
    précise. texte_rapport (et chemin_pdf_rapport, utilisé par l'agent
    structure pour l'OCR de la page de garde) sont capturés par
    fermeture — le LLM n'y a jamais accès directement, il appelle
    juste l'outil par son nom.
    """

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
        resultat = analyser_bibliographie(texte_rapport)
        lignes = [
            f"Score bibliographie : {resultat.score}/10 (priorité {resultat.priorite})",
            f"Résumé : {resultat.resume}",
        ]
        if resultat.erreurs:
            lignes.append(f"Erreurs détectées ({resultat.nombre_erreurs}) :")
            # Liste complète (pas de troncature) : chaque erreur contient
            # déjà l'URL exacte quand elle concerne un lien inaccessible
            # (voir agent_biblio.py), donc rien à couper ici sous peine
            # de perdre cette information avant même qu'elle atteigne le LLM.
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
        resultat = analyser_langue(texte_rapport)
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
        resultat = analyser_contenu(texte_rapport)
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
        resultat = analyser_structure(texte_rapport)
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


def repondre(message_utilisateur: str, historique: list, texte_rapport: str | None = None, chemin_pdf_rapport: str | None = None) -> str:
    """
    Fonction principale du chatbot : reçoit un message, exécute la
    boucle de tool calling (le LLM peut appeler plusieurs outils avant
    de répondre), et renvoie la réponse finale en texte.

    historique : liste de messages LangChain (HumanMessage/AIMessage)
    des tours précédents de la conversation, pour garder le contexte.
    """
    # BUG 3 : salutation pure ("hi", "salut"...) -> réponse cannée
    # immédiate, sans jamais appeler le LLM (voir detecter_salutation_pure
    # ci-dessus : le LLM classe parfois ce cas à tort en hors-sujet et/ou
    # ignore la langue attendue).
    langue_salutation = detecter_salutation_pure(message_utilisateur)
    if langue_salutation is not None:
        print("   👋 Salutation pure détectée — réponse cannée, sans appel LLM.")
        return MESSAGE_SALUTATION.get(langue_salutation, MESSAGE_SALUTATION["français"])

    outils = construire_outils(texte_rapport, chemin_pdf_rapport)
    outils_par_nom = {o.name: o for o in outils}

    llm = ChatOllama(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    llm_avec_outils = llm.bind_tools(outils)

    # BUG 1 (langue) : détection déterministe de la langue de CE message
    # précis. IMPORTANT : ce rappel est concaténé DANS le même
    # SystemMessage que PROMPT_SYSTEME (un seul message système au total),
    # plutôt que placé dans un second SystemMessage séparé juste avant le
    # message utilisateur — un deuxième message système intercalé s'est
    # révélé peu fiable avec le template de chat d'Ollama/llama3.1 (il
    # continuait d'être ignoré, cf. capture "hi" -> réponse en français
    # malgré le rappel). Un seul system prompt, reconstruit à chaque
    # appel avec la langue du tour courant, est beaucoup plus robuste.
    langue_detectee = detecter_langue_message(message_utilisateur)
    prompt_systeme_final = PROMPT_SYSTEME + (
        f"\n\nRAPPEL POUR CE TOUR PRÉCIS : la langue détectée du message de "
        f"l'utilisateur ci-dessous est « {langue_detectee} ». Réponds-lui "
        f"UNIQUEMENT dans cette langue, même si l'historique ou les résultats "
        f"d'outils sont dans une autre langue."
    )

    messages = (
        [SystemMessage(content=prompt_systeme_final)]
        + list(historique)
        + [HumanMessage(content=message_utilisateur)]
    )

    for _ in range(MAX_ITERATIONS_OUTILS):
        reponse = llm_avec_outils.invoke(messages)
        messages.append(reponse)

        if not getattr(reponse, "tool_calls", None):
            print("   💬 Le LLM répond directement, sans appeler aucun outil.")
            return reponse.content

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
                    resultat_texte = f"Erreur lors de l'exécution de l'outil : {e}"

            # BUG 2 (message vague sans rapport) : on ne laisse plus le LLM
            # reformuler ce cas à sa façon — réponse déterministe, claire
            # et actionnable, directement dans la langue détectée plus haut.
            if isinstance(resultat_texte, str) and resultat_texte.startswith(MARQUEUR_AUCUN_RAPPORT):
                print("   📎 Aucun rapport chargé — réponse cannée renvoyée directement.")
                return _message_canne_aucun_rapport(nom_outil, langue_detectee)

            messages.append(ToolMessage(content=str(resultat_texte), tool_call_id=appel["id"]))

    return ("Désolé, je n'ai pas réussi à formuler une réponse claire après plusieurs "
            "tentatives. Peux-tu reformuler ta question ?")