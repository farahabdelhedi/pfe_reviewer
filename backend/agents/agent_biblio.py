from langchain_ollama import OllamaLLM
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from pydantic import BaseModel
from utils import rag
from utils import verification_liens
import json
import re

# ── 1. Le modèle de sortie structurée ──────────────────────────
class ResultatBiblio(BaseModel):
    score: int                  # note sur 10
    priorite: str               # "haute", "moyenne" ou "basse"
    nombre_erreurs: int         # combien d'erreurs trouvées
    erreurs: list[str]          # liste des erreurs détectées
    resume: str                 # résumé en une phrase
    page_debut: int | None = None   # 1ère page (base 1) de la zone bibliographie/webographie analysée
    page_fin: int | None = None     # dernière page (base 1) de cette zone
    pages_info: str = ""            # texte prêt à afficher, ex: "page 124 → page 126 (3 pages)"

# ── 2. Le prompt spécialisé (avec emplacement pour le contexte RAG) ──
PROMPT_BIBLIO = """
Tu es un expert en bibliographie académique.
Analyse la section bibliographie de ce rapport PFE.

Vérifie ces points précis :
- Les références ont-elles un format cohérent (auteur, titre, année, source) ? Cite l'exemple précis de la référence en défaut, et indique le format corrigé exact à utiliser à la place.
- Concernant l'ACCESSIBILITÉ des liens : NE JUGE JAMAIS toi-même si un lien "fonctionne"
  ou est "cassé" — tu ne peux pas le savoir en lisant du texte. Un résultat de
  VÉRIFICATION RÉELLE (faite par un outil, pas par toi) est fourni ci-dessous :
  base-toi UNIQUEMENT dessus pour ce point.
  S'IL Y A des liens internet dans la bibliographie : ont-ils une date de dernière consultation ?
  Si la bibliographie ne contient AUCUN lien internet (aucune URL, aucun site web cité), ignore
  complètement ce point — ne le mentionne pas dans les erreurs.
- Y a-t-il des doublons ? Cite les deux entrées concernées, et précise laquelle garder et laquelle supprimer.
- Les sources sont-elles fiables (pas de Wikipedia, blogs personnels) ? Si oui, propose une source académique de remplacement pour ce même sujet.

RÈGLE ABSOLUE — CHAQUE ERREUR DOIT AVOIR UNE SOLUTION CONCRÈTE :
il ne suffit jamais de constater un problème, tu dois TOUJOURS donner la
correction exacte et actionnable qui va avec, comme le ferait un vrai
correcteur académique professionnel. N'écris jamais une solution vague
du type "à corriger" ou "à vérifier" — donne la valeur, le format ou
l'action précise à appliquer. Chaque string de la liste "erreurs" DOIT
suivre EXACTEMENT ce format, sans exception :
"<description précise du problème avec citation exacte de la référence en défaut> → Solution : <correction concrète et actionnable>"
{regles_rag}
IMPORTANT : si des règles de référence sont fournies ci-dessus, base ton
évaluation du FORMAT sur ces règles précises plutôt que sur ta seule
mémoire de la norme — cite la règle violée quand tu signales une erreur.

RÉSULTAT DE LA VÉRIFICATION AUTOMATIQUE DES LIENS (faite par un outil réseau réel, pas par toi) :
{resultat_verification_liens}

RÈGLE STRICTE : n'écris JAMAIS "ce lien ne fonctionne pas / n'est pas accessible / est cassé"
sauf pour une URL listée ci-dessus comme "❌ INACCESSIBLE". N'invente aucun jugement
d'accessibilité de ta propre initiative — tu n'as aucun moyen de le vérifier toi-même.

NE JUGE JAMAIS une référence sur son ANCIENNETÉ (année de publication trop vieille,
"pas assez récente", etc.) : ce critère n'est PAS évalué dans cette analyse — une
source ancienne peut rester parfaitement pertinente (norme, référence fondatrice,
document toujours en vigueur...). Ne signale JAMAIS un problème de ce type, même si
une référence te semble ancienne.

Voici le texte du rapport :
{texte}

Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni après :
{{
    "score": <nombre entier entre 0 et 10>,
    "priorite": <"haute" si score < 5, "moyenne" si score entre 5 et 7, "basse" si score > 7>,
    "nombre_erreurs": <nombre entier>,
    "erreurs": [<liste de strings, CHAQUE string au format EXACT "<problème avec citation exacte> → Solution : <correction concrète et actionnable>", jamais un problème seul sans sa solution>],
    "resume": <une seule phrase résumant l'état de la bibliographie>
}}
"""

RAG_COLLECTION = "biblio_apa7"

TAILLE_MAX_SECTION_BIBLIO = 20000  # plafond pour ne pas envoyer un rapport entier au LLM


# ── 2bis. Extraction de la section bibliographie — PAR PAGE (fiable) ──
# avec repli sur l'ancienne méthode par regex si nécessaire ───────────

_MOTIF_LIGNE_NUMERO_SEUL = re.compile(r'^[ \t]*\d{1,4}[ \t]*$', re.MULTILINE)
_MOTIF_LIGNE_ENTETE_CHAPITRE = re.compile(r'^[ \t]*(?:chapitre|chapter)\s+\d+[.:]?.*$', re.IGNORECASE | re.MULTILINE)


def _nettoyer_artefacts_entete_pied_page(texte: str) -> str:
    """
    Retire de la zone bibliographie deux artefacts fréquents de mise en
    page PDF qui se retrouvent mélangés au texte lors de la concaténation
    de plusieurs pages (texte_zone fait un simple "\n".join des pages) :
      1. Une ligne composée UNIQUEMENT d'un nombre (1 à 4 chiffres) —
         quasi toujours un numéro de page de pied/en-tête isolé.
      2. Une ligne "Chapitre N. <titre>" / "Chapter N. <titre>" — un
         en-tête de page qui persiste parfois sur les pages suivantes
         (y compris la bibliographie) selon le gabarit du document.

    Cas réel observé : "...International Organization for Standardization,
    2011.\n105\n\nChapitre 4.Realization and Performance Indicators\n[10]..."
    — "105" et "Chapitre 4.Realization..." n'appartiennent PAS à la
    référence [9] (ISO/IEC 25010), ce sont des artefacts de mise en page
    qui, sans ce nettoyage, se retrouvaient fusionnés dans le texte de la
    référence par _extraire_entrees_bibliographie() et étaient signalés à
    tort comme "référence trop ancienne" avec une citation garbled.

    Sans risque de retirer du vrai contenu : une référence bibliographique
    réelle ne commence jamais une ligne par "Chapitre N."/"Chapter N.",
    et un numéro seul sur sa ligne n'est jamais, dans une bibliographie,
    une information utile en lui-même.
    """
    texte = _MOTIF_LIGNE_NUMERO_SEUL.sub('', texte)
    texte = _MOTIF_LIGNE_ENTETE_CHAPITRE.sub('', texte)
    return texte


def _extraire_section_bibliographie_par_pages(chemin_pdf: str) -> tuple[str, int, int] | None:
    """
    Utilise la détection PAGE PAR PAGE (utils.pdf_reader.lire_pages +
    utils.detection_zones.localiser_zones) pour récupérer EXACTEMENT les
    pages de la zone Bibliographie/Webographie du rapport — bien plus
    fiable qu'une recherche de motif sur le texte fusionné : le titre
    "Bibliographie"/"Webographie" détecté PAR PAGE ne peut pas être
    confondu avec une mention isolée du mot au milieu d'une phrase de
    contenu (ex: "cette bibliographie technique montre que..."), et la
    zone couvre AUTOMATIQUEMENT toutes les pages jusqu'à la zone
    suivante (annexes, ou fin du document) — donc bibliographie ET
    webographie sont incluses ensemble, même étalées sur plusieurs
    pages, sans qu'on ait besoin de deviner où elles s'arrêtent.

    Retourne (texte, page_debut_base1, page_fin_base1), ou None si
    aucune bibliographie n'a pu être localisée par cette méthode (PDF
    illisible, zone non détectée...) — l'appelant doit alors basculer
    sur l'ancienne méthode par regex en repli, jamais planter. Les
    numéros de page renvoyés sont en base 1 (1 = première page), pour
    affichage direct à l'utilisateur.
    """
    from utils.pdf_reader import lire_pages
    from detection_zones import localiser_zones, calculer_bornes_zones, texte_zone

    pages = lire_pages(chemin_pdf)
    if not pages:
        print("   ⚠️  Détection par page : impossible de lire le PDF page par page.")
        return None

    zones = localiser_zones(pages)
    if zones.get("bibliographie") is None:
        print("   ⚠️  Détection par page : aucune zone Bibliographie/Webographie localisée.")
        return None

    bornes = calculer_bornes_zones(zones)
    debut, fin = bornes["bibliographie"]
    texte = texte_zone(pages, debut, fin + 1)
    texte = _nettoyer_artefacts_entete_pied_page(texte)

    if not texte.strip():
        return None

    if len(texte) > TAILLE_MAX_SECTION_BIBLIO:
        print(f"   ℹ️  Zone bibliographie ({len(texte)} caractères) plafonnée à "
              f"{TAILLE_MAX_SECTION_BIBLIO} caractères pour le prompt LLM.")
        texte = texte[:TAILLE_MAX_SECTION_BIBLIO]

    print(f"   📄 Bibliographie/Webographie localisée par page : page {debut + 1} → "
          f"page {fin + 1} ({fin - debut + 1} page(s), {len(texte)} caractère(s)).")
    return texte, debut + 1, fin + 1


def _extraire_section_bibliographie(texte_rapport: str, taille_max: int = TAILLE_MAX_SECTION_BIBLIO) -> str:
    """
    REPLI — utilisé UNIQUEMENT si chemin_pdf n'est pas fourni à
    analyser_bibliographie(), ou si la détection par page (voir
    _extraire_section_bibliographie_par_pages) n'a rien donné.

    Extrait le texte à partir du titre "Bibliographie"/"Bibliography" (ou
    "Webographie"/"Webography"/"Références"/"Works cited") jusqu'à la fin
    du document, plutôt que de prendre aveuglément les N derniers
    caractères du RAPPORT ENTIER.
    """
    motifs = [
        r'^\s*bibliograph(?:y|ie)\s*$',
        r'^\s*webograph(?:y|ie)\s*$',
        r'^\s*r[ée]f[ée]rences?\s*$',
        r'^\s*works?\s+cited\s*$',
    ]
    pattern = '|'.join(f'(?:{m})' for m in motifs)

    seuil = len(texte_rapport) * 0.5  # la biblio est presque toujours dans la 2e moitié du rapport
    matches = [
        m for m in re.finditer(pattern, texte_rapport, re.IGNORECASE | re.MULTILINE)
        if m.start() >= seuil
    ]

    if matches:
        debut = matches[0].start()
        section = texte_rapport[debut:]
        if len(section) > taille_max:
            section = section[:taille_max]
        return section

    print("   ⚠️  Section Bibliographie/Webographie introuvable par titre — "
          "repli sur les derniers caractères du document (moins fiable sur un long rapport).")
    return texte_rapport[-8000:]


def _obtenir_texte_bibliographie(texte_rapport: str, chemin_pdf: str | None) -> tuple[str, int | None, int | None]:
    """
    Point d'entrée unique pour récupérer le texte de la zone
    bibliographie/webographie à analyser, ainsi que les numéros de page
    (base 1) qu'elle couvre — pour affichage direct à l'utilisateur :
      1. Si chemin_pdf est fourni, tente la détection PAR PAGE (fiable,
         couvre automatiquement les zones multi-pages) — voir
         _extraire_section_bibliographie_par_pages.
      2. Repli sur l'ancienne méthode par regex sur le texte fusionné
         si chemin_pdf n'est pas fourni, si la lecture par page échoue,
         ou si aucune zone bibliographie n'a été localisée par cette
         méthode — jamais bloquant, dégradation propre. Dans ce cas,
         les numéros de page sont inconnus (None, None).
    """
    if chemin_pdf:
        try:
            resultat = _extraire_section_bibliographie_par_pages(chemin_pdf)
            if resultat:
                texte, page_debut, page_fin = resultat
                return texte, page_debut, page_fin
        except Exception as e:
            print(f"   ⚠️  Détection par page indisponible ({e}) — repli sur l'ancienne méthode.")

    print("   ℹ️  Extraction de la bibliographie par repli (regex sur texte fusionné) — "
          "numéros de page inconnus avec cette méthode.")
    return _extraire_section_bibliographie(texte_rapport), None, None


def _contient_annee(texte: str) -> bool:
    """Détecte une année (1900-2099) dans un texte, entre parenthèses ou non."""
    return bool(re.search(r'\((?:19|20)\d{2}\)|\b(?:19|20)\d{2}\b', texte))


def _contient_source(texte: str) -> bool:
    """Détecte des indices qu'une source/éditeur est bien présente dans la citation."""
    return bool(re.search(r'journal|revue|éditeur|edition|press|university|vol\.|pp\.', texte, re.IGNORECASE))


def _est_auto_contradictoire_biblio(erreur: str) -> bool:
    """
    Rejette une erreur bibliographique qui se contredit elle-même :
    - elle affirme "aucune année"/"aucune source" alors que la citation
      collée dans le même texte en contient une,
    - elle propose une classification hasardeuse marquée d'un "?"
      (ex: "(Wikipedia ?)"), signe que le modèle devine sans base.
    Même logique que le filtre d'auto-contradiction de agent_langue.py.
    """
    e_lower = erreur.lower()

    if "aucune année" in e_lower and _contient_annee(erreur):
        return True
    if "aucune source" in e_lower and _contient_source(erreur):
        return True
    if re.search(r'\([^)]*\?\)', erreur):
        return True

    return False


def _extraire_parenthese_finale(texte: str) -> str:
    """
    Extrait le contenu entre la première parenthèse ouvrante et la
    dernière parenthèse fermante de la phrase.
    """
    texte = texte.strip()
    debut = texte.find('(')
    fin = texte.rfind(')')
    if debut == -1 or fin == -1 or fin <= debut:
        return ""
    return texte[debut + 1:fin]


def _est_jugement_anciennete(erreur: str) -> bool:
    """
    Rejette TOUTE erreur qui juge une référence sur son ancienneté — ce
    critère a été retiré du produit : une source ancienne peut rester
    tout à fait pertinente (norme, papier fondateur, référence encore
    d'actualité dans son domaine...), et un seuil d'année fixe produit
    trop de faux positifs pour être fiable. Le prompt ne demande plus ce
    jugement au LLM, mais ce filtre reste un garde-fou défensif au cas
    où il en formulerait un malgré tout (comportement résiduel possible
    d'un LLM, même avec une consigne explicite de ne pas le faire).
    """
    e_lower = erreur.lower()
    return any(m in e_lower for m in ["récent", "ancienne", "ancien", "obsolète", "désuet", "périmée"])


def _est_reproche_fantome(erreur: str, texte_source: str) -> bool:
    """
    Rejette un reproche de format/fiabilité vide ou non ancré.
    """
    e_lower = erreur.lower()
    concerne_format_ou_fiabilite = "format" in e_lower or "fiable" in e_lower
    if not concerne_format_ou_fiabilite:
        return False

    citation = _extraire_parenthese_finale(erreur)
    if not citation:
        return False

    fragment = citation[:40].strip().lower()
    if fragment and fragment not in texte_source.lower():
        return True

    mots_defaut_concret = [
        "sans année", "sans auteur", "sans date", "sans titre",
        "sans source", "sans éditeur", "manque", "absence de",
        "incomplet", "incomplète", "manquant", "manquante",
    ]
    a_un_defaut_precis = any(m in e_lower for m in mots_defaut_concret)

    if not a_un_defaut_precis and _contient_annee(citation) and _contient_source(citation):
        return True

    return False


def _est_jugement_accessibilite_non_confirme(erreur: str, urls_cassees: list[str]) -> bool:
    """
    Rejette toute erreur qui affirme qu'un lien est cassé / inaccessible /
    ne fonctionne pas, SAUF si elle correspond réellement à une URL
    confirmée inaccessible par la vérification HTTP réelle.
    """
    e_lower = erreur.lower()
    mots_accessibilite = [
        "inaccessible", "n'est pas accessible", "pas accessibles", "non accessible",
        "ne fonctionne pas", "non fonctionnel", "lien cassé", "lien mort",
        "incorrect ou non fonctionnel", "lien brisé", "liens sont incorrects",
        "code http 4", "code http 5", "erreur 404", "erreur 403", "erreur 500",
    ]
    concerne_accessibilite = any(m in e_lower for m in mots_accessibilite)
    if not concerne_accessibilite:
        return False

    return not any(url in erreur for url in urls_cassees)


# Formulations génériques par lesquelles le LLM accuse une référence de
# n'avoir "aucun" des éléments obligatoires.
_MOTIFS_RECLAMATION_ELEMENTS_OBLIGATOIRES = [
    "éléments obligatoires", "elements obligatoires",
    "informations obligatoires", "champs obligatoires",
]

_PREFIXES_A_IGNORER_POUR_IDENTIFIANT = [
    "la référence", "la reference", "cette référence", "cette reference",
    "la citation", "l'entrée", "l'entree", "la source",
]


def _identifiant_reference(erreur: str) -> str | None:
    """
    Extrait le fragment "Auteur (Année)" qui identifie la référence
    visée par l'erreur.
    """
    e = erreur.strip()
    e_lower = e.lower()
    for prefixe in _PREFIXES_A_IGNORER_POUR_IDENTIFIANT:
        if e_lower.startswith(prefixe):
            e = e[len(prefixe):].strip()
            break
    m = re.search(r"([A-ZÉÈÀÙÂÊÎÔÛ][^()\n]{1,60}?\(((?:19|20)\d{2})\))", e)
    return m.group(1).strip() if m else None


def _est_reproche_elements_obligatoires_infonde(erreur: str, texte_source: str) -> bool:
    """
    Rejette un reproche générique "éléments obligatoires manquants"
    quand la référence visée a en fait la structure complète attendue.
    """
    e_lower = erreur.lower()
    if not any(m in e_lower for m in _MOTIFS_RECLAMATION_ELEMENTS_OBLIGATOIRES):
        return False

    identifiant = _identifiant_reference(erreur)
    if not identifiant or identifiant not in texte_source:
        return False

    position = texte_source.find(identifiant)
    fin_ligne = texte_source.find("\n\n", position)
    if fin_ligne == -1 or fin_ligne - position > 300:
        fin_ligne = min(len(texte_source), position + 250)
    citation_reelle = texte_source[position:fin_ligne].strip()

    apres_annee = re.split(r"\((?:19|20)\d{2}\)\s*\.?", citation_reelle, maxsplit=1)
    reste = apres_annee[1] if len(apres_annee) > 1 else ""
    segments = [s.strip() for s in reste.split(".") if s.strip()]

    return len(segments) >= 2


def _est_reproche_consultation_sans_lien(erreur: str) -> bool:
    """
    Rejette un reproche de "date de consultation manquante" qui ne cite
    aucune URL réelle.
    """
    e_lower = erreur.lower()
    if "consultation" not in e_lower:
        return False
    return not re.search(r'https?://|www\.', erreur, re.IGNORECASE)


# CORRECTIF : le motif ne reconnaissait que "consulté le", "date de
# consultation", "accessed on", "retrieved on/from", "consulted on" —
# une formulation APA tout aussi valide et très courante comme
# "Dernier accès : Mai 2025" (ou "Date d'accès", "Last accessed"...)
# n'était reconnue par AUCUNE de ces branches, donc un lien pourtant
# correctement daté était signalé à tort comme "sans date de dernière
# consultation" (cas réel observé : "[1] https://www.pwc.com/gx.
# (Dernier accès : Mai 2025)." marqué comme manquant). Élargi pour
# couvrir les formulations "accès" (FR) et "accessed"/"last accessed"
# (EN), en plus des formulations déjà couvertes.
_MOIS = r"""
janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|
septembre|octobre|novembre|décembre|decembre|
january|february|march|april|may|june|july|august|
september|october|november|december|
jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec
"""
PATTERN_DATE_CONSULTATION = re.compile(
    rf"""
    (?:

        ##################################################
        # Français
        ##################################################

        consult[eé](?:e|s)?(?:\s+(?:le|en))?|

        consultation|

        date\s+de\s+consultation|

        derni[eè]r(?:e)?\s+consultation|

        dernier\s+acc[eè]s|

        date\s+d['’]acc[eè]s|

        acc[eè]s

        |

        ##################################################
        # Anglais
        ##################################################

        accessed(?:\s+on)?|

        access\s+date|

        date\s+accessed|

        last\s+accessed|

        last\s+access|

        retrieved(?:\s+on)?|

        retrieval\s+date|

        viewed(?:\s+on)?|

        visited(?:\s+on)?|

        accessed\s+date

    )

    \s*

    [:=\-]?

    \s*

    \(?

    \s*

    (

        ############################################
        # 2025-08-12
        ############################################

        \d{{4}}[/-]\d{{1,2}}[/-]\d{{1,2}}

        |

        ############################################
        # 12-08-2025
        ############################################

        \d{{1,2}}[/-]\d{{1,2}}[/-]\d{{4}}

        |

        ############################################
        # 12 août 2025
        ############################################

        \d{{1,2}}\s+(?:{_MOIS})\s+\d{{4}}

        |

        ############################################
        # août 2025
        ############################################

        (?:{_MOIS})\s+\d{{4}}

        |

        ############################################
        # August 30, 2025
        ############################################

        (?:{_MOIS})\s+\d{{1,2}},?\s+\d{{4}}

        |

        ############################################
        # 2025
        ############################################

        (?:19|20)\d{{2}}

    )

    \s*

    \)?

    """,
    re.IGNORECASE | re.VERBOSE,
)

# Les URLs extraites d'un PDF peuvent être coupées par des retours
# à la ligne ou des espaces. Ce motif permet de retrouver une URL
# même si elle est répartie sur plusieurs lignes.
def _references_web_de_la_webographie(texte_biblio: str) -> list:
    """
    Extrait les références web COMPLÈTES (URL + texte de la référence)
    situées UNIQUEMENT dans la section Webographie du rapport — jamais
    dans la bibliographie académique au sens strict (articles, ouvrages,
    thèses), qui n'est pas soumise à l'exigence de date de consultation
    (voir _position_debut_webographie). Liste vide si aucun titre
    "Webographie" n'est trouvé — comportement inchangé par rapport à
    l'ancienne version : dans ce cas, aucun contrôle propre à la
    webographie n'est appliqué plutôt que de risquer une pénalité
    infondée sur une bibliographie qui ne sépare pas les deux.
    """
    position_webographie = _position_debut_webographie(texte_biblio)
    if position_webographie is None:
        return []
    texte_webographie = texte_biblio[position_webographie:]
    return verification_liens.extraire_references_web(texte_webographie)


def _references_sans_date_consultation(references: list) -> list[str]:
    """
    Parmi des références web (voir _references_web_de_la_webographie),
    retourne les URLs dont le texte de référence COMPLET
    (reference.texte_reference) ne contient AUCUNE date de consultation
    reconnue.

    Différence clé avec l'ancienne _urls_sans_date_consultation() :
    reference.texte_reference EST DÉJÀ exactement le passage qui
    appartient à cette référence — calculé UNE SEULE FOIS à
    l'extraction (voir verification_liens.extraire_references_web),
    jamais redevinée ici par une recherche de "l'URL suivante". Élimine
    par construction le cas où une date appartenant en réalité à la
    référence suivante était comptée à tort pour celle-ci (ou
    l'inverse).
    """
    manquantes = []
    for reference in references:
        texte_recolle = _recoller_mots_coupes(reference.texte_reference)
        if not PATTERN_DATE_CONSULTATION.search(texte_recolle):
            manquantes.append(reference.url)
    return manquantes


def _references_sources_non_fiables_connues(references: list) -> list[tuple[str, str]]:
    """
    Détecte, parmi des références web, celles dont le DOMAINE de l'URL
    (reference.url — jamais un texte libre approximatif autour) est
    connu comme non académique (voir DOMAINES_NON_FIABLES_CONNUS).
    """
    trouvees = []
    for reference in references:
        for domaine, explication in DOMAINES_NON_FIABLES_CONNUS.items():
            if domaine in reference.url.lower():
                trouvees.append((reference.url, explication))
                break
    return trouvees

# CORRECTIF : la mise en page PDF coupe parfois un mot en fin de ligne
# avec un tiret ("Dernier ac-\ncès : Mai 2025" au lieu de "Dernier
# accès : Mai 2025") — cas réel observé, où le lien était pourtant bien
# daté mais signalé à tort comme "sans date de dernière consultation"
# car "ac-" et "cès" sont deux fragments qu'aucun motif regex ne peut
# reconnaître comme un seul mot "accès". _MOTIF_COUPURE_MOT recolle ces
# coupures (tiret + retour à la ligne) AVANT la recherche du motif de
# date de consultation — appliqué uniquement sur la petite fenêtre de
# texte examinée après chaque URL, jamais sur le document entier, donc
# sans risque de fausser autre chose.
_MOTIF_COUPURE_MOT = re.compile(r'-\s*\n\s*')


def _recoller_mots_coupes(texte: str) -> str:
    """Recolle un mot coupé en fin de ligne par un tiret + retour à la
    ligne (artefact de mise en page PDF), ex: "ac-\ncès" -> "accès"."""
    return _MOTIF_COUPURE_MOT.sub('', texte)


# CORRECTIF (nouvelle règle) : la date de dernière consultation n'est
# une exigence académique que pour les liens WEB "vivants" (webographie)
# — un contenu qui peut changer ou disparaître dans le temps. Pour la
# BIBLIOGRAPHIE au sens strict (articles de recherche, ouvrages, normes,
# thèses... identifiés par auteur/année/éditeur, même quand la citation
# inclut un DOI ou un lien vers l'éditeur), cette exigence ne s'applique
# PAS : ce sont des documents permanents, pas des pages web volatiles.
# On détecte donc la frontière entre les deux sections dans la zone déjà
# extraite, et seuls les liens situés APRÈS le titre "Webographie" (ou
# équivalent) sont soumis à cette règle. Si le rapport ne sépare pas
# explicitement les deux (aucun titre "Webographie" trouvé), aucun lien
# n'est signalé sur ce critère — on préfère ne rien signaler à tort
# plutôt que de pénaliser des références académiques légitimes.
_PATTERN_DEBUT_WEBOGRAPHIE = re.compile(
    r"^\s*(webographie|webography|sitographie)\s*$",
    re.IGNORECASE | re.MULTILINE
)


def _position_debut_webographie(texte_biblio: str) -> int | None:
    """Position (index caractère) du titre 'Webographie' dans la zone
    déjà extraite, ou None si la bibliographie et la webographie ne
    sont pas séparées par un titre distinct dans ce rapport."""
    m = _PATTERN_DEBUT_WEBOGRAPHIE.search(texte_biblio)
    return m.start() if m else None



DOMAINES_NON_FIABLES_CONNUS = {
    "wikipedia.org": (
        "Wikipedia est une encyclopédie collaborative modifiable par "
        "n'importe qui et n'est pas considérée comme une source fiable "
        "pour un travail académique."
    ),
}


def _retirer_erreurs_url_categorie(url: str, mots_categorie: list[str], erreurs: list) -> list:
    """
    Retire de la liste toute erreur mentionnant cette URL pour CE type
    précis de problème (accessibilité / date de consultation / fiabilité).
    """
    return [
        e for e in erreurs
        if not (url in e and any(m in e.lower() for m in mots_categorie))
    ]


_MOTIF_PLACEHOLDER_NON_REMPLI = re.compile(r'<[^<>]{3,80}>')


def _est_placeholder_non_rempli(erreur: str) -> bool:
    """
    Rejette une "erreur" qui n'est en réalité que le gabarit d'exemple du
    prompt recopié tel quel par le LLM (ex: "<problème avec citation
    exacte> → Solution : <correction concrète et actionnable>"), au lieu
    d'un vrai problème rempli avec le contenu réel du rapport — cas
    observé en prod : le LLM recopie littéralement les chevrons < >
    du format attendu plutôt que de les remplacer par du texte réel.
    """
    return bool(_MOTIF_PLACEHOLDER_NON_REMPLI.search(erreur))


_MOTS_VIDES_SIGNATURE = {
    "les", "des", "du", "de", "la", "le", "un", "une", "et", "en", "ou",
    "pour", "sur", "aux", "dans", "avec", "editions", "edition", "revue",
    "journal", "tome", "vol", "press", "presses", "university",
}


# Poids retiré à la note sur 10 selon la catégorie de l'erreur — reflète
# la gravité réelle plutôt que de compter chaque erreur de façon identique.
POIDS_PAR_CATEGORIE = [
    (["lien inaccessible", "lien cassé", "inaccessible"], 1.5),  # confirmé par vérif réelle
    (["consultation", "dernière consultation"], 0.5),
    (["wikipedia", "blog"], 2.5),
    (["lien internet", "url"], 0.5),
    (["fiable"], 2.5),
    (["format", "incohérent"], 1.5),
    (["doublon"], 1.0),
]

# CORRECTIF : plafond de pénalité CUMULÉE par catégorie. Sans ce plafond,
# une seule catégorie qui se répète beaucoup (ex: 27 liens sans date de
# consultation, poids 0.5 chacun = 13.5 points) écrase le score à 0
# quelle que soit la gravité réelle du rapport — un rapport avec 30
# bonnes références web mais sans date de consultation était noté pire
# qu'un rapport avec 3 sources Wikipedia non fiables. Chaque catégorie
# est désormais plafonnée AVANT d'être sommée : au-delà du plafond, le
# problème reste listé dans "erreurs" (transparence totale pour
# l'utilisateur, rien n'est caché), mais n'aggrave plus le score au-delà
# de ce plafond raisonnable pour cette catégorie précise.
PENALITE_MAX_PAR_CATEGORIE = {
    "consultation": 3.0,
    "wikipedia": 5.0,
    "format": 4.0,
    "doublon": 3.0,
}


def _poids_erreur(erreur: str) -> float:
    """Détermine le poids (gravité) d'une erreur bibliographique selon sa catégorie."""
    e_lower = erreur.lower()
    for mots_cles, poids in POIDS_PAR_CATEGORIE:
        if any(m in e_lower for m in mots_cles):
            return poids
    return 1.0  # poids par défaut si la catégorie n'est pas reconnue


def _categorie_erreur(erreur: str) -> str:
    """
    Renvoie le nom de catégorie (premier mot-clé de la liste
    POIDS_PAR_CATEGORIE qui matche) — utilisé pour plafonner la
    pénalité cumulée par catégorie plutôt que par erreur individuelle.
    """
    e_lower = erreur.lower()
    for mots_cles, _poids in POIDS_PAR_CATEGORIE:
        if any(m in e_lower for m in mots_cles):
            return mots_cles[0]
    return "autre"


def _recalculer_score_et_resume(erreurs_filtrees: list) -> tuple:
    """
    Recalcule score/priorité/résumé de façon déterministe à partir des
    erreurs qui ont survécu au filtrage, pondérées par leur gravité
    (voir POIDS_PAR_CATEGORIE), avec un plafond de pénalité CUMULÉE par
    catégorie (voir PENALITE_MAX_PAR_CATEGORIE) — sans ce plafond, une
    catégorie répétée beaucoup de fois (ex: dates de consultation
    manquantes) peut à elle seule écraser le score à 0, quelle que soit
    la gravité réelle globale du rapport.
    """
    penalites_par_categorie: dict[str, float] = {}
    for e in erreurs_filtrees:
        e_str = str(e)
        cat = _categorie_erreur(e_str)
        poids = _poids_erreur(e_str)
        penalites_par_categorie[cat] = penalites_par_categorie.get(cat, 0.0) + poids

    penalite_totale = sum(
        min(total, PENALITE_MAX_PAR_CATEGORIE.get(cat, total))
        for cat, total in penalites_par_categorie.items()
    )

    n = len(erreurs_filtrees)
    score = max(0, min(10, round(10 - penalite_totale)))

    if score < 5:
        priorite = "haute"
    elif score <= 7:
        priorite = "moyenne"
    else:
        priorite = "basse"

    if n == 0:
        resume = "Aucun problème bibliographique confirmé après vérification."
    else:
        resume = f"{n} problème(s) bibliographique(s) confirmé(s) après vérification."

    return score, priorite, resume


# ── 3. La fonction principale de l'agent ────────────────────────
def analyser_bibliographie(texte_rapport: str, chemin_pdf: str | None = None) -> ResultatBiblio:
    """
    Prend le texte complet du rapport et analyse sa bibliographie.

    chemin_pdf (nouveau) : chemin du PDF temporaire. S'il est fourni, la
    zone bibliographie/webographie est localisée PAGE PAR PAGE (voir
    _obtenir_texte_bibliographie / _extraire_section_bibliographie_par_pages)
    — bien plus fiable qu'une recherche de motif sur le texte fusionné,
    et couvre automatiquement toutes les pages de la zone même si elle
    s'étend sur plusieurs pages. Sans chemin_pdf, ou si cette détection
    échoue, repli automatique sur l'ancienne méthode par regex.
    """
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_TOKENS
    )

    texte_biblio, page_debut, page_fin = _obtenir_texte_bibliographie(texte_rapport, chemin_pdf)
    print(f"   📑 Section bibliographie/webographie retenue pour l'analyse : "
          f"{len(texte_biblio)} caractères (sur {len(texte_rapport)} au total dans le rapport).")

    if page_debut is not None and page_fin is not None:
        if page_debut == page_fin:
            pages_info = f"page {page_debut}"
        else:
            nb_pages = page_fin - page_debut + 1
            pages_info = f"page {page_debut} → page {page_fin} ({nb_pages} page(s))"
    else:
        pages_info = "pages non déterminées (extraction par repli, sans localisation par page)"

    print("📚 Recherche des règles de format pertinentes (RAG)...")
    chunks_pertinents = rag.rechercher(RAG_COLLECTION, texte_biblio, k=5)
    regles_rag = rag.formater_contexte_rag(
        chunks_pertinents,
        titre="RÈGLES DE FORMAT APA 7 PERTINENTES POUR CE RAPPORT"
    )
    if chunks_pertinents:
        print(f"   ✅ {len(chunks_pertinents)} règle(s) de référence injectée(s)")
    else:
        print("   ⚠️  Aucune règle trouvée — l'agent analysera sans base documentaire "
              "(as-tu lancé `python -m scripts.ingest_biblio` ?)")

    print("🔗 Extraction des références web (URL + texte complet de la référence)...")
    # Une seule extraction, une seule fois : chaque référence porte déjà
    # son URL propre ET son texte complet — toutes les vérifications
    # ci-dessous consomment cette même structure, sans jamais refouiller
    # le texte source par elles-mêmes.
    references_web = verification_liens.extraire_references_web(texte_biblio)
    urls_trouvees = [r.url for r in references_web]

    print("🔗 Vérification réelle de l'accessibilité des liens...")
    resultats_verif = verification_liens.verifier_urls(urls_trouvees)
    urls_cassees = verification_liens.urls_confirmees_inaccessibles(resultats_verif)
    resultat_verification_liens_txt = verification_liens.formater_resultats_verification(resultats_verif)

    references_webographie = _references_web_de_la_webographie(texte_biblio)
    urls_sans_date = _references_sans_date_consultation(references_webographie)
    urls_non_fiables = _references_sources_non_fiables_connues(references_web)

    if urls_trouvees:
        print(f"   🔎 {len(urls_trouvees)} lien(s) détecté(s), "
              f"{len(urls_cassees)} confirmé(s) inaccessible(s), "
              f"{len(urls_sans_date)} sans date de consultation, "
              f"{len(urls_non_fiables)} sur un domaine non fiable connu.")
    else:
        print("   ℹ️  Aucun lien détecté dans la bibliographie.")

    print("🔍 Agent bibliographie en cours d'analyse...")

    prompt_final = PROMPT_BIBLIO.format(
        texte=texte_biblio,
        regles_rag=regles_rag,
        resultat_verification_liens=resultat_verification_liens_txt,
    )
    reponse_brute = llm.invoke(prompt_final)

    print("📥 Réponse reçue, parsing JSON...")

    try:
        debut = reponse_brute.find("{")
        fin = reponse_brute.rfind("}") + 1
        json_propre = reponse_brute[debut:fin]

        donnees = json.loads(json_propre)

        contient_un_lien = bool(re.search(r'https?://|www\.', texte_biblio, re.IGNORECASE))
        erreurs_filtrees = []
        for e in donnees.get("erreurs", []):
            e_lower = str(e).lower()
            if not contient_un_lien and any(mot in e_lower for mot in ["lien internet", "consultation", "url", "site web"]):
                continue
            if _est_auto_contradictoire_biblio(str(e)):
                continue
            if _est_placeholder_non_rempli(str(e)):
                continue
            if _est_reproche_fantome(str(e), texte_biblio):
                continue
            if _est_jugement_anciennete(str(e)):
                continue
            if _est_jugement_accessibilite_non_confirme(str(e), urls_cassees):
                continue
            if _est_reproche_elements_obligatoires_infonde(str(e), texte_biblio):
                continue
            if _est_reproche_consultation_sans_lien(str(e)):
                continue
            erreurs_filtrees.append(e)

        nb_rejetees = len(donnees.get("erreurs", [])) - len(erreurs_filtrees)
        if nb_rejetees:
            print(f"   🧹 {nb_rejetees} fausse(s) alerte(s) retirée(s) (auto-contradiction, "
                  f"hors-sujet, jugement d'ancienneté, ou accessibilité non confirmée par "
                  f"vérification réelle)")

        for url in urls_cassees:
            message = (
                f"Lien inaccessible (vérifié automatiquement) : {url} → "
                f"Solution : vérifie si l'URL a changé (rechercher le nouveau lien via le "
                f"titre de la page), remplace la référence par une source équivalente encore "
                f"active, ou retire cette entrée de la bibliographie si aucune alternative fiable n'existe."
            )
            erreurs_filtrees = _retirer_erreurs_url_categorie(url, ["inaccessible", "cassé", "cassée"], erreurs_filtrees)
            erreurs_filtrees.append(message)

        for url in urls_sans_date:
            if url in urls_cassees:
                continue
            message = (
                f"Lien sans date de dernière consultation (vérifié automatiquement) : {url} → "
                f"Solution : ajoute la mention \"(consulté le JJ mois AAAA)\" juste après ce "
                f"lien, conformément à la norme APA 7 pour les sources web."
            )
            erreurs_filtrees = _retirer_erreurs_url_categorie(url, ["consultation"], erreurs_filtrees)
            erreurs_filtrees.append(message)

        for url, explication in urls_non_fiables:
            message = (
                f"Source non fiable (vérifié automatiquement) : {url} → "
                f"Solution : {explication} Remplace cette référence par une source "
                f"académique équivalente (article scientifique, ouvrage de référence, "
                f"ou documentation officielle) traitant du même sujet."
            )
            erreurs_filtrees = _retirer_erreurs_url_categorie(url, ["non fiable"], erreurs_filtrees)
            erreurs_filtrees.append(message)

        donnees["erreurs"] = erreurs_filtrees
        donnees["nombre_erreurs"] = len(erreurs_filtrees)

        score, priorite, resume = _recalculer_score_et_resume(erreurs_filtrees)
        donnees["score"] = score
        donnees["priorite"] = priorite
        donnees["resume"] = resume
        donnees["page_debut"] = page_debut
        donnees["page_fin"] = page_fin
        donnees["pages_info"] = pages_info

        resultat = ResultatBiblio(**donnees)
        return resultat

    except Exception as e:
        print(f"⚠️ Erreur parsing JSON : {e}")
        print(f"Réponse brute : {reponse_brute}")
        return ResultatBiblio(
            score=0,
            priorite="haute",
            nombre_erreurs=0,
            erreurs=["Erreur d'analyse - réessayer"],
            resume="Impossible d'analyser la bibliographie",
            page_debut=page_debut,
            page_fin=page_fin,
            pages_info=pages_info,
        )


# ── 4. Test direct ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_bibliographie(texte, chemin_pdf=chemin)

    print("\n" + "="*50)
    print("📊 RÉSULTAT DE L'AGENT BIBLIOGRAPHIE")
    print("="*50)
    print(f"🎯 Score        : {resultat.score}/10")
    print(f"⚡ Priorité     : {resultat.priorite}")
    print(f"❌ Nb erreurs   : {resultat.nombre_erreurs}")
    print(f"📝 Résumé       : {resultat.resume}")
    print(f"\n🔎 Erreurs détectées :")
    for i, erreur in enumerate(resultat.erreurs, 1):
        print(f"   {i}. {erreur}")