"""
Agent d'analyse du CONTENU d'un rapport PFE : pertinence, cohérence,
adéquation au sujet.

Version 4 — ARCHITECTURE HYBRIDE MULTI-DOMAINE (informatique, finance,
médecine, mécanique, génie civil, etc.) : aucun vocabulaire métier n'est
codé en dur nulle part dans ce fichier, pour que la détection "hors
sujet" reste valable quel que soit le domaine du rapport analysé.

Pipeline de détection hors-sujet (remplace la v3, qui ne s'appuyait que
sur une comparaison sémantique brute au "sujet" extrait) :

  1. EXTRACTION DE MOTS-CLÉS DU SUJET — indépendante du domaine :
     KeyBERT (embeddings) en premier choix, repli TF-IDF (sujet vs
     sections du rapport comme corpus de référence) si KeyBERT est
     indisponible, repli ultime sur les lemmes les plus fréquents du
     sujet lui-même. Jamais de liste de mots métier en dur.

  2. LEMMATISATION (spaCy fr) — les comparaisons de vocabulaire se font
     sur le LEMME, pas la forme fléchie exacte : indispensable dès que
     les rapports viennent de domaines différents, où un même concept
     apparaît sous des formes très variées (singulier/pluriel, genre,
     conjugaison...). Repli sur un stemming grossier si spaCy est
     indisponible (dégradation propre, jamais bloquant).

  3. SIMILARITÉ LEXICALE sur les lemmes du sujet vs ceux de chaque
     section (rapide, sans dépendance externe, jamais indisponible).

  4. SIMILARITÉ SÉMANTIQUE (embeddings Ollama, déjà utilisés ailleurs
     dans le projet) entre le sujet et chaque section.

  5. COMPARAISON AU RESTE DU RAPPORT : similarité de chaque section au
     centroïde des embeddings de TOUTES LES AUTRES sections. Signal
     complémentaire, robuste même si l'extraction du sujet (étape 1)
     est imparfaite ou si le domaine ne fournit aucun marqueur de sujet
     explicite — une section qui rompt franchement avec le reste du
     document est suspecte, indépendamment du sujet annoncé.

  6. CLASSIFICATION DÉTERMINISTE en 3 catégories à partir des signaux
     ci-dessus :
       - confirmée hors sujet   (signaux fortement en accord -> ajoutée
         automatiquement au résultat, sans jamais passer par le LLM)
       - confirmée dans le sujet (signaux fortement en accord -> jamais
         proposée au LLM, pour ne pas gonfler le prompt inutilement)
       - incertaine              (signaux absents/contradictoires ou
         entre les deux seuils -> SEUL cas où le LLM est sollicité)

  7. VALIDATION LLM UNIQUEMENT SUR LES SECTIONS INCERTAINES : le LLM
     n'est plus interrogé sur l'ensemble des candidats sémantiques comme
     en v3, mais seulement sur les cas où le calcul déterministe ne
     peut pas trancher seul — moins de prompt, moins de risque
     d'hallucination, et un filtre anti-hallucination qui rejette toute
     réponse du LLM ne correspondant à aucune section incertaine réelle.

Le reste de l'agent (pertinence générale, cohérence, score pondéré,
filtres anti-triche) reprend la logique déjà validée de la v3.

── EXTRACTION DU SUJET (v5) ────────────────────────────────────────
L'ancienne extraction du sujet (v3/v4) reposait sur une regex cherchant
des marqueurs fixes ("Sujet :", "Thème :", "Intitulé :"), avec un repli
sur la première ligne tout en majuscules de la page de garde — fragile
face à la grande variabilité réelle des mises en page (mise en forme
variable, sujet non précédé d'un marqueur, page de garde scannée sans
texte sélectionnable, etc.).

Le sujet est désormais extrait PAR LE LLM lui-même, à partir du texte
de la page de garde :
  - Si le texte natif de cette zone est quasi vide (page de garde
    scannée / composée d'une image, logo d'institution...), on bascule
    sur une OCR CIBLÉE de la seule page 0 (même logique que
    agent_structure.py pour détecter l'institution dans ce même cas de
    figure) avant de la soumettre au LLM.
  - Le LLM reçoit ce texte et doit isoler UNIQUEMENT le sujet/thème du
    projet (jamais l'étudiant, l'encadrant, l'institution...).
  - Le sujet détecté est affiché en console à CHAQUE appel, pour
    permettre de vérifier manuellement la fiabilité de cette extraction
    sur des rapports réels.
  - Le paragraphe "problématique" (regex, inchangé) reste toujours
    concaténé au sujet — il précise souvent bien mieux le sujet réel
    qu'un simple titre.
"""
import json
import re
from collections import Counter

from langchain_ollama import OllamaLLM
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_SEED
from pydantic import BaseModel

from utils import rag

# ── Dépendances optionnelles — dégradation propre si absentes ──────
# Même philosophie que pyspellchecker (agent_langue.py) ou langdetect
# (assistant_chat.py) : un paquet manquant réduit la précision d'un
# signal, mais ne bloque jamais l'agent.

try:
    import spacy
    _NLP_FR = None
    for _nom_modele in ("fr_core_news_md", "fr_core_news_sm"):
        try:
            _NLP_FR = spacy.load(_nom_modele, disable=["ner", "parser"])
            break
        except OSError:
            continue
    if _NLP_FR is None:
        print("   ⚠️  Aucun modèle spaCy français installé — lemmatisation "
              "dégradée en stemming grossier "
              "(python -m spacy download fr_core_news_sm)")
except ImportError:
    spacy = None
    _NLP_FR = None
    print("   ⚠️  spaCy indisponible — lemmatisation dégradée en stemming "
          "grossier (pip install spacy)")

try:
    from keybert import KeyBERT
    _KEYBERT = KeyBERT()
except ImportError:
    KeyBERT = None
    _KEYBERT = None
    print("   ⚠️  KeyBERT indisponible — extraction de mots-clés du sujet "
          "basée sur TF-IDF/lemmes uniquement (pip install keybert)")
except Exception as _e:
    _KEYBERT = None
    print(f"   ⚠️  KeyBERT n'a pas pu être initialisé ({_e}) — repli TF-IDF/lemmes")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    TfidfVectorizer = None
    print("   ⚠️  scikit-learn indisponible — repli TF-IDF désactivé "
          "(pip install scikit-learn)")


# ── Constantes propres à cet agent ──────────────────────────────
COLLECTION_CONTENU = "grille_evaluation_pfe"
TAILLE_SECTION_MAX = 1800
TAILLE_SECTION_MIN = 300

# Seuil de fusion des fragments issus du découpage par titres de
# chapitre (voir _fusionner_fragments_trop_courts) — VOLONTAIREMENT
# beaucoup plus bas que TAILLE_SECTION_MIN. Des sous-sections numérotées
# courtes (1.1, 1.2, 1.3...) sont normales et légitimes dans un rapport
# PFE ; les fusionner avec leur voisine sous TAILLE_SECTION_MIN (300)
# risquerait de DILUER une sous-section réellement hors sujet dans le
# vocabulaire d'une sous-section voisine parfaitement dans le sujet
# (cas réel observé : un chapitre hors sujet de 775 caractères fusionné
# avec sa sous-section précédente trop courte perdait son signal
# lexical distinctif et basculait de "confirmé hors sujet" à
# "incertain"). Ce seuil bas ne sert qu'à éliminer les fragments
# quasiment VIDES (juste un titre, sans texte réel derrière).
TAILLE_MIN_FUSION_FRAGMENT = 60
NB_ERREURS_MAX = 5           # plafond appliqué à la pénalité (pas à la liste affichée)
NB_INCOHERENCES_MAX = 3      # idem — évite qu'un LLM bavard fasse s'effondrer le score

NB_MOTS_CLES_SUJET = 15
TAILLE_MAX_LEMMATISATION = 6000  # cap perf/mémoire — un échantillon suffit au signal lexical

# Seuils du classement déterministe (étape 6). Volontairement stricts
# aux deux extrêmes ("confirmée") pour ne jamais forcer une conclusion
# hasardeuse — tout ce qui reste entre les deux devient "incertain" et
# passe par le LLM, seul vrai arbitre des cas ambigus.
SEUIL_LEXICAL_CONFIRME_HORS_SUJET = 0.05
SEUIL_LEXICAL_CONFIRME_DANS_SUJET = 0.20
SEUIL_SEMANTIQUE_CONFIRME_HORS_SUJET = 0.30
SEUIL_SEMANTIQUE_CONFIRME_DANS_SUJET = 0.45
SEUIL_RUPTURE_RESTE_RAPPORT = 0.35
TAILLE_MIN_SECTION_CONFIRMATION = 300

NB_SECTIONS_INCERTAINES_MAX = 6  # plafond envoyé au LLM, pour ne pas gonfler le prompt

# ── Constantes pour l'extraction du sujet (page de garde + LLM) ────
# Numéro de la page de garde dans le PDF (0 = première page). On lit
# TOUJOURS cette page précise via pymupdf, PAS une tranche de N
# caractères du texte complet concaténé — rien ne garantit qu'un nombre
# fixe de caractères corresponde à une page entière (une page dense la
# dépasse largement, une page presque vide en donne beaucoup moins, et
# le contenu de la page suivante se retrouve mélangé).
NUMERO_PAGE_GARDE = 0

# Même seuil que pdf_reader.SEUIL_CARACTERES_MIN_TEXTE_NATIF : en dessous,
# on considère que la page de garde est une image (logo, titre en image,
# page scannée...) sans texte sélectionnable exploitable pour extraire
# le sujet, et on bascule sur une OCR ciblée de cette même page.
SEUIL_CARACTERES_PAGE_GARDE_QUASI_VIDE = 200

# Utilisé UNIQUEMENT en tout dernier recours, si aucun chemin_pdf n'est
# fourni à extraire_sujet() (donc aucune lecture par page réelle
# possible) — ex: appel isolé/tests sans accès au fichier PDF source.
TAILLE_PAGE_GARDE_REPLI_SANS_PDF = 3000


# ── 1. Le modèle de sortie structurée (inchangé) ─────────────────
class ResultatContenu(BaseModel):
    score: int
    priorite: str
    nombre_erreurs: int
    erreurs: list[str]
    points_forts: list[str]
    incoherences: list[str]
    hors_sujet: list[str]
    resume: str


# ── 2. Extraction du sujet — VRAIE page de garde (+ OCR si image) + LLM ──

PROMPT_EXTRACTION_SUJET = """
Tu es un assistant chargé d'identifier le SUJET exact (titre/thème) d'un
rapport de Projet de Fin d'Études (PFE), à partir du texte de sa page de
garde ci-dessous (éventuellement issu d'une OCR, donc possiblement
imparfait) :

{texte_page_garde}

Identifie UNIQUEMENT le sujet/thème du projet — jamais le nom de
l'étudiant, de l'encadrant, ni le nom de l'institution ou l'année
universitaire. C'est en général la partie la plus mise en avant sur la
page (souvent introduite par "Sujet :", "Thème :", "Projet de fin
d'études :", ou simplement le titre principal si aucun marqueur explicite
n'est présent).

Si tu ne trouves vraiment aucun sujet clair dans ce texte, réponds avec
une chaîne vide plutôt que d'inventer.

Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni après :
{{
    "sujet": "<le sujet exact tel qu'il apparaît dans le texte, ou chaîne vide>"
}}
"""

# Repli minimal si aucun sujet n'a pu être extrait par le LLM (ou si
# aucun LLM n'est fourni à extraire_sujet(), ex: appel isolé/tests) —
# même principe que l'ancienne v3/v4, conservé uniquement comme filet de
# sécurité, plus comme méthode principale.
MOTIFS_SUJET_REPLI = [
    r"sujet\s*:\s*(.+)",
    r"th[eè]me\s*:\s*(.+)",
    r"intitul[ée]\s*:\s*(.+)",
    r"projet\s+de\s+fin\s+d'[ée]tudes?\s*:\s*(.+)",
]


def _extraire_texte_page_garde(texte_rapport: str, chemin_pdf: str | None) -> str:
    """
    Récupère le texte de la VRAIE première page du PDF (la page de
    garde), et non une tranche des N premiers caractères du texte
    complet concaténé — voir la docstring de utils.pdf_reader.lire_page
    pour le détail du problème que ça évite (page dense qui dépasse la
    tranche, page vide qui laisse déborder le contenu de la page
    suivante dans la "zone page de garde").

    Stratégie :
      1. Si chemin_pdf est fourni : lit UNIQUEMENT la page NUMERO_PAGE_GARDE
         (0 = la première) via utils.pdf_reader.lire_page — jamais une
         tranche de caractères.
      2. Si ce texte natif est quasi vide (page de garde scannée ou
         entièrement composée d'une image — logo d'institution, titre en
         image, cas fréquent), bascule sur une OCR CIBLÉE de cette même
         page (utils.pdf_reader.ocr_page_image — déjà utilisée par
         agent_structure.py pour détecter l'institution dans ce même cas
         de figure).
      3. Repli si chemin_pdf n'est PAS fourni (aucun accès direct aux
         pages du PDF) : on retombe sur les TAILLE_PAGE_GARDE_REPLI_SANS_PDF
         premiers caractères du texte complet — approximatif, mais
         jamais bloquant, et seulement utilisé en dernier recours (ex:
         appel isolé sans le fichier PDF sous la main).

    Affiche en console la source effectivement utilisée (page réelle,
    OCR, ou repli par caractères) pour permettre de vérifier facilement
    quelle méthode a été utilisée sur chaque rapport testé.
    """
    if not chemin_pdf:
        print("   ⚠️  Aucun chemin PDF fourni — repli sur les premiers caractères du "
              "texte complet pour la page de garde (moins fiable qu'une vraie page).")
        return texte_rapport[:TAILLE_PAGE_GARDE_REPLI_SANS_PDF]

    from utils.pdf_reader import lire_page

    texte_natif = lire_page(chemin_pdf, numero_page=NUMERO_PAGE_GARDE)

    if len(texte_natif.strip()) >= SEUIL_CARACTERES_PAGE_GARDE_QUASI_VIDE:
        print(f"   📄 Page de garde lue nativement (page {NUMERO_PAGE_GARDE + 1} du PDF, "
              f"{len(texte_natif)} caractère(s)).")
        return texte_natif

    print(f"   🔎 Page {NUMERO_PAGE_GARDE + 1} quasi vide en extraction native "
          f"({len(texte_natif.strip())} caractère(s)) — probablement une image "
          f"(logo, titre en image...). Tentative OCR ciblée de cette même page...")
    try:
        from utils.pdf_reader import ocr_page_image
        texte_ocr = ocr_page_image(chemin_pdf, numero_page=NUMERO_PAGE_GARDE)
    except Exception as e:
        texte_ocr = ""
        print(f"   ⚠️  OCR de la page de garde indisponible : {e}")

    if texte_ocr and len(texte_ocr.strip()) > len(texte_natif.strip()):
        print(f"   ✅ Page de garde récupérée via OCR ({len(texte_ocr)} caractère(s)).")
        return texte_ocr

    print("   ⚠️  OCR n'a rien apporté de plus — repli sur le texte natif (probablement vide).")
    return texte_natif


def extraire_sujet_llm(llm, texte_page_garde: str) -> str:
    """
    Extrait le sujet/titre du rapport EN LAISSANT LE LLM FAIRE
    L'EXTRACTION à partir du texte de la VRAIE page de garde (déjà
    récupéré par _extraire_texte_page_garde, natif ou OCR) — plutôt
    qu'une regex sur des marqueurs fixes : le LLM peut repérer le sujet
    même sans marqueur explicite ("Sujet :"...) et même sur une mise en
    page atypique.

    Le résultat est affiché en console à CHAQUE appel, volontairement,
    pour permettre de vérifier manuellement la fiabilité de cette
    extraction sur des rapports réels avant de s'y fier pleinement.

    Retourne une chaîne vide (jamais une exception) si le texte de page
    de garde est inexploitable ou si le LLM échoue à répondre en JSON
    valide après 2 tentatives — le repli est alors géré par
    extraire_sujet().
    """
    if not texte_page_garde or not texte_page_garde.strip():
        print("   ⚠️  Aucun texte exploitable pour la page de garde — sujet non détecté par le LLM.")
        return ""

    prompt = PROMPT_EXTRACTION_SUJET.format(texte_page_garde=texte_page_garde)

    for tentative in range(2):
        reponse = llm.invoke(prompt)
        try:
            debut = reponse.find("{")
            fin = reponse.rfind("}") + 1
            donnees = json.loads(reponse[debut:fin])
            sujet = str(donnees.get("sujet", "")).strip()
            print(f"   🎯 Sujet détecté par le LLM (à vérifier) : {sujet!r}")
            return sujet
        except Exception:
            if tentative == 0:
                prompt += "\n\nRappel : réponds UNIQUEMENT avec le JSON demandé, rien d'autre."

    print("   ⚠️  Extraction du sujet par LLM a échoué (JSON invalide à 2 reprises) — sujet vide.")
    return ""


def extraire_sujet(texte_rapport: str, llm=None, chemin_pdf: str | None = None) -> str:
    """
    Extrait le sujet complet du rapport :
      1. Récupère le texte de la VRAIE page de garde (page réelle du
         PDF, pas une tranche de caractères — voir
         _extraire_texte_page_garde), avec repli OCR automatique si
         cette page s'avère être une image.
      2. Le SUJET/TITRE lui-même est extrait par le LLM à partir de ce
         texte (extraire_sujet_llm). Si aucun LLM n'est fourni (usage
         isolé/tests), ou si le LLM ne trouve rien, repli minimal sur
         une regex de marqueurs connus, puis sur les premières lignes
         de la page de garde — jamais bloquant.
      3. Complète TOUJOURS avec le paragraphe contenant "problématique"
         trouvé dans la zone d'introduction (regex, inchangé par rapport
         aux versions précédentes) — précise souvent bien mieux le sujet
         réel qu'un simple titre, qui reste parfois générique.
    """
    texte_page_garde = _extraire_texte_page_garde(texte_rapport, chemin_pdf)
    zone_intro = texte_rapport[:6000]

    sujet_trouve = ""
    if llm is not None:
        sujet_trouve = extraire_sujet_llm(llm, texte_page_garde)

    if not sujet_trouve:
        for motif in MOTIFS_SUJET_REPLI:
            m = re.search(motif, texte_page_garde, re.IGNORECASE)
            if m:
                candidat = m.group(1).strip().split("\n")[0].strip()
                if len(candidat) > 10:
                    sujet_trouve = candidat
                    break
        if not sujet_trouve:
            lignes = [l.strip() for l in texte_page_garde.split("\n") if l.strip()]
            candidats_titre = [l for l in lignes if len(l) > 25 and l.upper() == l]
            sujet_trouve = candidats_titre[0] if candidats_titre else texte_page_garde[:300].strip()

    m_problematique = re.search(
        r"probl[ée]matique.{0,1200}", zone_intro, re.IGNORECASE | re.DOTALL
    )
    problematique_trouvee = m_problematique.group(0).strip() if m_problematique else ""

    sujet_complet = sujet_trouve
    if problematique_trouvee:
        sujet_complet += "\n\n" + problematique_trouvee

    return sujet_complet.strip() or texte_page_garde[:500].strip()


# ── 3. Découpage en sections (repris de la v3, inchangé) ─────────

MOTIF_TITRE_CHAPITRE = re.compile(
    r'^\s*(?:chapitre\s+\d+|partie\s+\d+'
    r'|[0-9]{1,2}\.[0-9]{0,2}\s+[A-ZÉÈÀÙÂÊÎÔÛ]'
    r'|[IVXLC]{1,4}\.\s+[A-ZÉÈÀÙÂÊÎÔÛ])',
    re.IGNORECASE | re.MULTILINE
)

# Une entrée de SOMMAIRE / table des matières a presque toujours la
# forme "Titre .......... 12" (pointillés de suite + numéro de page) sur
# la MÊME ligne que le titre — un vrai titre de chapitre dans le corps
# du texte n'a jamais cette forme. Sans ce filtre, le regex ci-dessus
# capte AUSSI les titres listés dans le sommaire (cas réel observé :
# "Chapitre 1 : Cadrage du projet ................ 5" dans le sommaire
# est détecté comme un second "titre de chapitre", ce qui casse
# entièrement le découpage — des sous-sections entières se retrouvent
# alors mal étiquetées ou trop courtes pour être gardées).
_MOTIF_ENTREE_SOMMAIRE = re.compile(r'\.{3,}\s*\d+\s*$')


def _est_entree_sommaire(texte: str, position_match: int) -> bool:
    fin_ligne = texte.find('\n', position_match)
    if fin_ligne == -1:
        fin_ligne = len(texte)
    ligne = texte[position_match:fin_ligne]
    return bool(_MOTIF_ENTREE_SOMMAIRE.search(ligne))


def _fusionner_fragments_trop_courts(blocs: list[dict], taille_min: int) -> list[dict]:
    """
    Fusionne un bloc trop court (< taille_min) avec le bloc SUIVANT au
    lieu de le jeter silencieusement — l'ancien comportement perdait
    des sous-sections entières dès que deux titres étaient proches l'un
    de l'autre (cas réel observé : plusieurs sous-sections d'un rapport
    normal disparaissaient totalement de l'analyse hors-sujet). Le
    titre du PREMIER des deux blocs fusionnés est conservé, pour garder
    un contenu contigu et cohérent avec le sommaire réel du rapport.
    """
    if not blocs:
        return blocs

    fusionnes: list[dict] = []
    tampon = None

    for bloc in blocs:
        if tampon is None:
            tampon = dict(bloc)
            continue
        if len(tampon["texte"]) < taille_min:
            tampon["texte"] = tampon["texte"] + "\n\n" + bloc["texte"]
        else:
            fusionnes.append(tampon)
            tampon = dict(bloc)

    if tampon is not None:
        if len(tampon["texte"]) < taille_min and fusionnes:
            fusionnes[-1]["texte"] += "\n\n" + tampon["texte"]
        else:
            fusionnes.append(tampon)

    for i, b in enumerate(fusionnes):
        b["position"] = i

    return fusionnes


def decouper_en_sections(texte_rapport: str) -> list[dict]:
    """
    Découpe l'INTÉGRALITÉ du rapport en sections, pour permettre une
    analyse "hors sujet" complète.

    Stratégie :
      1. Cherche des titres de chapitre/section numérotés, en excluant
         les entrées du sommaire/table des matières (voir
         _est_entree_sommaire) — sans quoi le découpage entier est
         corrompu par ces faux titres.
      2. Si au moins 3 titres réels sont trouvés, découpe le texte à
         ces frontières, puis fusionne les fragments trop courts avec
         le suivant plutôt que de les perdre (voir
         _fusionner_fragments_trop_courts).
      3. Sinon, se rabat sur un découpage par paragraphes fusionnés en
         blocs de taille régulière, sur TOUT le texte.

    Retourne une liste de dicts : {"titre", "texte", "position"}.
    """
    texte_rapport = texte_rapport.strip()
    if not texte_rapport:
        return []

    positions_titres = [
        m.start() for m in MOTIF_TITRE_CHAPITRE.finditer(texte_rapport)
        if not _est_entree_sommaire(texte_rapport, m.start())
    ]
    sections = []

    if len(positions_titres) >= 3:
        positions_titres.append(len(texte_rapport))
        blocs_bruts = []
        for i in range(len(positions_titres) - 1):
            debut, fin = positions_titres[i], positions_titres[i + 1]
            bloc = texte_rapport[debut:fin].strip()
            if not bloc:
                continue
            premiere_ligne = bloc.split("\n", 1)[0][:80].strip()
            blocs_bruts.append({"titre": premiere_ligne, "texte": bloc, "position": i})
        sections = _fusionner_fragments_trop_courts(blocs_bruts, TAILLE_MIN_FUSION_FRAGMENT)

    if len(sections) < 2:
        sections = []
        paragraphes = [p.strip() for p in texte_rapport.split("\n\n") if p.strip()]

        if len(paragraphes) < 2:
            paragraphes = [p.strip() for p in texte_rapport.split("\n") if p.strip()]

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


# ── 4. Lemmatisation (étape 2 de l'architecture hybride) ─────────

# Mots vides français utilisés par le repli sans spaCy — mêmes mots
# grammaticaux que la v3, mais désormais réservés au SEUL cas où
# spaCy est indisponible (spaCy filtre déjà ses propres stop words).
_MOTS_VIDES_REPLI = {
    "dans", "pour", "avec", "sans", "sur", "sous", "vers", "chez",
    "cette", "cet", "ces", "cela", "celui", "celle", "ceux", "leur",
    "leurs", "notre", "nos", "votre", "vos", "mais", "donc", "ainsi",
    "alors", "comme", "plus", "moins", "tout", "tous", "toute",
    "toutes", "être", "avoir", "fait", "faire", "peut", "peuvent",
    "doit", "doivent", "entre", "après", "avant", "depuis", "pendant",
    "aussi", "encore", "très", "bien", "sont", "était", "étaient",
    "sera", "seront", "ont", "les", "des", "une", "un", "du", "de",
    "la", "le", "et", "ou", "que", "qui", "quoi", "dont", "où",
    "quand", "comment", "pourquoi", "ceci",
}


def _stemming_grossier(mot: str) -> str:
    """
    Retire les suffixes flexionnels français les plus fréquents — repli
    utilisé UNIQUEMENT si spaCy est indisponible. Imparfait par nature
    (ce n'est pas un vrai lemmatiseur), mais suffisant comme filet de
    dernier recours plutôt que de désactiver le signal lexical entier.
    """
    suffixes = (
        "issement", "ations", "ation", "ement", "ments", "ment",
        "euses", "euse", "eurs", "eur", "ives", "ive", "ifs", "if",
        "aux", "ales", "ale", "ques", "que", "es", "s",
    )
    for suffixe in suffixes:
        if mot.endswith(suffixe) and len(mot) - len(suffixe) >= 3:
            return mot[: -len(suffixe)]
    return mot


def lemmatiser(texte: str) -> list[str]:
    """
    Lemmatise un texte pour comparer le VOCABULAIRE DE FOND (le lemme)
    plutôt que la forme fléchie exacte — indispensable pour des
    rapports de domaines très différents (médecine, finance, génie
    civil, informatique...), où un même concept apparaît sous des
    formes variées (singulier/pluriel, conjugaisons, féminin/masculin)
    qu'une simple comparaison de mots bruts raterait.

    Utilise spaCy si disponible (précis, gère les irrégularités).
    Repli sur un stemming grossier sinon — jamais bloquant.
    """
    if not texte:
        return []

    echantillon = texte[:TAILLE_MAX_LEMMATISATION]

    if _NLP_FR is not None:
        try:
            doc = _NLP_FR(echantillon)
            return [
                tok.lemma_.lower() for tok in doc
                if tok.is_alpha and not tok.is_stop and len(tok.lemma_) >= 4
            ]
        except Exception as e:
            print(f"   ⚠️  Erreur de lemmatisation spaCy ({e}) — repli stemming pour ce texte.")

    mots = re.findall(r"[a-zà-öø-ÿ]{4,}", echantillon.lower())
    return [_stemming_grossier(m) for m in mots if m not in _MOTS_VIDES_REPLI]


# ── 5. Extraction de mots-clés du sujet, indépendante du domaine ──
# (étape 1 de l'architecture hybride) ──────────────────────────────

def extraire_mots_cles_sujet(sujet: str, corpus_reference: list[str] | None = None) -> list[str]:
    """
    Extrait les mots-clés représentatifs du sujet, SANS AUCUN
    vocabulaire métier codé en dur — le rapport peut venir de
    n'importe quel domaine (informatique, finance, médecine,
    mécanique, génie civil...), cette fonction ne privilégie aucun
    d'entre eux.

    Ordre de préférence (chaque étape se replie sur la suivante si la
    dépendance nécessaire est indisponible ou échoue) :
      1. KeyBERT (embeddings) : capture des expressions clés
         pertinentes sémantiquement, y compris multi-mots.
      2. TF-IDF, avec les sections du rapport comme corpus de
         référence : les termes du sujet peu fréquents dans le reste
         du rapport (donc spécifiques) sont favorisés.
      3. Repli ultime : les lemmes les plus fréquents du sujet
         lui-même (toujours disponible, sans dépendance externe).
    """
    if not sujet or not sujet.strip():
        return []

    if _KEYBERT is not None:
        try:
            paires = _KEYBERT.extract_keywords(
                sujet, keyphrase_ngram_range=(1, 2), stop_words=None,
                top_n=NB_MOTS_CLES_SUJET,
            )
            mots_cles = [m.lower() for m, _score in paires]
            if mots_cles:
                return mots_cles
        except Exception as e:
            print(f"   ⚠️  KeyBERT a échoué ({e}) — repli TF-IDF.")

    if TfidfVectorizer is not None and corpus_reference:
        try:
            documents = [sujet] + corpus_reference
            vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
            matrice = vectorizer.fit_transform(documents)
            scores_sujet = matrice[0].toarray()[0]
            vocabulaire = vectorizer.get_feature_names_out()
            paires = sorted(zip(vocabulaire, scores_sujet), key=lambda x: -x[1])
            mots_cles = [mot.lower() for mot, score in paires if score > 0][:NB_MOTS_CLES_SUJET]
            if mots_cles:
                return mots_cles
        except Exception as e:
            print(f"   ⚠️  TF-IDF a échoué ({e}) — repli sur les lemmes bruts du sujet.")

    lemmes = lemmatiser(sujet)
    frequences = Counter(lemmes)
    return [mot for mot, _n in frequences.most_common(NB_MOTS_CLES_SUJET)]


# ── 6. Signaux de similarité (étapes 3, 4, 5) ─────────────────────

def _similarite_lexicale_lemmes(lemmes_sujet: set[str], lemmes_section: set[str]) -> float:
    """
    Proportion du vocabulaire (lemmatisé) du sujet qui se retrouve dans
    la section — 0.0 si aucun lemme du sujet n'apparaît (signal fort de
    dérive hors sujet), 1.0 si le sujet ne fournit aucun lemme
    exploitable (pas de base de comparaison -> ne jamais signaler à
    tort dans ce cas).
    """
    if not lemmes_sujet:
        return 1.0
    if not lemmes_section:
        return 0.0
    intersection = lemmes_sujet & lemmes_section
    return len(intersection) / len(lemmes_sujet)


def calculer_similarite_au_reste_du_rapport(embeddings_sections: list[list[float]]) -> list[float]:
    """
    Pour chaque section, calcule sa similarité cosinus avec le
    CENTROÏDE (moyenne) des embeddings de TOUTES LES AUTRES sections du
    rapport — un signal complémentaire au sujet extrait
    automatiquement (étape 1), qui peut être imparfait sur certains
    domaines ou rapports atypiques. Une section qui rompt franchement
    avec le reste du document est suspecte indépendamment de la
    qualité de l'extraction du sujet, et ce signal ne dépend d'aucun
    vocabulaire métier codé en dur — valable sur n'importe quel domaine.
    """
    if len(embeddings_sections) < 2:
        return [1.0] * len(embeddings_sections)

    n = len(embeddings_sections)
    dim = len(embeddings_sections[0])
    somme_totale = [sum(e[i] for e in embeddings_sections) for i in range(dim)]

    similarites = []
    for embedding in embeddings_sections:
        centroide_reste = [(somme_totale[i] - embedding[i]) / (n - 1) for i in range(dim)]
        similarites.append(rag.similarite_cosinus(embedding, centroide_reste))
    return similarites


# ── 7. Classification déterministe en 3 catégories (étape 6) ─────

MOTS_SECTIONS_NORMALES_TITRE = [
    "remerciement", "dédicace", "dedicace", "sommaire",
    "table des matières", "table des matieres", "page de garde",
    "bibliographie", "références", "references", "abstract",
    "résumé", "resume",
]


def classer_sections(sections: list[dict], sujet: str, mots_cles_sujet: list[str]) -> dict:
    """
    Classe chaque section en 3 catégories à partir de DEUX signaux
    indépendants — lexical (lemmes) et sémantique (embeddings) — et
    d'un signal complémentaire (rupture avec le reste du rapport) :

      - "confirmees_hors_sujet" : signaux fortement en accord -> ajoutée
        au résultat final AUTOMATIQUEMENT, sans jamais passer par le LLM.
      - "confirmees_dans_sujet" : signaux fortement en accord -> jamais
        proposée au LLM (inutile de gonfler le prompt avec des cas
        déjà tranchés de façon fiable).
      - "incertaines"           : signaux absents, contradictoires, ou
        simplement entre les deux seuils -> SEUL cas où un jugement
        qualitatif du LLM est sollicité pour cette tâche.

    C'est le coeur de l'architecture hybride : le LLM n'intervient que
    là où le calcul déterministe ne peut, de façon fiable, pas trancher
    seul — jamais sur les cas déjà réglés par les signaux.
    """
    resultat_vide = {"confirmees_hors_sujet": [], "confirmees_dans_sujet": [], "incertaines": []}
    if not sections or not sujet:
        return resultat_vide

    lemmes_sujet = set(mots_cles_sujet) | set(lemmatiser(sujet))
    if not lemmes_sujet:
        return resultat_vide  # rien à comparer -> ne jamais classer à l'aveugle

    embedding_sujet = rag.obtenir_embedding_requete(sujet)
    embeddings_sections = rag.obtenir_embeddings([s["texte"] for s in sections])
    embeddings_disponibles = (
        bool(embeddings_sections)
        and len(embeddings_sections) == len(sections)
        and embedding_sujet is not None
    )

    similarites_reste = (
        calculer_similarite_au_reste_du_rapport(embeddings_sections)
        if embeddings_disponibles else [None] * len(sections)
    )

    confirmees_hors_sujet, confirmees_dans_sujet, incertaines = [], [], []

    for i, section in enumerate(sections):
        titre_lower = section["titre"].lower()
        if any(mot in titre_lower for mot in MOTS_SECTIONS_NORMALES_TITRE):
            continue  # jamais évaluées : sections obligatoires d'un PFE

        if len(section["texte"]) < TAILLE_MIN_SECTION_CONFIRMATION:
            continue

        lemmes_section = set(lemmatiser(section["texte"]))
        sim_lexicale = _similarite_lexicale_lemmes(lemmes_sujet, lemmes_section)

        sim_semantique = None
        sim_reste = None
        if embeddings_disponibles:
            sim_semantique = rag.similarite_cosinus(embedding_sujet, embeddings_sections[i])
            sim_reste = similarites_reste[i]

        entree = {
            **section,
            "similarite_lexicale": round(sim_lexicale, 3),
            "similarite_semantique": round(sim_semantique, 3) if sim_semantique is not None else None,
            "similarite_reste_rapport": round(sim_reste, 3) if sim_reste is not None else None,
        }

        if not embeddings_disponibles:
            # Sans embeddings, seul le signal lexical (garanti, sans
            # dépendance externe) peut confirmer quoi que ce soit —
            # dégradation propre plutôt que blocage de l'agent.
            if sim_lexicale < SEUIL_LEXICAL_CONFIRME_HORS_SUJET:
                confirmees_hors_sujet.append(entree)
            elif sim_lexicale >= SEUIL_LEXICAL_CONFIRME_DANS_SUJET:
                confirmees_dans_sujet.append(entree)
            else:
                incertaines.append(entree)
            continue

        hors_sujet_lexical = sim_lexicale < SEUIL_LEXICAL_CONFIRME_HORS_SUJET
        hors_sujet_semantique = sim_semantique < SEUIL_SEMANTIQUE_CONFIRME_HORS_SUJET
        hors_sujet_rupture = sim_reste < SEUIL_RUPTURE_RESTE_RAPPORT

        dans_sujet_lexical = sim_lexicale >= SEUIL_LEXICAL_CONFIRME_DANS_SUJET
        dans_sujet_semantique = sim_semantique >= SEUIL_SEMANTIQUE_CONFIRME_DANS_SUJET

        if hors_sujet_lexical and (hors_sujet_semantique or hors_sujet_rupture):
            confirmees_hors_sujet.append(entree)
        elif dans_sujet_lexical and dans_sujet_semantique:
            confirmees_dans_sujet.append(entree)
        else:
            incertaines.append(entree)

    return {
        "confirmees_hors_sujet": confirmees_hors_sujet,
        "confirmees_dans_sujet": confirmees_dans_sujet,
        "incertaines": incertaines,
    }


def _selectionner_incertaines_prioritaires(incertaines: list[dict], max_sections: int) -> list[dict]:
    """
    Plafonne le nombre de sections incertaines envoyées au LLM (évite un
    prompt démesuré sur un rapport très fragmenté), en priorisant les
    plus suspectes — combinaison des deux signaux disponibles, la
    valeur la plus basse indiquant la suspicion la plus forte.
    """
    if len(incertaines) <= max_sections:
        return incertaines

    def score_suspicion(entree: dict) -> float:
        valeurs = [entree["similarite_lexicale"]]
        if entree["similarite_semantique"] is not None:
            valeurs.append(entree["similarite_semantique"])
        return sum(valeurs) / len(valeurs)

    return sorted(incertaines, key=score_suspicion)[:max_sections]


def _message_hors_sujet_confirme(entree: dict) -> str:
    """Formate le message d'une section confirmée hors sujet de façon
    déterministe (jamais soumise au LLM)."""
    detail_semantique = (
        f", similarité sémantique {entree['similarite_semantique']:.2f}"
        if entree["similarite_semantique"] is not None else ""
    )
    detail_reste = (
        f", similarité avec le reste du rapport {entree['similarite_reste_rapport']:.2f}"
        if entree["similarite_reste_rapport"] is not None else ""
    )
    return (
        f"Section hors sujet (détecté automatiquement — similarité lexicale "
        f"{entree['similarite_lexicale']:.2f} avec le sujet{detail_semantique}"
        f"{detail_reste}) : « {entree['titre']} » — cette section ne partage "
        f"quasiment aucun vocabulaire avec le sujet annoncé et rompt avec le "
        f"reste du document. Vérifie si ce contenu a bien sa place ici, ou "
        f"s'il doit être retiré/déplacé."
    )


def _section_deja_signalee_hors_sujet(section: dict, items_existants: list) -> bool:
    """Évite un doublon si le LLM a lui-même déjà signalé cette section
    parmi les incertaines qu'il a confirmées."""
    titre_fragment = section["titre"][:20].strip().lower()
    if not titre_fragment:
        return False
    return any(titre_fragment in str(it).lower() for it in items_existants)


def _formater_resume_sections(sections: list[dict], classement: dict) -> str:
    """Vue d'ensemble compacte de TOUTES les sections, avec leur statut
    de classement déterministe s'il est connu."""
    if not sections:
        return "(aucune section détectée)"

    statut_par_position = {}
    for c in classement["confirmees_hors_sujet"]:
        statut_par_position[c["position"]] = "hors sujet (confirmé automatiquement)"
    for c in classement["confirmees_dans_sujet"]:
        statut_par_position[c["position"]] = "dans le sujet (confirmé automatiquement)"
    for c in classement["incertaines"]:
        statut_par_position[c["position"]] = "incertain — à ton jugement"

    lignes = []
    for s in sections:
        statut = statut_par_position.get(s["position"], "non évaluée (section obligatoire ou trop courte)")
        lignes.append(f"- {s['titre']} : {statut}")
    return "\n".join(lignes)


def _formater_incertaines(incertaines: list[dict]) -> str:
    if not incertaines:
        return "(aucune section incertaine — ne signale rien dans \"hors_sujet\")"
    blocs = []
    for c in incertaines:
        extrait = c["texte"][:800]
        sem = f"{c['similarite_semantique']:.2f}" if c["similarite_semantique"] is not None else "n/a"
        blocs.append(
            f"### {c['titre']} (similarité lexicale : {c['similarite_lexicale']:.2f}, "
            f"sémantique : {sem})\n{extrait}"
        )
    return "\n\n".join(blocs)


# ── 8. Prompt — pertinence générale + jugement UNIQUEMENT sur les
# sections incertaines ────────────────────────────────────────────

PROMPT_CONTENU = """
Tu es un expert en évaluation de rapports académiques PFE (Projet de Fin d'Études).
Analyse la pertinence, la cohérence et l'adéquation au sujet de ce rapport PFE.
Ce rapport peut venir de N'IMPORTE QUEL domaine (informatique, finance,
médecine, mécanique, génie civil, etc.) — juge sur le fond, jamais sur
la présence ou l'absence d'un vocabulaire technique particulier.

SUJET DU RAPPORT (page de garde + problématique détectée automatiquement) :
{sujet}
{contexte_rag}

VUE D'ENSEMBLE DE TOUTES LES SECTIONS DU RAPPORT (statut déjà déterminé
par une analyse lexicale + sémantique automatique) :
{resume_sections}

SECTIONS INCERTAINES — ce sont les SEULES sections sur lesquelles ton
jugement de "hors sujet" est demandé (les autres sont déjà tranchées de
façon fiable par le calcul automatique et ne doivent PAS être
rediscutées) :
{texte_incertaines}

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
- Les concepts théoriques/techniques sont-ils bien expliqués avant d'être utilisés ?
- Le rapport répond-il à la problématique posée en introduction ?

IMPORTANT - Ignore complètement ces sections, elles sont normales dans tout rapport PFE :
- Les remerciements et dédicaces → c'est obligatoire dans un PFE
- La page de garde → c'est juste une présentation
- Le sommaire et la table des matières → c'est de l'organisation
- La bibliographie → elle sera vérifiée séparément
Ne les mentionne JAMAIS, dans AUCUN champ de la réponse.

RÈGLE STRICTE POUR "hors_sujet" :
- Ne signale QUE des sections qui apparaissent dans la liste "SECTIONS
  INCERTAINES" ci-dessus — jamais une section marquée "confirmé
  automatiquement" (hors sujet ou dans le sujet) dans la vue
  d'ensemble : ce jugement est déjà tranché, ne le refais pas.
- N'invente JAMAIS une section hors sujet qui n'y figure pas.
- Si aucune section incertaine n'est réellement hors sujet après
  lecture, laisse "hors_sujet" VIDE — les sections déjà confirmées
  automatiquement seront ajoutées séparément, tu n'as pas à t'en
  soucier.

RÈGLE STRICTE POUR "erreurs" ET "incoherences" (ne pas contourner la
règle ci-dessus) :
- N'écris JAMAIS dans "erreurs" ou "incoherences" un jugement du type
  "le rapport ne traite pas le sujet", "hors sujet", "ne répond pas à
  la problématique", "chapitre non pertinent" ou toute formulation
  équivalente sur la pertinence globale du contenu par rapport au sujet.
- ATTENTION : reformuler un jugement de pertinence sous un autre angle
  est toujours un jugement de pertinence, même sans le mot "hors sujet"
  — il doit aller dans "hors_sujet" (et seulement pour une section de
  la liste "SECTIONS INCERTAINES"), jamais dans "erreurs".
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
    "hors_sujet": [<liste des sections incertaines confirmées hors sujet après ton jugement, UNIQUEMENT parmi celles listées dans "SECTIONS INCERTAINES">],
    "resume": <une seule phrase résumant la qualité du contenu>
}}
"""


# ── 9. Filtre anti-hallucination sur les incertaines jugées ───────

# Seuil de VETO : si, pour la section que le LLM vient de confirmer
# "hors sujet", le signal sémantique OU le signal de rupture avec le
# reste du rapport (quand ils sont disponibles) indique déjà clairement
# qu'elle est dans le sujet, on ne fait PAS confiance au jugement du
# LLM sur ce point précis. Un désaccord aussi net entre les signaux
# numériques déjà calculés et le LLM est un signal d'hallucination, pas
# une confirmation valable — cas réel observé : le LLM a confirmé
# "hors sujet" une section de méthodologie du projet pourtant
# directement liée au sujet, simplement parce que son vocabulaire de
# surface (première phrase généraliste) différait du sujet en surface.
SEUIL_SEMANTIQUE_VETO_LLM = SEUIL_SEMANTIQUE_CONFIRME_DANS_SUJET
SEUIL_RUPTURE_VETO_LLM = 0.5


def _trouver_incertaine_correspondante(item_hors_sujet: str, incertaines: list[dict]) -> dict | None:
    """Retrouve la section incertaine correspondant à une entrée
    'hors_sujet' renvoyée par le LLM (ancrage par mots-clés du titre et
    du début du texte), ou None si aucune ne correspond."""
    item_lower = item_hors_sujet.lower()
    for c in incertaines:
        mots_candidat = [m for m in c["texte"][:200].lower().split() if len(m) > 4]
        mots_titre = [m for m in c["titre"].lower().split() if len(m) > 3]
        mots_a_verifier = mots_titre + mots_candidat[:15]
        if any(m in item_lower for m in mots_a_verifier):
            return c
    return None


def _est_hors_sujet_non_confirme(item_hors_sujet: str, incertaines: list[dict]) -> bool:
    """
    Rejette une entrée "hors_sujet" renvoyée par le LLM dans deux cas :
      1. ANCRAGE : elle ne correspond à AUCUNE section réellement
         listée comme "incertaine" — le LLM ne doit juger QUE ces
         sections-là, jamais en inventer une autre ni rejuger une
         section déjà confirmée par le calcul déterministe.
      2. VETO (conditionnel) : elle correspond bien à une section
         incertaine, ET son signal LEXICAL n'était PAS déjà fortement
         indicateur d'un hors-sujet (sim_lexicale >= seuil), ET les
         signaux sémantique/rupture indiquent clairement qu'elle est en
         réalité dans le sujet.

    Le veto n'est appliqué QUE si le lexical lui-même était ambigu
    (cas comme "1.5 Méthodologie de travail" : lex=0.06, ni assez bas
    ni assez haut) — jamais quand le lexical était déjà très bas (cas
    comme "1.4 pâtisserie" : lex=0.03). Cette condition est
    indispensable : le signal sémantique (embeddings) a une similarité
    de base non nulle entre deux textes français quelconques, même sur
    des sujets totalement différents (même limite déjà documentée pour
    detecter_sections_hors_sujet_confirmees plus bas dans ce fichier).
    Sans ce garde-fou, ce bruit de base peut à tort faire passer le
    seuil de veto pour une section réellement hors sujet, écrasant un
    jugement du LLM pourtant correct (cas réel observé : le chapitre
    pâtisserie, hors sujet de façon flagrante, disparaissait du résultat
    final après l'ajout d'un veto trop confiant dans le signal sémantique
    seul).
    """
    if not incertaines:
        return True

    entree = _trouver_incertaine_correspondante(item_hors_sujet, incertaines)
    if entree is None:
        return True  # non ancré -> halluciné

    sim_lexicale = entree.get("similarite_lexicale", 1.0)
    if sim_lexicale < SEUIL_LEXICAL_CONFIRME_HORS_SUJET:
        return False  # lexical déjà très bas -> jamais de veto, on fait confiance au LLM

    sim_semantique = entree.get("similarite_semantique")
    sim_reste = entree.get("similarite_reste_rapport")

    if sim_semantique is not None and sim_semantique >= SEUIL_SEMANTIQUE_VETO_LLM:
        return True  # veto : clairement dans le sujet sémantiquement
    if sim_reste is not None and sim_reste >= SEUIL_RUPTURE_VETO_LLM:
        return True  # veto : clairement intégrée au reste du document

    return False  # ancré, et aucun signal numérique ne contredit le LLM


# ── 10. Score recalculé par pondération en Python (inchangé) ─────

def _recalculer_score_et_priorite(
    nb_erreurs: int, nb_incoherences: int, nb_hors_sujet: int
) -> tuple[int, str]:
    """
    Recalcule le score de façon déterministe et reproductible.
    Pondération : un "hors sujet" est jugé plus grave qu'une simple
    erreur de contenu, une incohérence est intermédiaire. Chaque
    catégorie est plafonnée avant pondération pour limiter la variance
    du LLM. Le hors-sujet n'est pas plafonné : il est déjà borné par la
    classification déterministe (confirmées + incertaines plafonnées à
    NB_SECTIONS_INCERTAINES_MAX), donc son nombre est déjà fiable.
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


# ── 11. La fonction principale de l'agent ─────────────────────────

def analyser_contenu(texte_rapport: str, chemin_pdf: str | None = None) -> ResultatContenu:
    """
    Analyse la pertinence, cohérence et adéquation au sujet du rapport
    PFE avec l'architecture hybride multi-domaine décrite en tête de
    fichier : extraction de mots-clés indépendante du domaine,
    lemmatisation, similarité lexicale + sémantique + comparaison au
    reste du rapport, classification déterministe, et validation LLM
    uniquement sur les sections réellement incertaines.

    chemin_pdf (nouveau) : chemin du PDF temporaire, utilisé UNIQUEMENT
    pour l'extraction du sujet — si la page de garde s'avère être une
    image (pas de texte natif exploitable), une OCR ciblée de cette
    seule page est tentée avant de la soumettre au LLM (voir
    extraire_sujet / _extraire_texte_page_garde). Optionnel : sans lui,
    l'extraction du sujet se limite au texte natif de la page de garde.
    """
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_TOKENS,
        seed=LLM_SEED,
    )

    print("🔍 Agent contenu en cours d'analyse...")

    # 1. Sujet — extrait par le LLM à partir de la page de garde (avec
    #    repli OCR automatique si cette page s'avère être une image).
    #    Le sujet détecté est affiché en console par extraire_sujet_llm,
    #    pour vérifier la fiabilité de cette extraction sur des rapports
    #    réels.
    sujet = extraire_sujet(texte_rapport, llm=llm, chemin_pdf=chemin_pdf)

    # 2. Découpage en sections sur TOUT le rapport
    sections = decouper_en_sections(texte_rapport)
    print(f"   📑 {len(sections)} section(s) détectée(s) dans le rapport.")

    # 3. Mots-clés du sujet, indépendants du domaine
    corpus_reference = [s["texte"] for s in sections]
    print("   🔑 Extraction des mots-clés du sujet...")
    mots_cles_sujet = extraire_mots_cles_sujet(sujet, corpus_reference)
    if mots_cles_sujet:
        print(f"   ✅ {len(mots_cles_sujet)} mot(s)-clé(s) extrait(s) : {', '.join(mots_cles_sujet[:8])}...")
    else:
        print("   ⚠️  Aucun mot-clé extrait du sujet — signal lexical désactivé pour ce run.")

    # 4/5/6. Classification déterministe (lexical + sémantique + reste du rapport)
    print("   🧭 Classification déterministe des sections (lexical + sémantique)...")
    classement = classer_sections(sections, sujet, mots_cles_sujet)
    print(f"   🔒 {len(classement['confirmees_hors_sujet'])} section(s) confirmée(s) hors sujet, "
          f"{len(classement['confirmees_dans_sujet'])} confirmée(s) dans le sujet, "
          f"{len(classement['incertaines'])} incertaine(s) (transmise(s) au LLM).")

    incertaines_prioritaires = _selectionner_incertaines_prioritaires(
        classement["incertaines"], NB_SECTIONS_INCERTAINES_MAX
    )

    # 7. Grille RAG externe (critères académiques)
    print("   📚 Recherche de la grille d'évaluation (RAG)...")
    chunks_grille = rag.rechercher(COLLECTION_CONTENU, sujet, k=5)
    contexte_rag = rag.formater_contexte_rag(chunks_grille, titre="GRILLE D'ÉVALUATION PFE")
    if chunks_grille:
        print(f"   ✅ {len(chunks_grille)} critère(s) de la grille injecté(s).")
    else:
        print("   ⚠️  Grille RAG non trouvée — l'agent continue sans (collection indexée ?).")

    # 8. Construction du prompt
    intro = sections[0]["texte"][:2500] if sections else texte_rapport[:2500]
    conclusion = sections[-1]["texte"][:2000] if sections else texte_rapport[-2000:]

    prompt_final = PROMPT_CONTENU.format(
        sujet=sujet,
        contexte_rag=contexte_rag,
        resume_sections=_formater_resume_sections(sections, classement),
        texte_incertaines=_formater_incertaines(incertaines_prioritaires),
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
        # schéma demandé (ex: liste de dicts au lieu de strings).
        def _normaliser_en_str(item) -> str:
            if isinstance(item, str):
                return item
            if isinstance(item, dict):
                return " / ".join(f"{k} : {v}" for k, v in item.items())
            return str(item)

        for champ in ("erreurs", "points_forts", "incoherences", "hors_sujet"):
            if champ in donnees and isinstance(donnees[champ], list):
                donnees[champ] = [_normaliser_en_str(it) for it in donnees[champ]]

        # Filtre 1 : sections normales interdites (remerciements, page de
        # garde, sommaire, bibliographie...) ne doivent jamais apparaître,
        # y compris glissées dans erreurs/incoherences.
        def _sans_sections_normales(items: list[str]) -> list[str]:
            return [it for it in items if not any(mot in it.lower() for mot in MOTS_SECTIONS_NORMALES_TITRE)]

        # Filtre 1ter : jugements de pertinence déguisés dans
        # erreurs/incoherences au lieu de passer par hors_sujet.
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

        # Filtre 1bis : références à un numéro de section inexistant.
        nb_sections_totales = len(sections)

        def _reference_section_inexistante(texte: str) -> bool:
            for numero in re.findall(r'(?:section|chapitre)\s+n?°?\s*(\d+)', texte, re.IGNORECASE):
                if int(numero) > nb_sections_totales:
                    return True
            return False

        def _sans_sections_inexistantes(items: list[str]) -> list[str]:
            return [it for it in items if not _reference_section_inexistante(it)]

        hors_sujet_llm_bruts = donnees.get("hors_sujet", [])
        hors_sujet_llm_filtres = _sans_sections_normales(hors_sujet_llm_bruts)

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

        # Filtre 2 (anti-hallucination) : le LLM ne doit confirmer que
        # des sections qui figuraient bien parmi les "incertaines"
        # proposées — jamais une section déjà tranchée automatiquement
        # ni une section inventée.
        nb_avant_filtre2 = len(hors_sujet_llm_filtres)
        hors_sujet_llm_filtres = [
            hs for hs in hors_sujet_llm_filtres
            if not _est_hors_sujet_non_confirme(hs, incertaines_prioritaires)
        ]
        nb_rejetes = nb_avant_filtre2 - len(hors_sujet_llm_filtres)
        if nb_rejetes:
            print(f"   🧹 {nb_rejetes} 'hors sujet' halluciné(s) retiré(s) "
                  f"(hors du périmètre des sections incertaines).")

        # Fusion finale : les sections confirmées automatiquement (étape
        # 6) sont TOUJOURS ajoutées, indépendamment de ce que le LLM a
        # dit ou non — c'est la garantie déterministe de cette
        # architecture. Les sections incertaines confirmées par le LLM
        # s'y ajoutent ensuite.
        hors_sujet_final = []
        for entree in classement["confirmees_hors_sujet"]:
            message = _message_hors_sujet_confirme(entree)
            if not _section_deja_signalee_hors_sujet(entree, hors_sujet_final):
                hors_sujet_final.append(message)

        for item_llm in hors_sujet_llm_filtres:
            if not _section_deja_signalee_hors_sujet({"titre": item_llm[:20]}, hors_sujet_final):
                hors_sujet_final.append(item_llm)

        donnees["hors_sujet"] = hors_sujet_final

        # Score recalculé de façon déterministe
        score, priorite = _recalculer_score_et_priorite(
            nb_erreurs=len(donnees.get("erreurs", [])),
            nb_incoherences=len(donnees.get("incoherences", [])),
            nb_hors_sujet=len(hors_sujet_final),
        )
        donnees["score"] = score
        donnees["priorite"] = priorite
        donnees["nombre_erreurs"] = len(donnees.get("erreurs", []))

        # Le "resume" est un champ libre du LLM, jamais passé dans les
        # filtres ci-dessus — il peut donc contredire les listes
        # retenues après filtrage (section normale mentionnée, ou
        # jugement hors-sujet affirmé alors qu'aucune section n'a été
        # confirmée). On le remplace par un résumé déterministe dans
        # ces deux cas plutôt que de laisser un jugement non vérifié
        # passer dans la seule partie du résultat qui y échappait.
        resume_llm = donnees.get("resume", "") or ""
        resume_mentionne_section_normale = any(mot in resume_llm.lower() for mot in MOTS_SECTIONS_NORMALES_TITRE)
        resume_affirme_hors_sujet_non_confirme = (
            not hors_sujet_final
            and any(mot in resume_llm.lower() for mot in MOTIFS_JUGEMENT_PERTINENCE)
        )

        if resume_mentionne_section_normale or resume_affirme_hors_sujet_non_confirme:
            if resume_mentionne_section_normale:
                print("   🧹 Résumé reformulé (mentionnait une section normale interdite).")
            else:
                print("   🧹 Résumé reformulé (affirmait un problème de pertinence non confirmé).")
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


# ── 12. Test direct ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_contenu(texte, chemin_pdf=chemin)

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