"""
detection_structure.py
────────────────────────
Détection DÉTERMINISTE (regex) de la présence des sections obligatoires
d'un rapport PFE, et de la cohérence de numérotation des chapitres.

VERSION 2 — SOMMAIRE COMME SOURCE DE VÉRITÉ :
Au lieu de détecter les chapitres uniquement par regex dans le corps du
texte (fragile : un sommaire mal exclu produit des doublons, cf. bug
observé où "Chapitre 1" à "5" étaient tous signalés "répétés" à cause
d'une fenêtre d'exclusion de sommaire trop courte), on lit d'abord le
SOMMAIRE — qui liste déjà, dans l'ordre voulu par l'auteur, tous les
chapitres attendus — puis on VÉRIFIE la présence de chacun dans le
corps, au lieu de les REDÉCOUVRIR par regex.

Avantages :
  - la numérotation est vérifiée sur l'ordre du sommaire (vérité de
    l'auteur), jamais faussée par un artefact de parsing du corps ;
  - un chapitre annoncé au sommaire mais absent du corps devient une
    vraie erreur actionnable, au lieu d'un faux "numéro répété" ;
  - plus besoin de deviner où s'arrête le sommaire avec une fenêtre de
    taille fixe (ancien LIMITE_PLAGE_SOMMAIRE).

Repli : si aucun sommaire exploitable n'est trouvé (absent, scanné en
image, ou moins de 2 entrées de niveau chapitre détectées), on retombe
entièrement sur l'ancienne détection par regex dans le corps — jamais
bloquant, dégradation propre comme le reste du projet (RAG, OCR...).

VERSION BILINGUE : les rapports PFE peuvent être rédigés en français OU
en anglais (ex: "Chapter 1" au lieu de "Chapitre 1", "Table of Contents"
au lieu de "Sommaire", "Acknowledgements" au lieu de "Remerciements",
"General Introduction" / "General Conclusion"). Tous les motifs
ci-dessous acceptent désormais les deux langues.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

# Taille du texte considérée comme "tout début" du rapport pour chercher
# les indices de page de garde.
TAILLE_PAGE_GARDE = 3000

# Taille de fenêtre pour chercher sommaire/remerciements/résumé : ce sont
# des sections qui se trouvent normalement dans les toutes premières pages.
TAILLE_AVANT_PROPOS = 15000

# Taille de fenêtre pour chercher la conclusion générale, en partant de la fin.
TAILLE_FIN = 15000

# Zone maximale lue après le titre "Sommaire" pour y chercher des entrées
# — large plutôt que fine : on s'arrête de toute façon dès qu'on ne
# trouve plus d'entrées valides (voir LIGNES_VIDES_FIN_SOMMAIRE), cette
# constante n'est qu'un garde-fou contre un cas pathologique.
TAILLE_MAX_ZONE_SOMMAIRE = 20000

# Nombre de lignes vides consécutives qui signalent la fin du sommaire
# (une fois qu'au moins une entrée a déjà été trouvée).
LIGNES_VIDES_FIN_SOMMAIRE = 4

# Similarité minimale (proportion de mots du titre du sommaire retrouvés
# dans un titre du corps) pour considérer qu'un chapitre annoncé au
# sommaire a bien été retrouvé dans le corps.
SEUIL_SIMILARITE_TITRE = 0.5

# Écart minimal (en caractères) entre deux détections de "Chapitre N"
# dans le corps pour que la première soit retenue comme un vrai titre
# — filtre de repli utilisé uniquement quand on retombe sur l'ancienne
# méthode par regex pur (pas de sommaire exploitable) : une détection
# suivie de très près par une autre est le signe d'un sommaire non
# exclu, pas d'un vrai chapitre.
ECART_MIN_ENTRE_CHAPITRES_CORPS = 500


@dataclass
class Chapitre:
    numero_texte: str                    # "1", "I", "01", ...
    numero_normalise: Optional[int]
    position: int                        # position (index caractère) dans le texte complet
    titre_ligne: str
    trouve_dans_corps: bool = True        # False = annoncé au sommaire mais introuvable dans le corps


@dataclass
class DetectionStructure:
    page_garde: bool
    sommaire: bool
    remerciements: bool
    resume_abstract: bool
    introduction: bool
    conclusion_generale: bool
    chapitres: list = field(default_factory=list)          # list[Chapitre]
    numerotation_coherente: bool = True
    anomalies_numerotation: list = field(default_factory=list)  # list[str]
    institution_detectee: Optional[str] = None
    chapitres_source: str = "corps"      # "sommaire" (fiable) ou "corps" (repli regex)


# ── Patterns ────────────────────────────────────────────────────

_PATTERNS_INDICATEURS_PAGE_GARDE = [
    # ── Français ──
    r"projet\s+de\s+fin\s+d[’']?\s*études?",
    r"\bPFE\b",
    r"encadr[ée]\s+par",
    r"r[ée]alis[ée]\s+par",
    r"ann[ée]e\s+universitaire",
    r"soutenu\s+le",
    r"institut\s+sup[ée]rieur",
    r"facult[ée]\s+des\s+sciences",
    r"universit[ée]",
    # ── Anglais ──
    r"end\s+of\s+study\s+project",
    r"final\s+year\s+project",
    r"graduation\s+project",
    r"supervised\s+by",
    r"academic\s+supervisor",
    r"industrial\s+supervisor",
    r"defended\s+on",
    r"presented\s+at",
    r"national\s+engineering\s+school",
    r"national\s+engineering\s+diploma",
    r"\buniversity\b",
    r"\bfaculty\s+of\b",
    r"academic\s+year",
    r"in\s+partial\s+fulfill?ment\s+of",
]

# Sommaire / Table des matières
_PATTERN_SOMMAIRE = re.compile(
    r"^\s*(sommaire|table\s+des\s+mati[èe]res|table\s+of\s+contents|contents)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Remerciements / Acknowledgements
_PATTERN_REMERCIEMENTS = re.compile(
    r"^\s*(remerciements?|acknowledge?ments?)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Introduction (générale) / (General) Introduction
_PATTERN_INTRODUCTION = re.compile(
    r"^\s*(introduction(\s+g[ée]n[ée]rale)?|general\s+introduction.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Résumé / Abstract — tolère le ":" après Résumé/Abstract (template ENIS)
_PATTERN_RESUME = re.compile(
    r"^\s*(r[ée]sum[ée]|abstract)\s*:?\s*$", re.IGNORECASE | re.MULTILINE
)

# Conclusion (générale) / (General) Conclusion
_PATTERN_CONCLUSION = re.compile(
    r"^\s*(conclusion(\s+g[ée]n[ée]rale)?|general\s+conclusion.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Chapitre N / Chapter N — utilisé pour (a) le repli sans sommaire,
# (b) chercher la confirmation d'un chapitre annoncé au sommaire dans
# le corps.
_PATTERN_CHAPITRE = re.compile(
    r"^\s*(?:chapitre|chapter)\s+([ivxlcdm]+|\d+)\s*[:\.\-–]?\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)

# Une ligne de sommaire se termine par des pointillés de suite (au moins
# 2, en pratique souvent beaucoup plus) suivis d'un numéro de page.
_MOTIF_FIN_ENTREE_SOMMAIRE = re.compile(r'\.{2,}\s*\d+\s*$')

# Extraction du numéro + titre d'une entrée de sommaire de NIVEAU
# CHAPITRE — accepte "Chapitre 1 ...", "Chapter I ...", ou un numéro nu
# en tête de ligne ("1. Introduction générale ...... 5"). Le préfixe
# "chapitre/chapter" est optionnel car certains sommaires ne le
# répètent pas devant chaque entrée.
_MOTIF_ENTREE_SOMMAIRE_CHAPITRE = re.compile(
    r"^\s*(?:chapitre|chapter)?\s*([ivxlcdm]+|\d+)\s*[:\.\-–]?\s*(.+?)\s*\.{2,}\s*\d+\s*$",
    re.IGNORECASE
)

# Une entrée de SOUS-section a un numéro à points ("1.1", "2.3.1"...) —
# on l'exclut du niveau chapitre : seul un numéro "simple" (sans point)
# ou un chiffre romain compte comme un chapitre de premier niveau.
_MOTIF_NUMERO_SOUS_SECTION = re.compile(r'^\d+(\.\d+)+$')

_INSTITUTIONS_CONNUES = {
    "ISGIS": r"\bISGIS\b",
    "ISET": r"\bISET\w*\b",
    "ISG": r"\bISG\b",
    "ISI": r"\bISI\b",
    "ENSI": r"\bENSI\b",
    "ESPRIT": r"\bESPRIT\b",
    "INSAT": r"\bINSAT\b",
    "FST": r"\bFST\b",
    "ENIT": r"\bENIT\b",
    "ENIS": r"\bENIS\b",
    "FSEG": r"\bFSEG\w*\b",
    "ISAMM": r"\bISAMM\b",
    "TEK-UP": r"\bTEK-UP\b",
    "ESIP": r"\bESIP\b",
    "ESSAT": r"\bESSAT\b",
}


def detecter_institution(texte_debut: str) -> Optional[str]:
    for nom, motif in _INSTITUTIONS_CONNUES.items():
        if re.search(motif, texte_debut, re.IGNORECASE):
            return nom
    return None


def _romain_vers_entier(romain: str) -> Optional[int]:
    valeurs = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    romain = romain.upper()
    if not romain or not all(c in valeurs for c in romain):
        return None
    total, precedent = 0, 0
    for c in reversed(romain):
        v = valeurs[c]
        total += v if v >= precedent else -v
        precedent = v
    return total


def _normaliser_numero(numero_texte: str) -> Optional[int]:
    if numero_texte.isdigit():
        return int(numero_texte)
    return _romain_vers_entier(numero_texte)


def detecter_page_garde(texte_debut: str) -> bool:
    """Une page de garde est déclarée présente si au moins 2 indicateurs
    typiques apparaissent dans le tout début du document."""
    nb_trouves = sum(
        1 for p in _PATTERNS_INDICATEURS_PAGE_GARDE
        if re.search(p, texte_debut, re.IGNORECASE)
    )
    return nb_trouves >= 2


# ── NOUVEAU : extraction du sommaire comme source de vérité ───────

def _signature_mots(titre: str) -> set:
    """Représente un titre par l'ensemble de ses mots significatifs
    (>=3 lettres, minuscules) — sert à recouper un titre du sommaire
    avec sa contrepartie dans le corps malgré des différences de casse,
    de ponctuation, ou un retour à la ligne au milieu d'un titre long."""
    return set(re.findall(r"[a-zà-öø-ÿ]{3,}", titre.lower()))


def extraire_chapitres_du_sommaire(texte: str) -> list:
    """
    Repère la section Sommaire/Table des matières/Table of Contents, et
    en extrait chaque entrée de NIVEAU CHAPITRE (pas les sous-sections
    numérotées "1.1", "1.2"...) sous forme de dicts
    {"numero_texte", "numero_normalise", "titre"}, DANS L'ORDRE où
    l'auteur les a listées.

    Cette liste sert de RÉFÉRENCE : plutôt que de re-découvrir les
    chapitres par regex dans tout le corps (fragile — cf. le bug où un
    sommaire mal exclu produisait des "numéros répétés" fantômes), on
    lit une fois ce que l'auteur a déjà annoncé, puis on VÉRIFIE sa
    présence dans le corps (voir localiser_chapitres_dans_corps).

    Retourne une liste vide si aucun titre "Sommaire/Table des
    matières/Table of Contents" n'est trouvé, ou si moins de 2 entrées
    de niveau chapitre en ressortent (repli attendu dans ces cas : voir
    detecter_structure_complete).
    """
    m_titre = _PATTERN_SOMMAIRE.search(texte)
    if not m_titre:
        return []

    zone = texte[m_titre.end():m_titre.end() + TAILLE_MAX_ZONE_SOMMAIRE]
    lignes = zone.split("\n")

    entrees = []
    tampon_titre = ""          # fragments de titre en attente (cas d'un titre coupé sur 2 lignes)
    lignes_vides_consecutives = 0

    for ligne in lignes:
        ligne_nettoyee = ligne.strip()

        if not ligne_nettoyee:
            lignes_vides_consecutives += 1
            # On tolère quelques lignes vides ISOLÉES à l'intérieur du
            # sommaire (mise en page), mais plusieurs consécutives une
            # fois qu'on a déjà trouvé des entrées = fin du sommaire.
            if lignes_vides_consecutives >= LIGNES_VIDES_FIN_SOMMAIRE and entrees:
                break
            continue
        lignes_vides_consecutives = 0

        if _MOTIF_FIN_ENTREE_SOMMAIRE.search(ligne_nettoyee):
            # Ligne complète (avec pointillés + numéro de page) : on la
            # combine avec un éventuel fragment de titre en attente
            # (titre trop long, coupé sur la ligne précédente sans
            # pointillés), puis on tente l'extraction.
            ligne_complete = f"{tampon_titre} {ligne_nettoyee}".strip() if tampon_titre else ligne_nettoyee
            tampon_titre = ""

            m = _MOTIF_ENTREE_SOMMAIRE_CHAPITRE.match(ligne_complete)
            if not m:
                continue
            numero_texte, titre = m.group(1), m.group(2).strip(" .-–")

            # Exclut les sous-sections (numéro à points) : seul un
            # niveau chapitre (numéro simple ou romain) est retenu ici.
            if _MOTIF_NUMERO_SOUS_SECTION.match(numero_texte):
                continue
            if not titre:
                continue

            entrees.append({
                "numero_texte": numero_texte,
                "numero_normalise": _normaliser_numero(numero_texte),
                "titre": titre,
            })
        else:
            # Ligne sans pointillés/numéro : probablement le début d'un
            # titre trop long, coupé par la mise en page — on la met en
            # attente pour la recombiner avec la ligne suivante.
            # Garde-fou : une ligne trop longue n'est presque jamais un
            # simple fragment de titre (probablement du texte hors
            # sommaire) -> on ignore plutôt que de fausser l'entrée
            # suivante.
            if len(ligne_nettoyee) < 100:
                tampon_titre = ligne_nettoyee

    return entrees


def localiser_chapitres_dans_corps(chapitres_sommaire: list, texte: str, position_apres: int) -> list:
    """
    Pour chaque chapitre annoncé dans le sommaire (dans l'ordre de
    l'auteur), cherche le titre correspondant dans le CORPS du rapport
    (après la fin du sommaire, jamais avant — sinon on re-matcherait le
    sommaire lui-même) et construit la liste finale de Chapitre.

    Recoupement par similarité de mots (pas une égalité stricte) : un
    titre peut être écrit légèrement différemment entre le sommaire et
    le corps (casse, ponctuation, retour à la ligne).

    Un chapitre non retrouvé (trouve_dans_corps=False) obtient une
    position = position de fin de la zone de recherche, uniquement pour
    ne pas casser l'ordre attendu par extraire_transitions — il ne
    produira pas de vraie transition exploitable, mais n'empêche pas le
    calcul du score ni l'affichage de l'anomalie correspondante.
    """
    corps = texte[position_apres:]
    matches_disponibles = list(_PATTERN_CHAPITRE.finditer(corps))
    deja_utilises = set()

    resultats = []
    for entree in chapitres_sommaire:
        signature_attendue = _signature_mots(entree["titre"])
        meilleur_match, meilleure_similarite = None, 0.0

        for i, m in enumerate(matches_disponibles):
            if i in deja_utilises:
                continue
            signature_corps = _signature_mots(m.group(2).strip())
            if not signature_attendue or not signature_corps:
                continue
            intersection = signature_attendue & signature_corps
            similarite = len(intersection) / len(signature_attendue)
            if similarite > meilleure_similarite:
                meilleur_match, meilleure_similarite = m, similarite
                meilleur_index = i

        if meilleur_match is not None and meilleure_similarite >= SEUIL_SIMILARITE_TITRE:
            deja_utilises.add(meilleur_index)
            resultats.append(Chapitre(
                numero_texte=entree["numero_texte"],
                numero_normalise=entree["numero_normalise"],
                position=position_apres + meilleur_match.start(),
                titre_ligne=meilleur_match.group(0).strip()[:120],
                trouve_dans_corps=True,
            ))
        else:
            resultats.append(Chapitre(
                numero_texte=entree["numero_texte"],
                numero_normalise=entree["numero_normalise"],
                position=len(texte),  # position neutre, en fin de document
                titre_ligne=f"{entree['numero_texte']} — {entree['titre']}"[:120],
                trouve_dans_corps=False,
            ))

    return resultats


# ── Repli : ancienne détection par regex pur dans le corps ────────
# (utilisée seulement si aucun sommaire exploitable n'a été trouvé)

def detecter_chapitres_par_regex_corps(texte: str) -> list:
    """
    Détecte les lignes "Chapitre N" / "Chapter N" par simple regex dans
    tout le corps, SANS s'appuyer sur le sommaire. Repli utilisé
    uniquement quand extraire_chapitres_du_sommaire() n'a rien donné
    d'exploitable (pas de sommaire, sommaire scanné en image, ou moins
    de 2 entrées de niveau chapitre reconnues).

    Filtre anti faux-positif : deux détections trop rapprochées
    (< ECART_MIN_ENTRE_CHAPITRES_CORPS caractères) sont le signe d'un
    sommaire non filtré (une succession d'entrées "Chapitre X ... page")
    plutôt que de vrais titres séparés par du contenu réel — on ne garde
    alors que la première de la paire.
    """
    matches = [m for m in _PATTERN_CHAPITRE.finditer(texte)]
    if not matches:
        return []

    # Filtre 1 : écart minimal avec la détection suivante.
    filtres = []
    for i, m in enumerate(matches):
        fin_zone = matches[i + 1].start() if i + 1 < len(matches) else len(texte)
        if fin_zone - m.start() >= ECART_MIN_ENTRE_CHAPITRES_CORPS:
            filtres.append(m)

    chapitres = []
    for m in filtres:
        titre = m.group(2).strip().lstrip(",:;.-– ")
        if titre and titre[0].islower():
            continue  # "Chapter 1 presents..." = mention en prose, pas un titre

        numero_texte = m.group(1)
        numero_normalise = _normaliser_numero(numero_texte)

        # Filtre 2 : fusionne les détections consécutives de MÊME numéro
        # (en-tête/pied de page répété sur chaque page du chapitre).
        if (chapitres
                and numero_normalise is not None
                and numero_normalise == chapitres[-1].numero_normalise):
            continue

        chapitres.append(Chapitre(
            numero_texte=numero_texte,
            numero_normalise=numero_normalise,
            position=m.start(),
            titre_ligne=m.group(0).strip()[:120],
            trouve_dans_corps=True,
        ))
    return chapitres


def verifier_numerotation(chapitres: list):
    """Vérifie que les chapitres apparaissent dans l'ordre croissant,
    sans saut ni doublon. Retourne (coherente: bool, anomalies: list[str])."""
    anomalies = []
    numeros = [c.numero_normalise for c in chapitres if c.numero_normalise is not None]

    if not numeros:
        return True, anomalies

    vus = []
    attendu = 1
    for n in numeros:
        if n in vus:
            anomalies.append(f"Numéro de chapitre {n} répété.")
        elif n > attendu:
            anomalies.append(
                f"Saut de numérotation : chapitre {attendu} absent avant le chapitre {n}."
            )
        elif n < attendu:
            anomalies.append(f"Chapitre {n} apparaît hors séquence (après le chapitre {attendu - 1}).")
        vus.append(n)
        attendu = max(attendu, n) + 1

    return len(anomalies) == 0, anomalies


def detecter_structure_complete(texte_complet: str, texte_page_garde_ocr: str = "") -> DetectionStructure:
    """Point d'entrée unique.

    Stratégie de détection des chapitres, dans l'ordre :
      1. Essaie d'extraire les chapitres depuis le SOMMAIRE (source de
         vérité de l'auteur) et de les localiser dans le corps.
      2. Si le sommaire n'a donné aucune entrée exploitable (< 2
         chapitres de niveau 1 reconnus), retombe sur l'ancienne
         détection par regex pur dans tout le corps.

    Dans les deux cas, la cohérence de numérotation est vérifiée sur la
    liste obtenue, dans l'ordre où elle a été construite (ordre du
    sommaire si disponible, ordre d'apparition dans le corps sinon).

    Un chapitre annoncé au sommaire mais introuvable dans le corps
    (trouve_dans_corps=False) est ajouté aux anomalies avec un message
    actionnable, plutôt que de fausser silencieusement le calcul.
    """
    texte_debut = texte_complet[:TAILLE_PAGE_GARDE]
    texte_debut_institution = (
        f"{texte_debut}\n{texte_page_garde_ocr}" if texte_page_garde_ocr else texte_debut
    )

    m_sommaire = _PATTERN_SOMMAIRE.search(texte_complet)
    chapitres_sommaire = extraire_chapitres_du_sommaire(texte_complet)

    if len(chapitres_sommaire) >= 2 and m_sommaire:
        chapitres = localiser_chapitres_dans_corps(
            chapitres_sommaire, texte_complet, position_apres=m_sommaire.end()
        )
        chapitres_source = "sommaire"
    else:
        chapitres = detecter_chapitres_par_regex_corps(texte_complet)
        chapitres_source = "corps"

    numerotation_ok, anomalies = verifier_numerotation(chapitres)

    # Ajout des chapitres annoncés au sommaire mais jamais retrouvés
    # dans le corps — anomalie distincte et actionnable, jamais confondue
    # avec un problème de numérotation.
    for c in chapitres:
        if not c.trouve_dans_corps:
            anomalies.append(
                f"Le chapitre {c.numero_texte} ({c.titre_ligne.split('—', 1)[-1].strip()}) "
                f"est annoncé dans le sommaire mais introuvable dans le corps du rapport."
            )
            numerotation_ok = False
    return DetectionStructure(
        page_garde=detecter_page_garde(texte_debut),
        sommaire=bool(m_sommaire),
        remerciements=bool(_PATTERN_REMERCIEMENTS.search(texte_complet[:TAILLE_AVANT_PROPOS])),
        resume_abstract=bool(_PATTERN_RESUME.search(texte_complet)),
        introduction=bool(_PATTERN_INTRODUCTION.search(texte_complet)),
        conclusion_generale=bool(_PATTERN_CONCLUSION.search(texte_complet[-TAILLE_FIN:])),
        chapitres=[c for c in chapitres if c.trouve_dans_corps],  # extraire_transitions n'a besoin que des vrais
        numerotation_coherente=numerotation_ok,
        anomalies_numerotation=anomalies,
        institution_detectee=detecter_institution(texte_debut_institution),
        chapitres_source=chapitres_source,
    )


def extraire_transitions(texte_complet: str, chapitres: list, fenetre: int = 400) -> list:
    """Extrait, pour chaque frontière chapitre_i → chapitre_i+1, un court
    passage (fin du chapitre précédent + début du suivant). Inchangé —
    ne reçoit désormais que des chapitres réellement trouve_dans_corps
    (filtrés dans detecter_structure_complete), donc les positions sont
    toujours fiables."""
    transitions = []
    for i in range(len(chapitres) - 1):
        actuel, suivant = chapitres[i], chapitres[i + 1]
        fin_actuel = texte_complet[max(0, suivant.position - fenetre):suivant.position]
        debut_suivant = texte_complet[suivant.position:suivant.position + fenetre]
        transitions.append({
            "de": actuel.titre_ligne,
            "vers": suivant.titre_ligne,
            "extrait_fin": fin_actuel.strip(),
            "extrait_debut": debut_suivant.strip(),
        })
    return transitions