"""
detection_structure.py
────────────────────────
Détection DÉTERMINISTE (regex) de la présence des sections obligatoires
d'un rapport PFE, et de la cohérence de numérotation des chapitres.

Principe : tout ce qui est un fait vérifiable sans ambiguïté (une section
est là ou elle n'est pas là) est décidé ici, en Python pur — jamais par le
LLM. Le LLM n'intervient que plus tard, pour le jugement qualitatif
(agent_structure.py), sur des choses qu'un regex ne peut pas trancher
(la transition entre deux chapitres est-elle bien écrite ?).

VERSION BILINGUE : les rapports PFE peuvent être rédigés en français OU
en anglais (ex: "Chapter 1" au lieu de "Chapitre 1", "Table of Contents"
au lieu de "Sommaire", "Acknowledgements" au lieu de "Remerciements",
"General Introduction" / "General Conclusion"). Tous les motifs
ci-dessous acceptent désormais les deux langues, pour éviter qu'un
rapport anglais complet et bien structuré reçoive un score artificiellement
bas simplement parce que les regex ne reconnaissaient que le français.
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


@dataclass
class Chapitre:
    numero_texte: str                    # "1", "I", "01", ...
    numero_normalise: Optional[int]
    position: int                        # position (index caractère) dans le texte complet
    titre_ligne: str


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

# Résumé / Abstract (déjà bilingue à l'origine)
_PATTERN_RESUME = re.compile(
    r"^\s*(r[ée]sum[ée]|abstract)\s*$", re.IGNORECASE | re.MULTILINE
)

# Introduction (générale) / (General) Introduction
# Accepte l'ordre français ("Introduction générale") ET l'ordre anglais
# inversé ("General Introduction").
_PATTERN_INTRODUCTION = re.compile(
    r"^\s*(introduction(\s+g[ée]n[ée]rale)?|general\s+introduction)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Conclusion (générale) / (General) Conclusion
# ".*" à la fin du côté anglais pour absorber les variantes du type
# "General Conclusion and Perspectives" (titre composé, courant en anglais).
_PATTERN_CONCLUSION = re.compile(
    r"^\s*(conclusion(\s+g[ée]n[ée]rale)?|general\s+conclusion.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# Chapitre N / Chapter N
# NOTE : un groupe supplémentaire ("chapitre|chapter") a été ajouté en tête
# -> le numéro de chapitre capturé est maintenant le groupe 2 (pas le
# groupe 1 comme avant). Voir detecter_chapitres() plus bas, déjà ajusté
# en conséquence.
_PATTERN_CHAPITRE = re.compile(
    r"^\s*(?:chapitre|chapter)\s+([ivxlcdm]+|\d+)\s*[:\.\-–]?\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)

_INSTITUTIONS_CONNUES = {
    "ISGIS": r"\bISGIS\b",
    # \w* regroupe TOUS les campus sous la même collection (ex: "ISET
    # Jendouba", "ISET Kairouan", "ISETJ" écrit en un seul mot...) —
    # volontaire : l'utilisateur veut un regroupement par type
    # d'institution, pas par campus individuel.
    "ISET": r"\bISET\w*\b",
    "ISG": r"\bISG\b",
    "ISI": r"\bISI\b",
    "ENSI": r"\bENSI\b",
    "ESPRIT": r"\bESPRIT\b",
    "INSAT": r"\bINSAT\b",
    "FST": r"\bFST\b",
    "ENIT": r"\bENIT\b",
    "ENIS": r"\bENIS\b",  # Ecole Nationale d'Ingénieurs de Sfax — absente avant, ajoutée
    # FSEG (pas seulement FSEGT) : regroupe Tunis, Sfax, Nabeul,
    # Mahdia... sous une seule collection "structure_fseg", au lieu de
    # ne reconnaître que la variante de Tunis comme avant.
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


def _plages_sommaire(texte: str) -> list[tuple[int, int]]:
    """
    Renvoie les plages (début, fin) des sections "Sommaire" / "Table des
    matières" / "Table of Contents" (le même motif _PATTERN_SOMMAIRE
    reconnaît les trois). À l'intérieur de ces plages, les lignes
    "Chapitre N ... 12" sont des entrées de sommaire, pas de vrais titres —
    on les exclut en bloc plutôt que ligne par ligne, car un titre de
    chapitre long y est souvent coupé sur 2 lignes (points de suite +
    numéro de page sur la ligne suivante), ce qui fait échapper un filtre
    ligne par ligne à ces entrées.
    Chaque plage s'arrête à la prochaine "Introduction (générale)" trouvée
    après le titre (cas du Sommaire, en tête de document), ou va jusqu'à
    la fin du texte s'il n'y en a pas (cas de la Table des matières finale).
    """
    plages = []
    for m in _PATTERN_SOMMAIRE.finditer(texte):
        debut = m.start()
        m_intro = _PATTERN_INTRODUCTION.search(texte, debut)
        fin = m_intro.start() if m_intro else len(texte)
        plages.append((debut, fin))
    return plages


def detecter_chapitres(texte: str) -> list:
    """
    Détecte les lignes "Chapitre N" / "Chapter N". Deux filtres, dans
    l'ordre :
    1) Ignore tout match tombant dans une plage Sommaire / Table des
       matières / Table of Contents (cf. _plages_sommaire).
    2) Fusionne les détections consécutives de MÊME numéro — un en-tête ou
       pied de page répété "Chapitre 1" / "Chapter 1" sur chaque page du
       chapitre 1 produit sinon des dizaines de faux chapitres identiques.
    """
    plages_sommaire = _plages_sommaire(texte)

    chapitres = []
    for m in _PATTERN_CHAPITRE.finditer(texte):
        if any(debut <= m.start() < fin for debut, fin in plages_sommaire):
            continue  # entrée de sommaire / table des matières

        numero_texte = m.group(1)
        numero_normalise = _normaliser_numero(numero_texte)

        if (chapitres
                and numero_normalise is not None
                and numero_normalise == chapitres[-1].numero_normalise):
            continue  # répétition (en-tête/pied de page) du même chapitre

        chapitres.append(Chapitre(
            numero_texte=numero_texte,
            numero_normalise=numero_normalise,
            position=m.start(),
            titre_ligne=m.group(0).strip()[:120],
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
    """Point d'entrée unique. Lance toutes les détections déterministes sur
    l'INTÉGRALITÉ du document (couverture complète, pas juste début+fin
    comme dans l'ancienne version) — un chapitre mal numéroté au milieu du
    rapport est maintenant détectable.

    texte_page_garde_ocr (optionnel) : texte obtenu par OCR de la page de
    garde (cf. utils.pdf_reader.ocr_page_image), utilisé UNIQUEMENT pour
    enrichir la détection d'institution — un logo d'établissement (ex:
    "FSEGSFAX") est souvent une image sans texte sélectionnable, donc
    invisible à detecter_institution() sur le texte natif seul."""

    texte_debut = texte_complet[:TAILLE_PAGE_GARDE]
    texte_debut_institution = (
        f"{texte_debut}\n{texte_page_garde_ocr}" if texte_page_garde_ocr else texte_debut
    )

    chapitres = detecter_chapitres(texte_complet)
    numerotation_ok, anomalies = verifier_numerotation(chapitres)

    return DetectionStructure(
        page_garde=detecter_page_garde(texte_debut),
        sommaire=bool(_PATTERN_SOMMAIRE.search(texte_complet[:TAILLE_AVANT_PROPOS])),
        remerciements=bool(_PATTERN_REMERCIEMENTS.search(texte_complet[:TAILLE_AVANT_PROPOS])),
        resume_abstract=(
            bool(_PATTERN_RESUME.search(texte_complet[:TAILLE_AVANT_PROPOS]))
            or bool(_PATTERN_RESUME.search(texte_complet[-TAILLE_FIN:]))
        ),
        introduction=bool(_PATTERN_INTRODUCTION.search(texte_complet)),
        conclusion_generale=bool(_PATTERN_CONCLUSION.search(texte_complet[-TAILLE_FIN:])),
        chapitres=chapitres,
        numerotation_coherente=numerotation_ok,
        anomalies_numerotation=anomalies,
        institution_detectee=detecter_institution(texte_debut_institution),
    )


def extraire_transitions(texte_complet: str, chapitres: list, fenetre: int = 400) -> list:
    """Extrait, pour chaque frontière chapitre_i → chapitre_i+1, un court
    passage (fin du chapitre précédent + début du suivant). C'est TOUT ce
    que le LLM reçoit pour juger la cohérence des transitions — pas le
    document entier — ce qui garde le coût du LLM bas tout en couvrant
    toutes les frontières de chapitres du rapport."""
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