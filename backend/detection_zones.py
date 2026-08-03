"""
detection_zones.py
────────────────────
Localise, PAGE PAR PAGE, les frontières des grandes zones d'un rapport
PFE (dédicace, remerciements, résumé/abstract, sommaire + ses pages de
listes annexes, introduction, bibliographie, annexes).

VERSION 2 — CORRECTIF MAJEUR : détection des pages de LISTAGE.
Le sommaire d'un rapport PFE ne tient presque jamais sur une seule
page — il s'étend souvent sur plusieurs pages (table des matières,
table des figures, liste des tableaux, liste des abréviations...).
Problème observé sur un vrai rapport : dans ces pages, PyMuPDF extrait
souvent une entrée de sommaire comme "2.1\nIntroduction\n. . . .\n27"
— le mot "Introduction" (ou "Conclusion") se retrouve alors SEUL sur sa
propre ligne, sans les pointillés qui le suivent (ils sont sur la ligne
suivante). Un simple filtre "la ligne se termine par des pointillés +
un numéro" est donc insuffisant : ce genre d'entrée de sommaire est
indiscernable d'un vrai titre isolé, ligne par ligne.

La solution robuste : caractériser la PAGE entière plutôt que la seule
ligne. Une page de listage (sommaire, table des figures, liste des
tableaux, liste des abréviations) est dominée par des lignes courtes,
des codes de sous-section ("1.1", "2.3.1"...), des pointillés, ou des
numéros seuls — très différent d'une page de prose réelle. Toute
détection d'Introduction/Conclusion sur une page classée "listage" est
donc rejetée, peu importe ce que dit le pattern seul.

VERSION 3 — CORRECTIFS RÉSUMÉ / LISTE D'ABRÉVIATIONS + BORNES DE FIN
DES ZONES MULTI-PAGES :
  - _PATTERN_RESUME exigeait un ":" juste après "Résumé"/"Abstract" —
    un gabarit où ce titre est SEUL sur sa ligne (sans ":", le texte du
    résumé commençant à la ligne suivante) n'était donc jamais détecté.
    Un repli sans ":" est ajouté, protégé par les MÊMES filtres
    anti-faux-positif que les autres titres de cette zone (page non-
    listage, titre isolé — pas juste une mention en prose).
  - _PATTERN_LISTE_ABREVIATIONS ne reconnaissait pas la formulation très
    courante "Liste des sigles et acronymes" (ni ses variantes proches)
    — élargi.
  - NOUVEAU : calculer_bornes_zones() calcule, pour CHAQUE zone
    détectée, sa borne de FIN (la page juste avant le début de la zone
    suivante réellement trouvée, dans l'ordre où les zones apparaissent
    dans le document) — indispensable pour les zones qui s'étendent sur
    PLUSIEURS PAGES (sommaire, bibliographie + webographie...) : sans
    ça, on ne connaît que la page de DÉBUT de chacune, pas l'étendue
    complète à transmettre telle quelle à un agent (ex: envoyer TOUTES
    les pages de bibliographie/webographie d'un coup à l'agent
    bibliographie, sans qu'il ait besoin de les redétecter lui-même par
    une autre méthode).
"""
import re

# ── Motifs de titres de section ────────────────────────────────────

_PATTERN_SOMMAIRE = re.compile(
    r"^\s*(sommaire|table\s+des\s+mati[èe]res|table\s+of\s+contents|contents)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_DEDICACE = re.compile(
    r"^\s*(d[ée]dicaces?|dedications?)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_REMERCIEMENTS = re.compile(
    r"^\s*(remerciements?|acknowledge?ments?)\s*$",
    re.IGNORECASE | re.MULTILINE
)
# "Résumé : <texte...>" est presque toujours sur UNE SEULE ligne dans ce
# genre de gabarit (pas de retour à la ligne après le titre) — on
# n'exige donc pas que la ligne s'arrête juste après le mot. Le ":" est
# requis pour éviter de matcher une mention en prose ailleurs dans le
# document (ex: "en résumé, nous avons vu que...").
_PATTERN_RESUME = re.compile(
    r"^\s*(r[ée]sum[ée]|abstract)\s*:", re.IGNORECASE | re.MULTILINE
)
# CORRECTIF : repli si le titre "Résumé"/"Abstract" est SEUL sur sa
# ligne, sans ":" (gabarit où le texte du résumé commence à la ligne
# suivante plutôt que juste après le titre — cas réel observé : le ":"
# strict de _PATTERN_RESUME ne matchait alors jamais, "resume_abstract"
# restait signalé "non détecté" malgré une vraie section Résumé
# présente). N'est utilisé QUE si _PATTERN_RESUME n'a rien donné, et
# passe par les MÊMES filtres anti-faux-positif (page non-listage,
# titre isolé via _page_a_titre_isole) que tous les autres titres de
# cette zone — pas de perte de fiabilité, juste un repli supplémentaire.
_PATTERN_RESUME_SANS_DEUX_POINTS = re.compile(
    r"^\s*(r[ée]sum[ée]|abstract)\s*$", re.IGNORECASE | re.MULTILINE
)
_PATTERN_TABLE_FIGURES = re.compile(
    r"^\s*(table\s+des\s+figures|liste\s+des\s+figures|list\s+of\s+figures)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_LISTE_TABLEAUX = re.compile(
    r"^\s*(liste\s+des\s+tableaux|list\s+of\s+tables)\s*$",
    re.IGNORECASE | re.MULTILINE
)
# CORRECTIF : ajout de "liste des sigles (et acronymes)" et variantes
# proches — formulation très courante dans les rapports PFE tunisiens,
# absente de l'ancienne version du pattern (qui ne reconnaissait que
# "liste des abréviations"/"nomenclature"/"glossaire"), ce qui faisait
# manquer la section même quand elle était bien présente et clairement
# titrée dans le document.
_PATTERN_LISTE_ABREVIATIONS = re.compile(
    r"^\s*(liste\s+des\s+abr[ée]viations|liste\s+des\s+sigles(\s+et\s+acronymes)?|"
    r"liste\s+des\s+acronymes|table\s+des\s+sigles|"
    r"list\s+of\s+abbreviations|list\s+of\s+acronyms|"
    r"nomenclature|glossaire|glossary)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_INTRODUCTION = re.compile(
    r"^\s*(?:introduction(?:\s+g[ée]n[ée]rale)?|general\s+introduction\b.*|"
    r"chapitre\s+1\b.*|chapter\s+1\b.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)
# CORRECTIF : recherche en DEUX TEMPS plutôt qu'un seul pattern.
# L'ancien pattern exigeait que la ligne soit EXACTEMENT "Conclusion" ou
# "Conclusion générale" (ancré par $, aucun mot de plus toléré) — un
# titre réel comme "Conclusion Générale et Perspectives" (très courant)
# ne matchait donc JAMAIS. Résultat observé : la recherche en partant de
# la fin retombait alors sur la dernière "Conclusion" trouvée avant la
# bibliographie, qui peut très bien être la conclusion LOCALE d'un
# chapitre (ex: "5.6 Conclusion" à la fin du chapitre 5) plutôt que la
# vraie conclusion générale du rapport — d'où une page détectée fausse.
#
# STRICT (cherché en premier) : exige "générale"/"general" — signal
# beaucoup plus fiable, sans ambiguïté avec une conclusion de chapitre.
# Le ".*" final tolère un texte supplémentaire ("et Perspectives", "et
# Recommandations"...) sur la même ligne.
_PATTERN_CONCLUSION_GENERALE_STRICT = re.compile(
    r"^\s*(conclusion\s+g[ée]n[ée]rale\b.*|general\s+conclusion\b.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)
# LARGE (repli, utilisé SEULEMENT si le strict n'a rien donné) : accepte
# une simple "Conclusion" isolée — moins précis (peut matcher une
# conclusion de chapitre), mais préférable à "non détectée" quand le
# rapport n'a vraiment pas de "Conclusion générale" explicite.
_PATTERN_CONCLUSION_GENERALE_LARGE = re.compile(
    r"^\s*(conclusion\b.*)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_BIBLIOGRAPHIE = re.compile(
    r"^\s*(bibliographie|bibliography|webographie|webography|sitographie|"
    r"r[ée]f[ée]rences?|works?\s+cited|references)\s*$",
    re.IGNORECASE | re.MULTILINE
)
_PATTERN_ANNEXES = re.compile(
    r"^\s*(annexes?|appendix|appendices)\s*$",
    re.IGNORECASE | re.MULTILINE
)

# ── Détection d'une page de LISTAGE (sommaire, table des figures,
# liste des tableaux, liste des abréviations...) ────────────────────
# Ces pages sont dominées par des lignes courtes : pointillés de suite,
# codes de sous-section ("1.1", "2.3.1"), numéros de page seuls, ou
# fragments de titre coupés par la mise en page PDF.
_MOTIF_LIGNE_DOTLEADER = re.compile(r'\.{3,}\s*\d*\s*$')
_MOTIF_LIGNE_CODE_SECTION = re.compile(r'^\d+(\.\d+){0,3}\.?$')
_MOTIF_LIGNE_NOMBRE_SEUL = re.compile(r'^\d{1,4}$')

SEUIL_RATIO_LISTAGE = 0.35  # au-delà, la page est considérée comme du listage


def _est_page_listage(texte_page: str) -> bool:
    """
    Vrai si cette page ressemble à une page de LISTE (sommaire, table
    des figures, liste des tableaux/abréviations) plutôt qu'à une page
    de prose réelle — utilisé pour rejeter les faux positifs
    "Introduction"/"Conclusion" trouvés au milieu d'une table des
    matières qui continue sur plusieurs pages (voir docstring du
    module pour le cas réel observé).
    """
    lignes = [l.strip() for l in texte_page.split("\n") if l.strip()]
    if not lignes:
        return False

    score_listage = 0.0
    for ligne in lignes:
        if _MOTIF_LIGNE_DOTLEADER.search(ligne):
            score_listage += 1
        elif _MOTIF_LIGNE_CODE_SECTION.match(ligne):
            score_listage += 1
        elif _MOTIF_LIGNE_NOMBRE_SEUL.match(ligne):
            score_listage += 1
        elif len(ligne) < 25 and len(ligne.split()) <= 3:
            score_listage += 0.5  # fragment de titre court, coupé par la mise en page

    return (score_listage / len(lignes)) > SEUIL_RATIO_LISTAGE


# Une ligne de SOMMAIRE classique a des pointillés + un numéro sur la
# MÊME ligne — filtre complémentaire pour les cas simples (gardé pour
# les rapports où l'extraction ne coupe pas la ligne en deux).
_MOTIF_LIGNE_SOMMAIRE = re.compile(r'\.{3,}\s*\d+\s*$')


def _page_a_titre_isole(texte_page: str, pattern: re.Pattern) -> bool:
    """Vrai si `pattern` matche une ligne de cette page qui n'est pas
    une entrée de sommaire pointillée classique (filtre simple, en
    complément du filtre par page — voir _est_page_listage)."""
    for m in pattern.finditer(texte_page):
        ligne_debut = texte_page.rfind("\n", 0, m.start()) + 1
        ligne_fin = texte_page.find("\n", m.end())
        if ligne_fin == -1:
            ligne_fin = len(texte_page)
        ligne = texte_page[ligne_debut:ligne_fin]
        if _MOTIF_LIGNE_SOMMAIRE.search(ligne):
            continue
        return True
    return False


def _chercher_premiere_page(pages: list, pattern: re.Pattern,
                             debut: int = 0, fin=None,
                             exclure_listage: bool = False):
    """Cherche la PREMIÈRE page où `pattern` matche un vrai titre isolé.
    Si exclure_listage=True, une page classée "listage" (voir
    _est_page_listage) est ignorée même si le pattern y matche — c'est
    le correctif principal pour Introduction/Conclusion, qui peuvent
    apparaître seuls sur leur ligne DANS le sommaire lui-même."""
    fin = len(pages) if fin is None else fin
    for i in range(debut, fin):
        if exclure_listage and _est_page_listage(pages[i]):
            continue
        if _page_a_titre_isole(pages[i], pattern):
            return i
    return None


def _chercher_derniere_page(pages: list, pattern: re.Pattern,
                             debut: int = 0, fin=None,
                             exclure_listage: bool = False):
    """Comme _chercher_premiere_page, mais en partant de la fin."""
    fin = len(pages) if fin is None else fin
    for i in range(fin - 1, debut - 1, -1):
        if exclure_listage and _est_page_listage(pages[i]):
            continue
        if _page_a_titre_isole(pages[i], pattern):
            return i
    return None


def localiser_zones(pages: list) -> dict:
    """
    Localise, page par page, le DÉBUT de chaque grande zone du rapport.

    Une valeur à None signifie "non détectée avec certitude" — les
    appelants doivent dégrader proprement dans ce cas, jamais planter.
    """
    nb_pages = len(pages)
    if nb_pages == 0:
        return {
            "page_garde": None, "dedicace": None, "sommaire": None,
            "remerciements": None, "resume_abstract": None,
            "table_figures": None, "liste_tableaux": None,
            "liste_abreviations": None, "introduction": None,
            "conclusion_generale": None, "bibliographie": None,
            "annexes": None, "nb_pages": 0,
        }

    zone_avant_propos_fin = min(nb_pages, 20)  # élargi (15 -> 20) : ce
    # rapport a déjà 5 pages de sommaire + listes avant l'intro (page 16)

    dedicace = _chercher_premiere_page(pages, _PATTERN_DEDICACE, 0, zone_avant_propos_fin)
    sommaire = _chercher_premiere_page(pages, _PATTERN_SOMMAIRE, 0, zone_avant_propos_fin)
    remerciements = _chercher_premiere_page(pages, _PATTERN_REMERCIEMENTS, 0, zone_avant_propos_fin)

    resume_abstract = _chercher_premiere_page(pages, _PATTERN_RESUME, 0, zone_avant_propos_fin)
    if resume_abstract is None:
        # Repli : titre "Résumé"/"Abstract" sans ":" — voir docstring de
        # _PATTERN_RESUME_SANS_DEUX_POINTS. Toujours restreint à la même
        # fenêtre d'avant-propos, jamais cherché dans tout le document.
        resume_abstract = _chercher_premiere_page(
            pages, _PATTERN_RESUME_SANS_DEUX_POINTS, 0, zone_avant_propos_fin
        )

    # CORRECTIF : certains gabarits (ex. ENIS) placent le Résumé/Abstract
    # tout à la fin du document (après la bibliographie/webographie),
    # comme fiche récapitulative multilingue, plutôt que dans l'avant-propos
    # — cas réel observé : résumé en page 83/84 sur 84, jamais détecté
    # car la recherche s'arrêtait à zone_avant_propos_fin (page 20 max).
    # Repli : recherche depuis la FIN du document, sur toute sa longueur,
    # avec le même filtre anti-listage que Introduction/Conclusion.
    if resume_abstract is None:
        resume_abstract = _chercher_derniere_page(
            pages, _PATTERN_RESUME, 0, nb_pages, exclure_listage=True
        )
    if resume_abstract is None:
        resume_abstract = _chercher_derniere_page(
            pages, _PATTERN_RESUME_SANS_DEUX_POINTS, 0, nb_pages, exclure_listage=True
        )

    # Recherchées seulement APRÈS la page du sommaire, jamais SUR cette
    # page — sur la page "Table of Contents" elle-même, l'extraction PDF
    # sépare souvent "List of Figures" de son numéro de page romain
    # ("vii") sur des lignes distinctes, ce qui les fait passer à tort
    # pour un vrai titre isolé (même piège que pour
    # "Introduction"/"Conclusion" dans le sommaire, voir plus haut).
    # On ne peut pas exclure les pages de "listage" ici comme pour
    # Introduction/Conclusion : la VRAIE page "List of Figures" est
    # elle-même une page de liste (dominée par des légendes + pointillés)
    # et serait donc exclue à tort par ce filtre.
    debut_recherche_listes = (sommaire + 1) if sommaire is not None else 0
    table_figures = _chercher_premiere_page(pages, _PATTERN_TABLE_FIGURES, debut_recherche_listes, zone_avant_propos_fin)
    liste_tableaux = _chercher_premiere_page(pages, _PATTERN_LISTE_TABLEAUX, debut_recherche_listes, zone_avant_propos_fin)
    liste_abreviations = _chercher_premiere_page(pages, _PATTERN_LISTE_ABREVIATIONS, debut_recherche_listes, zone_avant_propos_fin)

    # CORRECTIF : le résumé utilisé pour calculer le point de départ de la
    # recherche d'introduction doit rester dans l'avant-propos — un résumé
    # trouvé en repli tout à la fin du document (bloc ajouté ci-dessus,
    # cas ENIS) ne doit JAMAIS repousser debut_recherche_intro vers la fin
    # du document, sinon introduction/conclusion/bibliographie ne seraient
    # plus jamais détectées (toutes cherchées après ce point). On garde
    # donc une variable séparée, restreinte à la fenêtre d'avant-propos,
    # uniquement pour ce calcul précis — resume_abstract lui-même (utilisé
    # partout ailleurs, ex. affichage, bornes de zones) garde sa vraie
    # position, y compris en fin de document.
    resume_abstract_avant_propos = resume_abstract if (
        resume_abstract is not None and resume_abstract < zone_avant_propos_fin
    ) else None

    # Le point de départ de la recherche d'introduction n'est pas juste
    # "après le sommaire", mais après TOUTES les zones d'avant-propos
    # déjà détectées (dédicace, remerciements, résumé, table des
    # figures, liste des tableaux, liste des abréviations peuvent
    # toutes se trouver APRÈS le titre "Sommaire" lui-même, sur des
    # pages suivantes). On part du max de tout ce qui a été trouvé.
    candidats_avant_propos = [
        v for v in (dedicace, sommaire, remerciements, resume_abstract_avant_propos,
                     table_figures, liste_tableaux, liste_abreviations)
        if v is not None
    ]
    debut_recherche_intro = (max(candidats_avant_propos) + 1) if candidats_avant_propos else 0

    # ET on exclut activement toute page de listage restante (garde-fou
    # si une page de liste n'a pas de titre reconnu par les patterns
    # ci-dessus, ex: une page de continuation sans nouveau titre).
    introduction = _chercher_premiere_page(
        pages, _PATTERN_INTRODUCTION, debut_recherche_intro, nb_pages,
        exclure_listage=True,
    )

    # Bibliographie : cherchée en partant de la FIN, dans la seconde
    # moitié du document — même filtre anti-listage par prudence.
    # CORRECTIF : recherche du PREMIER match, pas du dernier — certaines
    # sections bibliographie/webographie répètent leur titre en EN-TÊTE
    # DE PAGE sur chaque page suivante (ex: "WEBOGRAPHY" en haut de
    # chaque page de la liste). Chercher depuis la fin attrapait alors
    # la DERNIÈRE page de la liste (un en-tête de continuation) au lieu
    # de la vraie page de début de la section.
    debut_recherche_biblio = max(introduction or 0, nb_pages // 2)
    bibliographie = _chercher_premiere_page(pages, _PATTERN_BIBLIOGRAPHIE, debut_recherche_biblio, nb_pages)

    # Conclusion générale : juste avant la bibliographie normalement —
    # cherchée dans la seconde moitié, avec le même filtre anti-listage
    # (le mot "Conclusion" seul sur sa ligne apparaît aussi dans CHAQUE
    # entrée de sommaire "X.6 Conclusion" du corps, même piège que
    # pour "Introduction").
    fin_recherche_conclusion = bibliographie if bibliographie is not None else nb_pages
    conclusion_generale = _chercher_derniere_page(
        pages, _PATTERN_CONCLUSION_GENERALE_STRICT,
        debut_recherche_intro, fin_recherche_conclusion,
        exclure_listage=True,
    )
    if conclusion_generale is None:
        # Repli : aucune "Conclusion générale" explicite trouvée — la
        # recherche large peut matcher une simple conclusion de
        # chapitre, mais c'est un repli assumé, préférable à "non
        # détectée" quand le rapport ne dit jamais littéralement
        # "générale"/"general" à côté du mot "Conclusion".
        conclusion_generale = _chercher_derniere_page(
            pages, _PATTERN_CONCLUSION_GENERALE_LARGE,
            debut_recherche_intro, fin_recherche_conclusion,
            exclure_listage=True,
        )

    debut_recherche_annexes = (bibliographie + 1) if bibliographie is not None else (nb_pages // 2)
    annexes = _chercher_premiere_page(pages, _PATTERN_ANNEXES, debut_recherche_annexes, nb_pages)

    resultat = {
        "page_garde": 0,
        "dedicace": dedicace,
        "sommaire": sommaire,
        "remerciements": remerciements,
        "resume_abstract": resume_abstract,
        "table_figures": table_figures,
        "liste_tableaux": liste_tableaux,
        "liste_abreviations": liste_abreviations,
        "introduction": introduction,
        "conclusion_generale": conclusion_generale,
        "bibliographie": bibliographie,
        "annexes": annexes,
        "nb_pages": nb_pages,
    }

    _afficher_diagnostic(resultat)
    return resultat

def calculer_bornes_zones(zones: dict) -> dict:
    """
    À partir des pages de DÉBUT de chaque zone (voir localiser_zones),
    calcule pour chacune sa borne de FIN (incluse) — la page juste avant
    le début de la zone SUIVANTE, dans l'ORDRE RÉEL où les zones ont été
    trouvées dans CE document précis (pas un ordre supposé à l'avance en
    dur dans le code) — ou la dernière page du document pour la zone la
    plus tardive détectée.

    Indispensable pour les zones qui s'étendent sur PLUSIEURS PAGES
    (sommaire, bibliographie + webographie, listes...) : localiser_zones
    ne donne que le point de départ ; calculer_bornes_zones() donne
    l'étendue complète, ce qui permet par exemple d'extraire TOUTES les
    pages de bibliographie/webographie d'un coup (via texte_zone) pour
    les transmettre telles quelles à l'agent bibliographie, sans que cet
    agent ait besoin de les redétecter lui-même par une autre méthode.

    Retourne un dict {nom_zone: (debut, fin_incluse)} — ne contient QUE
    les zones effectivement détectées (celles à None dans `zones` sont
    absentes du résultat). La clé "nb_pages" de `zones` est ignorée.
    """
    nb_pages = zones.get("nb_pages") or 0

    zones_trouvees = [
        (nom, page) for nom, page in zones.items()
        if nom != "nb_pages" and page is not None
    ]
    zones_triees = sorted(zones_trouvees, key=lambda paire: paire[1])

    bornes = {}
    for i, (nom, debut) in enumerate(zones_triees):
        if i + 1 < len(zones_triees):
            fin = zones_triees[i + 1][1] - 1
        else:
            fin = nb_pages - 1
        bornes[nom] = (debut, max(debut, fin))

    return bornes


def _afficher_diagnostic(zones: dict) -> None:
    """
    Affiche, pour CHAQUE zone détectée, sa PLAGE COMPLÈTE de pages
    (début -> fin, nombre de pages) — pas seulement sa page de départ.
    Appelle calculer_bornes_zones() en interne, pour que la plage de
    chaque zone soit visible immédiatement à chaque appel de
    localiser_zones(), sans avoir besoin d'un appel séparé — ex: pour
    la bibliographie/webographie, on voit directement "page 75 → page
    77 (3 pages)" plutôt qu'une seule page de départ.
    """
    bornes = calculer_bornes_zones(zones)
    print("   📍 Zones détectées (plages de pages, 1 = première page) :")
    for cle in ("page_garde", "dedicace", "sommaire", "remerciements",
                "resume_abstract", "table_figures", "liste_tableaux",
                "liste_abreviations", "introduction", "conclusion_generale",
                "bibliographie", "annexes"):
        if cle in bornes:
            debut, fin = bornes[cle]
            nb = fin - debut + 1
            multi = " (multi-pages)" if nb > 1 else ""
            print(f"      ✅ {cle:<20} : page {debut + 1} → page {fin + 1}  ({nb} page(s)){multi}")
        else:
            print(f"      ❌ {cle:<20} : non détectée")


def texte_zone(pages: list, debut, fin) -> str:
    """Concatène pages[debut:fin] — debut=None -> page 0, fin=None ->
    dernière page. Retourne une chaîne vide si debut >= fin."""
    debut = debut or 0
    fin = fin if fin is not None else len(pages)
    if debut >= fin:
        return ""
    return "\n".join(pages[debut:fin])


# ── Test direct ────────────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pages

    chemin = input("Entre le chemin du rapport PDF à tester : ")
    pages = lire_pages(chemin)

    if not pages:
        print("❌ Impossible de lire ce PDF.")
    else:
        print(f"\n📄 {len(pages)} page(s) lue(s).\n")
        zones = localiser_zones(pages)
        bornes = calculer_bornes_zones(zones)

        print("\n" + "=" * 50)
        print("📐 BORNES (DÉBUT → FIN) DE CHAQUE ZONE DÉTECTÉE")
        print("   (numéros de page en base 1 ; utile pour vérifier que")
        print("    les zones étalées sur PLUSIEURS PAGES sont bien captées")
        print("    dans leur intégralité, pas seulement leur 1ère page)")
        print("=" * 50)
        for cle in ("page_garde", "dedicace", "sommaire", "remerciements",
                    "resume_abstract", "table_figures", "liste_tableaux",
                    "liste_abreviations", "introduction", "conclusion_generale",
                    "bibliographie", "annexes"):
            if cle in bornes:
                debut, fin = bornes[cle]
                nb = fin - debut + 1
                marqueur = " (multi-pages)" if nb > 1 else ""
                print(f"   ✅ {cle:<20} : page {debut + 1} → page {fin + 1}  ({nb} page(s)){marqueur}")
            else:
                print(f"   ❌ {cle:<20} : non détectée (pas de bornes)")

        print("\n" + "=" * 50)
        print("📊 APERÇU DU CONTENU DE CHAQUE ZONE (200 premiers caractères)")
        print("=" * 50)
        paires = [
            ("Dédicace", zones["dedicace"]),
            ("Sommaire", zones["sommaire"]),
            ("Remerciements", zones["remerciements"]),
            ("Résumé/Abstract", zones["resume_abstract"]),
            ("Table des figures", zones["table_figures"]),
            ("Liste des tableaux", zones["liste_tableaux"]),
            ("Liste des abréviations", zones["liste_abreviations"]),
            ("Introduction", zones["introduction"]),
            ("Conclusion générale", zones["conclusion_generale"]),
            ("Bibliographie", zones["bibliographie"]),
            ("Annexes", zones["annexes"]),
        ]
        for nom, index_page in paires:
            if index_page is None:
                print(f"\n--- {nom} : non détectée ---")
                continue
            apercu = pages[index_page][:200].replace("\n", " ")
            print(f"\n--- {nom} (page {index_page + 1}) ---\n{apercu}...")

        print("\n" + "=" * 50)
        print("📚 ZONE COMPLÈTE BIBLIOGRAPHIE + WEBOGRAPHIE (toutes pages concaténées)")
        print("   -> c'est EXACTEMENT ce qui serait transmis à agent_biblio.py")
        print("=" * 50)
        if "bibliographie" in bornes:
            debut_b, fin_b = bornes["bibliographie"]
            texte_biblio_complet = texte_zone(pages, debut_b, fin_b + 1)
            print(f"   {len(texte_biblio_complet)} caractère(s) sur "
                  f"{fin_b - debut_b + 1} page(s) (page {debut_b + 1} à {fin_b + 1}).")
        else:
            print("   Bibliographie non détectée — rien à extraire.")

        print("\n" + "=" * 50)
        print("📊 ZONE DE CONTENU (introduction → bibliographie)")
        print("=" * 50)
        zone_contenu = texte_zone(pages, zones["introduction"], zones["bibliographie"])
        print(f"   {len(zone_contenu)} caractère(s) sur {sum(len(p) for p in pages)} au total.")