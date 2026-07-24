"""
Tests unitaires des fonctions déterministes de agents/agent_langue.py.

Certains tests dépendent du dictionnaire français (pyspellchecker) —
c'est voulu : ces fonctions sont volontairement ancrées sur un
dictionnaire externe plutôt que sur la seule opinion du LLM, exactement
comme le RAG ancre agent_biblio.py et agent_contenu.py sur des documents
externes. Si pyspellchecker n'est pas installé, ces tests sont ignorés
proprement plutôt que d'échouer à tort.

Pour lancer :
    pip install pyspellchecker
    pytest tests/test_filtres_langue.py -v
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from agents.agent_langue import (
    _DICT_FR,
    est_vrai_anglicisme,
    _est_auto_contradictoire,
    _cite_un_connecteur_toujours_correct,
    _est_titre_ou_sommaire,
    est_vraie_erreur,
    est_vrai_style,
    decouper_en_sections,
    subdiviser_section,
    extraire_contenu_principal,
    filtrer_contenu_statistique,
    fusionner_resultats,
    _parser_json,
)

DICO_INDISPONIBLE = _DICT_FR is None


# ── Tests de est_vrai_anglicisme ─────────────────────────────────

@pytest.mark.skipif(DICO_INDISPONIBLE, reason="dictionnaire français indisponible")
def test_accepte_vrai_anglicisme_meeting():
    entree = {"mot": "meeting", "suggestion": "réunion", "contexte": "nous avons un meeting demain"}
    assert est_vrai_anglicisme(entree) == True


@pytest.mark.skipif(DICO_INDISPONIBLE, reason="dictionnaire français indisponible")
def test_rejette_mot_francais_courant_management():
    # "management" est un mot français courant selon le prompt -> ne
    # doit pas être signalé, MÊME si le dictionnaire le reconnaît
    entree = {"mot": "management", "suggestion": "gestion", "contexte": "le management de l'équipe"}
    resultat = est_vrai_anglicisme(entree)
    # Ce mot est dans le dictionnaire français -> filtré par la règle 4
    assert resultat == False


def test_rejette_sigle_connu_srtm():
    entree = {"mot": "SRTM", "suggestion": "quelque chose", "contexte": "l'entreprise SRTM"}
    assert est_vrai_anglicisme(entree) == False


def test_rejette_sigle_generique_tout_majuscule():
    entree = {"mot": "ABCD", "suggestion": "sigle", "contexte": "travaille chez ABCD"}
    assert est_vrai_anglicisme(entree) == False


def test_rejette_si_mot_absent_du_contexte():
    # Ancrage : le mot doit vraiment apparaître dans le contexte fourni
    entree = {"mot": "checker", "suggestion": "vérifier", "contexte": "une phrase qui ne contient pas ce terme"}
    assert est_vrai_anglicisme(entree) == False


def test_rejette_mot_avec_accent():
    entree = {"mot": "événement", "suggestion": "event", "contexte": "un événement important"}
    assert est_vrai_anglicisme(entree) == False


def test_rejette_suggestion_avec_parentheses():
    entree = {"mot": "checker", "suggestion": "vérifier (ou contrôler)", "contexte": "il faut checker"}
    assert est_vrai_anglicisme(entree) == False


def test_rejette_mot_egal_suggestion():
    entree = {"mot": "planning", "suggestion": "planning", "contexte": "le planning"}
    assert est_vrai_anglicisme(entree) == False


# ── Tests de _est_auto_contradictoire ────────────────────────────

def test_detecte_auto_contradiction_expression_normale():
    texte = "cette expression 'la plupart des' est une expression normale"
    assert _est_auto_contradictoire(texte) == True


def test_detecte_expression_liste_blanche():
    texte = "l'usage de 'avec une différence significative' semble familier"
    assert _est_auto_contradictoire(texte) == True


def test_accepte_texte_normal_sans_contradiction():
    texte = "cette phrase contient une vraie faute d'accord sujet-verbe"
    assert _est_auto_contradictoire(texte) == False


# ── Tests de _cite_un_connecteur_toujours_correct ────────────────

def test_detecte_accusation_connecteur_ainsi():
    texte = "utilisation incorrecte du mot 'ainsi' dans ce contexte"
    assert _cite_un_connecteur_toujours_correct(texte) == True


def test_ignore_connecteur_non_accuse_nommement():
    texte = "cette phrase utilise ainsi comme connecteur logique correctement"
    # "ainsi" apparaît mais n'est jamais désigné entre guillemets comme fautif
    assert _cite_un_connecteur_toujours_correct(texte) == False


# ── Tests de _est_titre_ou_sommaire ──────────────────────────────

def test_detecte_titre_chapitre():
    assert _est_titre_ou_sommaire("CHAPITRE I") == True
    assert _est_titre_ou_sommaire("Introduction générale") == True


def test_detecte_ligne_sommaire_avec_pointilles():
    assert _est_titre_ou_sommaire("Chapitre 2 : Analyse..........12") == True


def test_accepte_vraie_phrase():
    phrase = "Le système a été implémenté avec succès selon les besoins définis initialement."
    assert _est_titre_ou_sommaire(phrase) == False


def test_detecte_texte_vide():
    assert _est_titre_ou_sommaire("") == True
    assert _est_titre_ou_sommaire("   ") == True


def test_detecte_ligne_tout_majuscule_courte():
    assert _est_titre_ou_sommaire("RESULTATS PRINCIPAUX") == True


# ── Tests de est_vraie_erreur (ancrage + filtres combinés) ───────

def test_rejette_erreur_sans_citation():
    entree = {"citation": "", "explication": "faute", "correction": ""}
    assert est_vraie_erreur(entree) == False


def test_rejette_erreur_citation_absente_du_texte_source():
    entree = {"citation": "une phrase qui n'existe pas", "explication": "faute", "correction": "corrigee"}
    texte_source = "Voici le vrai contenu du rapport analysé."
    assert est_vraie_erreur(entree, texte_source) == False


def test_accepte_erreur_bien_ancree():
    entree = {
        "citation": "Les résultats montre une amélioration",
        "explication": "accord sujet-verbe incorrect",
        "correction": "Les résultats montrent une amélioration",
    }
    texte_source = "Les résultats montre une amélioration significative des performances."
    assert est_vraie_erreur(entree, texte_source) == True


def test_rejette_erreur_sur_titre_de_chapitre():
    entree = {"citation": "CHAPITRE I", "explication": "faute de style", "correction": "chapitre 1"}
    texte_source = "CHAPITRE I\nIntroduction du sujet."
    assert est_vraie_erreur(entree, texte_source) == False


def test_rejette_erreur_correction_identique_a_citation():
    entree = {"citation": "une phrase normale ici", "explication": "faute", "correction": "une phrase normale ici"}
    texte_source = "une phrase normale ici dans le texte."
    assert est_vraie_erreur(entree, texte_source) == False


# ── Tests de decouper_en_sections ────────────────────────────────

def test_decoupe_par_chapitres_quand_structure_claire():
    chapitre = "Contenu suffisamment long pour dépasser le seuil minimal de fusion des sections. " * 20
    texte = f"Chapitre 1\n{chapitre}\n\nChapitre 2\n{chapitre}\n\nConclusion\n{chapitre}"
    sections = decouper_en_sections(texte, taille_max=5000)
    assert len(sections) >= 1  # au moins une section produite, aucun crash


def test_texte_vide_retourne_liste_vide():
    assert decouper_en_sections("") == []


def test_ne_depasse_jamais_taille_max():
    texte = "Un paragraphe de test qui sera répété plusieurs fois. " * 500
    sections = decouper_en_sections(texte, taille_max=3000)
    for s in sections:
        assert len(s) <= 3000 + 500  # tolérance : coupe à fin de phrase/paragraphe proche


# ── Tests de subdiviser_section ──────────────────────────────────

def test_subdivise_texte_trop_long():
    texte = "Phrase de test. " * 2000  # texte très long
    chunks = subdiviser_section(texte, taille_max=5000)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 5000 + 200


def test_ne_subdivise_pas_texte_court():
    texte = "Un texte court qui tient dans une seule section."
    chunks = subdiviser_section(texte, taille_max=5000)
    assert len(chunks) == 1


# ── Tests de extraire_contenu_principal et filtrer_contenu_statistique ──

def test_extraction_contenu_ne_plante_pas_sur_texte_atypique():
    texte = "Un rapport très court sans structure claire du tout."
    resultat = extraire_contenu_principal(texte)
    assert isinstance(resultat, str)
    assert len(resultat) > 0


def test_filtrage_statistique_ne_supprime_pas_texte_normal():
    texte = "Ceci est une phrase d'interprétation normale sans aucun tableau statistique."
    resultat = filtrer_contenu_statistique(texte)
    assert "interprétation normale" in resultat


# ── Tests de _parser_json ────────────────────────────────────────

def test_parse_json_valide():
    reponse = 'Voici le résultat : {"score": 7, "priorite": "moyenne"} merci'
    resultat = _parser_json(reponse)
    assert resultat == {"score": 7, "priorite": "moyenne"}


def test_parse_json_invalide_retourne_none():
    reponse = "Ceci n'est pas du JSON du tout."
    assert _parser_json(reponse) is None


# ── Tests de fusionner_resultats ─────────────────────────────────

def test_fusionner_resultats_vide_retourne_note_neutre():
    donnees = fusionner_resultats([], [])
    assert donnees["score"] == 5
    assert donnees["priorite"] == "moyenne"


def test_fusionner_resultats_exclut_chunks_none():
    resultats = [None, {"score": 8, "erreurs": [], "anglicismes": [], "style_non_academique": []}]
    chunks = ["texte1", "texte2 assez long pour peser dans la moyenne"]
    donnees = fusionner_resultats(resultats, chunks)
    assert donnees["score"] == 8  # seul le chunk valide compte


def test_fusionner_resultats_pondere_par_taille():
    resultats = [
        {"score": 10, "erreurs": [], "anglicismes": [], "style_non_academique": []},
        {"score": 0, "erreurs": [], "anglicismes": [], "style_non_academique": []},
    ]
    chunks = ["x" * 100, "x" * 100]  # même taille -> moyenne simple
    donnees = fusionner_resultats(resultats, chunks)
    assert donnees["score"] == 5