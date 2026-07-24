"""
Tests unitaires des filtres déterministes de agents/agent_biblio.py.

Ces tests ne lancent NI Ollama NI le RAG : ils testent uniquement des
fonctions Python pures qui prennent du texte en entrée et renvoient
True/False. Ils s'exécutent en une fraction de seconde.

Pour lancer TOUS les tests de ce fichier, depuis la racine du projet
(là où se trouve config.py) :

    pytest tests/test_filtres_biblio.py -v

Le -v ("verbose") affiche le nom de chaque test et s'il a réussi (PASSED)
ou échoué (FAILED), plutôt qu'un simple résumé global.
"""
import sys
import os

# Permet d'importer agents.agent_biblio même si pytest est lancé
# depuis un autre dossier que la racine du projet.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.agent_biblio import (
    _est_auto_contradictoire_biblio,
    _est_reproche_fantome,
    _est_auteur_classique_signale_a_tort,
    _poids_erreur,
    _recalculer_score_et_resume,
)


# ── Tests de _est_auto_contradictoire_biblio ────────────────────

def test_rejette_aucune_annee_alors_quil_y_en_a_une():
    erreur = "Cette référence n'a aucune année : Dupont, J. (2020). Titre du livre."
    assert _est_auto_contradictoire_biblio(erreur) == True


def test_accepte_aucune_annee_quand_vraiment_absente():
    erreur = "Cette référence n'a aucune année : Dupont, J. Titre du livre."
    assert _est_auto_contradictoire_biblio(erreur) == False


def test_rejette_classification_avec_point_dinterrogation():
    erreur = "Source douteuse (Wikipedia ?) à vérifier."
    assert _est_auto_contradictoire_biblio(erreur) == True


# ── Tests de _est_reproche_fantome ───────────────────────────────

def test_rejette_reproche_format_sans_defaut_precis():
    texte_source = "Dupont, J. (2020). Mon livre. Journal des Sciences, vol. 3, pp. 12-20."
    erreur = "Format incohérent (Dupont, J. (2020). Mon livre. Journal des Sciences, vol. 3, pp. 12-20.)"
    assert _est_reproche_fantome(erreur, texte_source) == True


def test_garde_reproche_format_avec_defaut_precis():
    texte_source = "Dupont, J. Mon livre sans année."
    erreur = "Format incohérent : sans année (Dupont, J. Mon livre sans année.)"
    assert _est_reproche_fantome(erreur, texte_source) == False


# ── Tests de _est_auteur_classique_signale_a_tort ────────────────

def test_rejette_parasuraman_signale_non_recent():
    erreur = "Les références ne sont pas toutes récentes : Parasuraman, A. (1985)."
    assert _est_auteur_classique_signale_a_tort(erreur) == True


def test_garde_auteur_non_classique_signale_non_recent():
    erreur = "Les références ne sont pas toutes récentes : Dupont, J. (1990)."
    assert _est_auteur_classique_signale_a_tort(erreur) == False


def test_ignore_auteur_classique_hors_contexte_recence():
    # Parasuraman est cité mais l'erreur ne parle PAS de récence
    # (ex: doublon) -> le filtre ne doit pas s'appliquer ici.
    erreur = "Doublon détecté : Parasuraman, A. (1985) apparaît deux fois."
    assert _est_auteur_classique_signale_a_tort(erreur) == False


# ── Tests de _poids_erreur ────────────────────────────────────────

def test_poids_erreur_fiabilite():
    assert _poids_erreur("Les sources ne sont pas fiables (Wikipedia).") == 2.5


def test_poids_erreur_format():
    assert _poids_erreur("Format incohérent pour cette référence.") == 1.5


def test_poids_erreur_categorie_inconnue():
    assert _poids_erreur("Un problème totalement différent.") == 1.0


# ── Tests de _recalculer_score_et_resume ─────────────────────────

def test_score_sans_erreur_est_dix():
    score, priorite, resume = _recalculer_score_et_resume([])
    assert score == 10
    assert priorite == "basse"


def test_score_diminue_avec_erreur_grave():
    erreurs = ["Les sources ne sont pas fiables (Wikipedia)."]  # poids 2.5
    score, priorite, resume = _recalculer_score_et_resume(erreurs)
    assert score == 8  # 10 - 2.5 = 7.5 -> arrondi à 8
    assert priorite == "basse"


def test_score_ne_descend_jamais_sous_zero():
    erreurs = ["fiable"] * 10  # beaucoup de pénalités cumulées
    score, priorite, resume = _recalculer_score_et_resume(erreurs)
    assert score == 0
    assert priorite == "haute"