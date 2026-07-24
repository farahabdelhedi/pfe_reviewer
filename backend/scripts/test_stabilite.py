"""
Vérifie que l'agent donne des résultats STABLES quand on lui soumet
PLUSIEURS FOIS le même rapport (avec temperature=0.0, on s'attend à
peu ou pas de variation). Utile pour ton rapport PFE : si le score
varie beaucoup d'un run à l'autre, c'est une limite à documenter.

À lancer depuis la racine du projet :

    python -m scripts.test_stabilite

Modifie CHEMIN_PDF et NB_RUNS ci-dessous selon tes besoins.
"""
from agents.agent_biblio import analyser_bibliographie
from utils.pdf_reader import lire_pdf

CHEMIN_PDF = "C:\\Users\\lenovo\\Desktop\\rapport2_test.pdf"  # <- adapte le chemin
NB_RUNS = 5


def tester_stabilite():
    print(f"🔁 Lancement de {NB_RUNS} analyses successives sur le même rapport...\n")

    texte = lire_pdf(CHEMIN_PDF)
    scores = []
    nb_erreurs_par_run = []

    for i in range(1, NB_RUNS + 1):
        resultat = analyser_bibliographie(texte)
        scores.append(resultat.score)
        nb_erreurs_par_run.append(resultat.nombre_erreurs)
        print(f"   Run {i}/{NB_RUNS} → score={resultat.score}/10, nb_erreurs={resultat.nombre_erreurs}")

    print(f"\n{'='*50}")
    print("📊 BILAN STABILITÉ")
    print(f"{'='*50}")
    print(f"Scores obtenus       : {scores}")
    print(f"Score min / max      : {min(scores)} / {max(scores)}")
    print(f"Écart max            : {max(scores) - min(scores)} point(s)")
    print(f"Nb erreurs par run   : {nb_erreurs_par_run}")

    if max(scores) - min(scores) == 0:
        print("✅ Résultats parfaitement stables sur ces runs.")
    elif max(scores) - min(scores) <= 1:
        print("⚠️  Légère variation (≤1 point) — probablement acceptable, à mentionner comme limite.")
    else:
        print("❌ Variation importante — l'agent n'est pas fiable de façon reproductible, à investiguer.")


if __name__ == "__main__":
    tester_stabilite()