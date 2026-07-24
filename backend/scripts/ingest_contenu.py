"""
Indexe la grille d'évaluation PFE (knowledge_base/contenu/) dans la
collection Chroma "grille_evaluation_pfe", utilisée par agent_contenu.py.

À lancer UNE FOIS (ou à chaque mise à jour des fichiers source), pas à
chaque exécution de l'agent — l'indexation est lente, la recherche est
rapide.

    python -m scripts.ingest_contenu
"""
from utils import rag
from agents.agent_contenu import COLLECTION_CONTENU

DOSSIER_CONTENU = "knowledge_base/contenu"


def main():
    print(f"📚 Indexation de '{DOSSIER_CONTENU}' dans la collection '{COLLECTION_CONTENU}'...")
    nb_chunks = rag.ingerer_dossier(COLLECTION_CONTENU, DOSSIER_CONTENU)
    print(f"\n✅ Terminé : {nb_chunks} chunk(s) indexé(s).")


if __name__ == "__main__":
    main()