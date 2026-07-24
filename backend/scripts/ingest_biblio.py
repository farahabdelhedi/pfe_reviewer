"""
Script d'indexation de la base de connaissances "bibliographie".

À lancer une seule fois, puis à chaque mise à jour des documents dans
knowledge_base/biblio/ :

    python -m scripts.ingest_biblio

Nécessite qu'Ollama tourne localement avec le modèle d'embeddings
défini dans config.py (EMBEDDING_MODEL) déjà téléchargé, par exemple :

    ollama pull nomic-embed-text
"""
from utils import rag

DOSSIER_SOURCE = "knowledge_base/biblio"
COLLECTION = "biblio_apa7"


if __name__ == "__main__":
    print(f"🔍 Indexation de '{DOSSIER_SOURCE}' → collection '{COLLECTION}'...")
    nb_chunks = rag.ingerer_dossier(COLLECTION, DOSSIER_SOURCE)

    if nb_chunks > 0:
        print(f"🎯 Terminé : {nb_chunks} chunks indexés avec succès.")
    else:
        print("⚠️  Aucun chunk indexé — vérifie le chemin du dossier et son contenu.")