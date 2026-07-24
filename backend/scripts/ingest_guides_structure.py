"""
ingest_guides_structure.py
────────────────────────────
Construit les collections Chroma des guides institutionnels de STRUCTURE,
via le module rag.py partagé par tous les agents (mêmes fonctions que
pour biblio/langue/contenu, juste une collection dédiée par institution).

Convention de dossiers (à adapter à ce que tu as déjà pour les autres
agents si elle diffère) :

    guides/
    ├── iset/            → collection Chroma "structure_iset"
    │   ├── reglement_pfe_iset.pdf
    │   └── canevas_rapport.md
    ├── isgis/           → collection Chroma "structure_isgis"
    │   └── guide_redaction.pdf
    └── generique/       → collection Chroma "structure_generique" (optionnel,
                            sinon l'agent retombe sur EXIGENCES_GENERIQUES
                            codé en dur dans agent_structure.py)

Chaque sous-dossier de GUIDES_DIR devient une collection "structure_<nom>".
Lance ce script à chaque fois que tu ajoutes/modifies un guide :

    python ingest_guides_structure.py
"""
import os

from config import GUIDES_DIR
from utils import rag


def construire_index():
    if not os.path.isdir(GUIDES_DIR):
        print(f"❌ Dossier introuvable : {GUIDES_DIR}")
        print("   Crée-le, avec un sous-dossier par institution (ex: guides/iset/).")
        return

    sous_dossiers = sorted(
        d for d in os.listdir(GUIDES_DIR)
        if os.path.isdir(os.path.join(GUIDES_DIR, d))
    )

    if not sous_dossiers:
        print(f"❌ Aucun sous-dossier d'institution trouvé dans {GUIDES_DIR}.")
        print("   Attendu : guides/<institution>/*.md ou *.pdf (ex: guides/iset/).")
        return

    for nom in sous_dossiers:
        chemin = os.path.join(GUIDES_DIR, nom)
        collection = f"structure_{nom.lower()}"
        print(f"\n📚 Institution '{nom}' → collection '{collection}'")
        rag.ingerer_dossier(collection, chemin)


if __name__ == "__main__":
    construire_index()