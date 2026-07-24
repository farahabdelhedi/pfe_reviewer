"""
Évalue la qualité du RETRIEVAL du RAG "grille_evaluation_pfe" (utilisé
par agent_contenu.py) : est-ce que rag.rechercher() renvoie bien les
bons critères pour des questions types ?

Nécessite qu'Ollama tourne et que la collection soit déjà indexée :

    python -m scripts.ingest_contenu

À lancer depuis la racine du projet :

    python -m scripts.eval_rag_contenu

Les mots-clés attendus ci-dessous sont tirés MOT POUR MOT du fichier
knowledge_base/contenu/grille_evaluation_pfe.md (version sourcée sur
des guides officiels ISGIS Sfax / ISET Jendouba). Si tu modifies ou
enrichis ce fichier, ajoute de nouveaux cas de test avec des mots-clés
que tu extrais toi-même du texte mis à jour.
"""
from utils import rag
from agents.agent_contenu import COLLECTION_CONTENU

CAS_DE_TEST = [
    {
        "question": "La conclusion doit-elle répondre à la problématique posée en introduction ?",
        "mot_cle_attendu": "réponses aux problèmes posés",
    },
    {
        "question": "Comment structurer l'introduction d'un rapport PFE ?",
        "mot_cle_attendu": "mise en situation",
    },
    {
        "question": "Est-ce que la présentation de l'entreprise peut être élogieuse ou promotionnelle ?",
        "mot_cle_attendu": "vanter",
    },
    {
        "question": "Faut-il comparer sa solution aux travaux ou solutions existantes ?",
        "mot_cle_attendu": "étude de l'existant",
    },
    {
        "question": "Wikipedia est-il une source acceptable dans un rapport PFE ?",
        "mot_cle_attendu": "Wikipedia",
    },
    {
        "question": "Que se passe-t-il si un chapitre ne suit aucune structure logique cohérente ?",
        "mot_cle_attendu": "structure équivalente",
    },
]


def evaluer(k: int = 3):
    total = len(CAS_DE_TEST)
    reussites = 0

    print(f"🔍 Évaluation du RAG '{COLLECTION_CONTENU}' sur {total} cas de test (k={k})\n")

    for i, cas in enumerate(CAS_DE_TEST, 1):
        resultats = rag.rechercher(COLLECTION_CONTENU, cas["question"], k=k)
        mot_cle = cas["mot_cle_attendu"].lower()

        # Normalise les espaces/retours à la ligne pour éviter les faux
        # négatifs dus à un mot-clé coupé par un saut de ligne dans le
        # fichier source (même correction que pour eval_rag.py biblio).
        def _normaliser(texte: str) -> str:
            import re
            return re.sub(r'\s+', ' ', texte)

        trouve = any(mot_cle in _normaliser(r.lower()) for r in resultats)
        statut = "✅" if trouve else "❌"
        if trouve:
            reussites += 1

        print(f"{statut} [{i}/{total}] {cas['question']}")
        if not trouve:
            print(f"    ⚠️  Mot-clé '{cas['mot_cle_attendu']}' absent des {len(resultats)} chunks renvoyés.")
            for j, r in enumerate(resultats, 1):
                apercu = r[:100].replace("\n", " ")
                print(f"       chunk {j} (aperçu) : {apercu}...")
        print()

    precision = (reussites / total) * 100 if total else 0
    print("=" * 50)
    print(f"📊 Score global : {reussites}/{total} ({precision:.0f}%)")
    print("=" * 50)


if __name__ == "__main__":
    evaluer()