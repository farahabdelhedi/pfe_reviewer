"""
Évalue la qualité du RETRIEVAL du RAG bibliographie : est-ce que
rag.rechercher() renvoie bien les bons chunks pour des questions types ?

Nécessite qu'Ollama tourne et que la collection "biblio_apa7" soit déjà
indexée (python -m scripts.ingest_biblio).

À lancer depuis la racine du projet :

    python -m scripts.eval_rag

Les mots-clés attendus ci-dessous sont tirés MOT POUR MOT du fichier
knowledge_base/biblio/norme_apa7.md. Si tu ajoutes d'autres fichiers
source (ex: apa_reference_examples.pdf), ajoute de nouveaux cas de test
avec des mots-clés que tu extrais toi-même de CES fichiers-là.
"""
from utils import rag

COLLECTION = "biblio_apa7"

CAS_DE_TEST = [
    {
        "question": "Comment citer un livre en APA 7 ?",
        "mot_cle_attendu": "Maison d'édition",
    },
    {
        "question": "Comment citer un article de revue scientifique ?",
        "mot_cle_attendu": "Nom de la revue",
    },
    {
        "question": "Faut-il mettre une date de consultation pour un site web ?",
        "mot_cle_attendu": "date de consultation",
    },
    {
        "question": "Comment citer une thèse ou un mémoire de master ?",
        "mot_cle_attendu": "Mémoire de master",
    },
    {
        "question": "Comment citer un rapport institutionnel ou d'organisation ?",
        "mot_cle_attendu": "numéro de rapport",
    },
    {
        "question": "Est-ce qu'un article Wikipedia est une source fiable pour un rapport académique ?",
        "mot_cle_attendu": "Wikipedia",
    },
    {
        "question": "Que faire si une référence est citée deux fois dans la bibliographie ?",
        "mot_cle_attendu": "doublon",
    },
    {
        "question": "Les sources statistiques doivent-elles être récentes ?",
        "mot_cle_attendu": "5 à 8 ans",
    },
]


def evaluer(k: int = 3):
    total = len(CAS_DE_TEST)
    reussites = 0

    print(f"🔍 Évaluation du RAG '{COLLECTION}' sur {total} cas de test (k={k})\n")

    for i, cas in enumerate(CAS_DE_TEST, 1):
        resultats = rag.rechercher(COLLECTION, cas["question"], k=k)
        mot_cle = cas["mot_cle_attendu"].lower()

        # Normalise les retours à la ligne/espaces multiples en un seul
        # espace avant de comparer : évite les faux négatifs quand le
        # mot-clé est coupé par un saut de ligne dans le fichier source
        # (ex: "numéro\nde rapport" doit quand même matcher "numéro de rapport").
        def _normaliser(texte: str) -> str:
            import re as _re
            return _re.sub(r'\s+', ' ', texte)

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