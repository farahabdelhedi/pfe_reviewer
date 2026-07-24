"""
Diagnostic rapide : vérifie combien de texte est réellement extrait de
chaque PDF de guide institutionnel. Si un PDF renvoie très peu de texte
(quelques centaines de caractères ou moins) pour un document qui fait
plusieurs pages, c'est signe d'un problème d'extraction (PDF scanné en
image plutôt qu'en texte, mise en page complexe non supportée, etc.)
plutôt que d'un vrai contenu court.

À lancer depuis la racine du projet :
    python -m scripts.diagnostic_pdf_guides
"""
import os
import glob

from utils.pdf_reader import lire_pdf
from config import GUIDES_DIR


def diagnostiquer():
    print(f"🔍 Diagnostic des PDF dans {GUIDES_DIR}\n")

    fichiers_pdf = sorted(glob.glob(os.path.join(GUIDES_DIR, "**", "*.pdf"), recursive=True))

    if not fichiers_pdf:
        print(f"❌ Aucun PDF trouvé dans {GUIDES_DIR}")
        return

    for chemin in fichiers_pdf:
        nom = os.path.basename(chemin)
        try:
            texte = lire_pdf(chemin)
            nb_caracteres = len(texte.strip())
            nb_mots = len(texte.split())

            if nb_caracteres < 500:
                statut = "❌ SUSPECT — extraction probablement ratée"
            elif nb_caracteres < 1500:
                statut = "⚠️  Court — à vérifier manuellement"
            else:
                statut = "✅ OK"

            print(f"{statut}")
            print(f"   Fichier      : {nom}")
            print(f"   Caractères   : {nb_caracteres}")
            print(f"   Mots         : {nb_mots}")
            apercu = texte.strip()[:150].replace("\n", " ")
            print(f"   Aperçu       : {apercu}...")
            print()

        except Exception as e:
            print(f"❌ ERREUR sur {nom} : {e}\n")


if __name__ == "__main__":
    diagnostiquer()