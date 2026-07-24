"""
Diagnostic : détecte si un rapport PFE contient des pages où très peu
de texte a été extrait par rapport à ce qu'on attendrait normalement —
signe possible de pages majoritairement composées d'images (captures
d'écran, diagrammes, schémas) dont le texte n'est pas extractible sans
OCR.

Nécessite pypdf (ou la librairie déjà utilisée par pdf_reader.py) pour
compter les pages séparément du texte global.

À lancer depuis la racine du projet :
    python -m scripts.diagnostic_pages_image
"""
from utils.pdf_reader import lire_pdf

# Seuil empirique : une page de rapport académique normale contient
# généralement 1500-3000 caractères de texte. En dessous de 500
# caractères par page en moyenne, il est probable qu'une part
# importante du contenu soit dans des images non extraites.
SEUIL_CARACTERES_PAR_PAGE = 500


def diagnostiquer(chemin_pdf: str):
    print(f"🔍 Diagnostic image/texte : {chemin_pdf}\n")

    texte = lire_pdf(chemin_pdf)
    nb_caracteres = len(texte.strip())

    try:
        from pypdf import PdfReader
        nb_pages = len(PdfReader(chemin_pdf).pages)
    except Exception as e:
        print(f"⚠️  Impossible de compter les pages avec pypdf ({e}) — installe-le avec 'pip install pypdf' pour un diagnostic complet.")
        nb_pages = None

    print(f"Caractères extraits au total : {nb_caracteres}")
    if nb_pages:
        ratio = nb_caracteres / nb_pages
        print(f"Nombre de pages             : {nb_pages}")
        print(f"Caractères par page (moyenne): {ratio:.0f}")
        if ratio < SEUIL_CARACTERES_PAR_PAGE:
            print(f"\n❌ SUSPECT : moyenne sous le seuil de {SEUIL_CARACTERES_PAR_PAGE} car./page.")
            print("   Ce rapport contient probablement des pages avec peu de texte extractible")
            print("   (schémas, captures d'écran, diagrammes) — du contenu est possiblement invisible")
            print("   pour tes agents (structure, contenu, langue).")
        else:
            print(f"\n✅ Ratio normal — pas de signe fort de pages majoritairement composées d'images.")
    else:
        print("(Comparaison par page indisponible sans pypdf)")


if __name__ == "__main__":
    chemin = input("Entre le chemin du rapport PDF à diagnostiquer : ")
    diagnostiquer(chemin)