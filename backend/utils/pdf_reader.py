import os
import io
import pymupdf
import pytesseract
from PIL import Image

# Indique à pytesseract où se trouve l'exécutable Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def lire_pdf(chemin_pdf: str) -> str:
    """
    Lit un fichier PDF et retourne tout son texte.
    chemin_pdf : le chemin vers le fichier PDF sur ton PC
    """
    texte_complet = ""

    # Ouvrir le PDF
    document = pymupdf.open(chemin_pdf)

    # Parcourir chaque page et extraire le texte
    for numero_page in range(len(document)):
        page = document[numero_page]
        texte_complet += page.get_text()

    document.close()

    return texte_complet


def ocr_page_image(chemin_pdf: str, numero_page: int = 0, dpi: int = 300) -> str:
    """
    Effectue une OCR sur UNE page d'un PDF, rasterisée en image, pour
    récupérer du texte que pymupdf.get_text() ne peut PAS extraire — le cas
    typique étant un logo d'institution sur la page de garde (le nom de la
    faculté n'est alors présent que sous forme d'image, pas de texte
    sélectionnable).

    À utiliser en repli ciblé (une seule page, pas tout le document — l'OCR
    est lent), quand la détection déterministe sur le texte natif échoue.

    Retourne une chaîne vide en cas de problème (dépendance manquante, page
    hors limites, erreur quelconque) — dégradation propre : l'appelant doit
    pouvoir continuer à fonctionner sans institution détectée, comme avant
    l'ajout de l'OCR.
    """
    try:
        from PIL import Image

    except ImportError as e:
        print(
            f"   ⚠️ OCR indisponible (dépendance manquante : {e}). "
            f"Installe : pip install pytesseract pillow, "
            f"et le moteur Tesseract-OCR sur le système "
            f"(https://github.com/tesseract-ocr/tesseract)."
        )
        return ""

    try:
        document = pymupdf.open(chemin_pdf)

        if numero_page < 0 or numero_page >= len(document):
            document.close()
            return ""

        page = document[numero_page]

        # Zoom : 300 DPI donne une image assez nette pour l'OCR
        matrice_zoom = pymupdf.Matrix(dpi / 72, dpi / 72)

        pixmap = page.get_pixmap(matrix=matrice_zoom)

        image = Image.open(io.BytesIO(pixmap.tobytes("png")))

        document.close()

        # OCR en français + anglais
        return pytesseract.image_to_string(
            image,
            lang="fra+eng"
        )

    except Exception as e:
        print(f"   ⚠️ Erreur OCR (page {numero_page}) : {e}")
        return ""


# Test rapide
if __name__ == "__main__":
    # Remplace ce chemin par un vrai PDF sur ton PC
    chemin = input("Entre le chemin d'un PDF à tester : ")

    texte = lire_pdf(chemin)

    print("\n✅ PDF lu avec succès !")
    print(f"📄 Nombre de caractères extraits : {len(texte)}")

    print("\n--- Aperçu des 500 premiers caractères ---")
    print(texte[:500])

    print("\n--- OCR de la première page ---")
    texte_ocr = ocr_page_image(chemin)
    print(texte_ocr)