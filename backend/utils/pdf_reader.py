import os
import io
import pymupdf
import pytesseract
from PIL import Image

# Indique à pytesseract où se trouve l'exécutable Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Seuil en dessous duquel le texte extrait nativement est considéré comme
# "quasi vide" -> on bascule sur l'OCR complet plutôt que de renvoyer un
# texte inexploitable. 200 caractères est largement en dessous de ce que
# produit N'IMPORTE QUEL rapport PFE réel même sur une seule page (page de
# garde comprise), donc ne se déclenche jamais à tort sur un PDF texte
# normal — seulement sur un PDF réellement scanné / image pure.
SEUIL_CARACTERES_MIN_TEXTE_NATIF = 200


def lire_pdf(chemin_pdf: str) -> str:
    """
    Lit un fichier PDF et retourne tout son texte.
    chemin_pdf : le chemin vers le fichier PDF sur ton PC

    Repli automatique sur l'OCR de TOUT le document si l'extraction
    native ne renvoie presque rien : certains rapports sont scannés ou
    "imprimés en PDF" sans aucune couche de texte sélectionnable — dans
    ce cas pymupdf.get_text() renvoie une chaîne vide sur CHAQUE page
    (confirmé sur un cas réel : 83 pages sur 83 étaient un bloc image
    unique, aucune police, aucun texte natif), et TOUT le pipeline en
    aval (détection de structure par regex, agents biblio/langue/
    contenu) se retrouve à travailler sur un texte vide sans que rien
    ne le signale clairement. Mieux vaut une OCR lente qu'un rapport
    analysé "à vide".

    Dégradation propre : si l'OCR échoue ou n'est pas disponible
    (dépendance manquante), on retourne quand même le texte natif
    (même vide) plutôt que de faire planter l'appelant — c'est déjà le
    comportement historique attendu par server.py (qui rejette alors
    l'upload avec un message clair si le texte est toujours vide).
    """
    texte_complet = ""

    document = pymupdf.open(chemin_pdf)
    nb_pages = len(document)

    for numero_page in range(nb_pages):
        page = document[numero_page]
        texte_complet += page.get_text()

    document.close()

    if len(texte_complet.strip()) >= SEUIL_CARACTERES_MIN_TEXTE_NATIF:
        return texte_complet

    print(
        f"   ⚠️ Extraction native quasi vide ({len(texte_complet.strip())} "
        f"caractère(s) sur {nb_pages} page(s)) — ce PDF semble scanné ou "
        f"entièrement composé d'images. Repli sur une OCR de TOUT le "
        f"document (peut prendre plusieurs minutes selon le nombre de "
        f"pages)..."
    )

    texte_ocr = _ocr_document_complet(chemin_pdf, nb_pages)

    # Ne garder l'OCR que s'il a réellement apporté plus de contenu que
    # l'extraction native — sinon (OCR indisponible / échoué sur toutes
    # les pages), on retombe sur le texte natif d'origine tel quel, pour
    # que server.py garde son message d'erreur clair et attendu.
    if len(texte_ocr.strip()) > len(texte_complet.strip()):
        print(f"   ✅ OCR complet terminé : {len(texte_ocr)} caractère(s) récupéré(s).")
        return texte_ocr

    print("   ⚠️ OCR indisponible ou n'a rien apporté de plus — retour du texte natif (probablement vide).")
    return texte_complet


def lire_page(chemin_pdf: str, numero_page: int = 0) -> str:
    """
    Extrait le texte natif d'UNE SEULE page d'un PDF (par défaut la
    première, la page de garde) — contrairement à lire_pdf() qui
    concatène tout le document, ce qui rend impossible de retrouver la
    frontière exacte d'une page précise une fois le texte assemblé.

    Pourquoi c'est nécessaire : découper le texte COMPLET du rapport aux
    N premiers caractères pour "isoler" la page de garde (ancienne
    approche) n'est pas fiable — rien ne garantit qu'un nombre fixe de
    caractères corresponde à une page entière : une page dense (beaucoup
    de texte, tableaux) dépasse largement ce nombre, une page presque
    vide (juste un titre centré) en donne beaucoup moins, et le contenu
    de la page SUIVANTE se retrouve mélangé ou, à l'inverse, une partie
    de la vraie page de garde est tronquée. Lire directement la page 0
    du PDF via pymupdf élimine cette ambiguïté : ce qu'on obtient est
    exactement, et uniquement, cette page.

    Retourne une chaîne vide si la page n'existe pas (numero_page hors
    limites) ou en cas d'erreur quelconque — dégradation propre, comme
    ocr_page_image() : l'appelant doit pouvoir basculer sur un repli
    (OCR ciblée, ou texte vide traité comme "sujet non détecté") sans
    jamais planter.
    """
    try:
        document = pymupdf.open(chemin_pdf)

        if numero_page < 0 or numero_page >= len(document):
            document.close()
            return ""

        texte_page = document[numero_page].get_text()
        document.close()
        return texte_page

    except Exception as e:
        print(f"   ⚠️ Erreur de lecture de la page {numero_page} : {e}")
        return ""
def lire_pages(chemin_pdf: str) -> list[str]:
    """
    Lit un PDF PAGE PAR PAGE et retourne une liste où pages[i] est le
    texte de la page i (0 = première page).

    Contrairement à lire_pdf() (qui concatène tout en une seule chaîne,
    rendant impossible de retrouver la frontière exacte d'une page une
    fois le texte assemblé), cette fonction préserve la frontière de
    chaque page — indispensable pour detection_zones.localiser_zones(),
    qui a besoin de savoir sur QUELLE PAGE PRÉCISE commence chaque
    section (sommaire, introduction, bibliographie...), plutôt que de
    chercher un mot-clé dans un bloc de texte fusionné où une seconde
    occurrence fortuite du même mot (ex: "cette bibliographie technique
    montre que...") pourrait fausser la détection.

    OCR CIBLÉE PAGE PAR PAGE (pas OCR de tout le document d'un coup,
    contrairement à lire_pdf()) : si le texte natif d'UNE page précise
    est quasi vide (page scannée, image), SEULE cette page est passée à
    l'OCR — plus rapide que l'OCR complet de lire_pdf(), qui ne se
    déclenche que si TOUT le document est vide.

    Retourne une liste vide si le PDF ne peut pas être ouvert —
    dégradation propre, l'appelant doit pouvoir gérer ce cas (repli sur
    lire_pdf() classique par exemple).
    """
    try:
        document = pymupdf.open(chemin_pdf)
    except Exception as e:
        print(f"   ⚠️ Impossible d'ouvrir le PDF pour lire_pages : {e}")
        return []

    nb_pages = len(document)
    pages = []
    document.close()  # on referme tout de suite : ocr_page_image() rouvre le PDF lui-même à chaque appel

    document = pymupdf.open(chemin_pdf)
    for numero_page in range(nb_pages):
        texte_natif = document[numero_page].get_text()

        if len(texte_natif.strip()) >= SEUIL_CARACTERES_MIN_TEXTE_NATIF:
            pages.append(texte_natif)
            continue

        print(f"   🔎 Page {numero_page + 1}/{nb_pages} quasi vide en natif "
              f"({len(texte_natif.strip())} caractère(s)) — OCR ciblée de cette page...")
        texte_ocr = ocr_page_image(chemin_pdf, numero_page=numero_page)
        if len(texte_ocr.strip()) > len(texte_natif.strip()):
            pages.append(texte_ocr)
        else:
            pages.append(texte_natif)  # garde le natif (probablement vide) plutôt que rien

    document.close()
    return pages

def _ocr_document_complet(chemin_pdf: str, nb_pages: int) -> str:
    """
    Effectue une OCR page par page sur TOUT le document, en réutilisant
    ocr_page_image() (déjà testée pour le repli ciblé page de garde).
    Une page qui échoue individuellement (page corrompue, timeout...)
    est simplement ignorée (chaîne vide) plutôt que de faire échouer
    l'OCR de tout le document — dégradation propre, cohérente avec le
    reste du fichier.
    """
    morceaux = []
    for numero_page in range(nb_pages):
        texte_page = ocr_page_image(chemin_pdf, numero_page=numero_page)
        if texte_page:
            morceaux.append(texte_page)
    return "\n".join(morceaux)


def ocr_page_image(chemin_pdf: str, numero_page: int = 0, dpi: int = 300) -> str:
    """
    Effectue une OCR sur UNE page d'un PDF, rasterisée en image, pour
    récupérer du texte que pymupdf.get_text() ne peut PAS extraire — le cas
    typique étant un logo d'institution sur la page de garde (le nom de la
    faculté n'est alors présent que sous forme d'image, pas de texte
    sélectionnable), ou désormais tout un document scanné (voir lire_pdf).

    À utiliser en repli ciblé quand la détection déterministe sur le texte
    natif échoue — appelée page par page par lire_pdf() en repli complet,
    ou directement sur la seule page de garde par agent_structure.py et
    agent_contenu.py (extraction du sujet).

    Retourne une chaîne vide en cas de problème (dépendance manquante, page
    hors limites, erreur quelconque) — dégradation propre : l'appelant doit
    pouvoir continuer à fonctionner sans texte OCR, comme avant l'ajout de
    l'OCR.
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