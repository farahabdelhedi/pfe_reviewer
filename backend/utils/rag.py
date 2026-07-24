"""
Module RAG partagé pour tous les agents du projet.

Gère l'indexation (embeddings + ChromaDB) et la recherche sémantique de
documents de référence (normes, guides, règles métier) utilisés pour
ancrer les réponses des agents dans des règles écrites plutôt que dans
la seule connaissance implicite du LLM — même logique de "grounding"
que les validations déterministes déjà en place dans agent_langue.py.

Chaque agent utilise sa PROPRE collection Chroma (ex: "biblio_apa7",
"langue_style_fr", "structure_<etablissement>"), mais tous passent par
les mêmes fonctions ci-dessous.
"""
import os
import glob

import chromadb
from langchain_ollama import OllamaEmbeddings

from config import EMBEDDING_MODEL, CHROMA_DB_PATH

_client = None
_embeddings = None


def _get_client():
    """Client Chroma persistant, créé une seule fois (singleton simple)."""
    global _client
    if _client is None:
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return _client


def _get_embeddings():
    """Modèle d'embeddings Ollama, créé une seule fois."""
    global _embeddings
    if _embeddings is None:
        _embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return _embeddings


def _chunker_markdown(texte: str, taille_max: int = 1500) -> list[str]:
    """
    Découpe un document markdown en sections logiques :
    d'abord par titres de niveau 2 (## ...), puis par paragraphe si une
    section dépasse la taille max. Chaque chunk reste une unité de sens
    cohérente (une règle, un exemple), jamais coupée au milieu.
    """
    texte = texte.strip()
    if not texte:
        return []

    import re
    sections = re.split(r'\n(?=## )', texte)
    chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(section) <= taille_max:
            chunks.append(section)
            continue

        # Sous-découpage par paragraphe pour les sections trop longues
        paragraphes = section.split("\n\n")
        tampon = ""
        for p in paragraphes:
            candidat = f"{tampon}\n\n{p}".strip() if tampon else p
            if len(candidat) <= taille_max:
                tampon = candidat
            else:
                if tampon:
                    chunks.append(tampon)
                tampon = p
        if tampon:
            chunks.append(tampon)

    return chunks


def _chunker_texte_brut(texte: str, taille_max: int = 1500, taille_min: int = 300) -> list[str]:
    """
    Découpe un texte brut (ex: extrait d'un PDF, sans titres markdown) par
    paragraphe, en fusionnant les paragraphes voisins jusqu'à la taille
    max — même logique que _chunker_markdown mais sans repère de titre,
    pour les documents qui n'en ont pas (comme un PDF converti en texte).

    ATTENTION — piège corrigé : beaucoup d'extracteurs PDF ne préservent
    PAS les doubles sauts de ligne entre paragraphes (le texte extrait
    est souvent un seul bloc continu). Avant cette correction, un texte
    de 18000 caractères sans "\\n\\n" produisait UN SEUL chunk tronqué à
    1500 caractères — 92% du contenu était silencieusement perdu, sans
    aucune erreur ni avertissement. Le repli ci-dessous (découpage par
    phrases, puis par fenêtres fixes en dernier recours) garantit que
    la totalité du texte est toujours couverte par au moins un chunk.
    """
    texte = texte.strip()
    if not texte:
        return []

    paragraphes = [p.strip() for p in texte.split("\n\n") if p.strip()]

    # Repli 1 : pas de vrais paragraphes détectés (texte plus long que
    # taille_max mais un seul bloc) -> découpage par phrases.
    if len(paragraphes) <= 1 and len(texte) > taille_max:
        import re
        paragraphes = re.split(r'(?<=[.!?])\s+', texte)
        paragraphes = [p.strip() for p in paragraphes if p.strip()]

    if not paragraphes:
        return []

    chunks = []
    tampon = ""
    for p in paragraphes:
        candidat = f"{tampon} {p}".strip() if tampon else p
        if len(candidat) <= taille_max:
            tampon = candidat
        else:
            if tampon:
                chunks.append(tampon)
            # Repli 2 : même une seule "phrase" peut dépasser taille_max
            # (ponctuation absente, liste sans points...) -> fenêtres
            # fixes plutôt que troncature silencieuse.
            if len(p) > taille_max:
                for i in range(0, len(p), taille_max):
                    chunks.append(p[i:i + taille_max])
                tampon = ""
            else:
                tampon = p
    if tampon:
        chunks.append(tampon)

    return chunks


def ingerer_dossier(collection_name: str, dossier: str, taille_max: int = 1500) -> int:
    """
    Lit tous les fichiers .md ET .pdf d'un dossier, les découpe, les
    vectorise, et les stocke dans une collection Chroma dédiée.

    Les .md sont découpés par section (titres ##) via _chunker_markdown.
    Les .pdf sont d'abord convertis en texte (via utils.pdf_reader, déjà
    utilisé pour lire les rapports PFE), puis découpés par paragraphe via
    _chunker_texte_brut — utile pour indexer directement un guide officiel
    téléchargé en PDF (ex: le guide de référence APA publié par l'APA)
    sans avoir à le retaper à la main en markdown.

    Ré-indexe entièrement à chaque appel (supprime puis recrée la
    collection) : simple et évite les doublons quand on met à jour les
    documents source. À lancer via un script d'indexation dédié, pas à
    chaque exécution de l'agent (trop lent).

    Retourne le nombre de chunks indexés.
    """
    client = _get_client()
    embeddings = _get_embeddings()

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name)

    fichiers_md = sorted(glob.glob(os.path.join(dossier, "*.md")))
    fichiers_pdf = sorted(glob.glob(os.path.join(dossier, "*.pdf")))

    if not fichiers_md and not fichiers_pdf:
        print(f"   ⚠️  Aucun fichier .md ou .pdf trouvé dans {dossier}")
        return 0

    tous_chunks = []
    toutes_metadonnees = []

    for chemin in fichiers_md:
        with open(chemin, "r", encoding="utf-8") as f:
            contenu = f.read()
        chunks = _chunker_markdown(contenu, taille_max)
        for i, c in enumerate(chunks):
            tous_chunks.append(c)
            toutes_metadonnees.append({"source": os.path.basename(chemin), "chunk": i})
        print(f"   📄 {os.path.basename(chemin)} : {len(chunks)} chunk(s)")

    for chemin in fichiers_pdf:
        try:
            from utils.pdf_reader import lire_pdf
            contenu = lire_pdf(chemin)
        except Exception as e:
            print(f"   ⚠️  Impossible de lire {os.path.basename(chemin)} : {e}")
            continue
        chunks = _chunker_texte_brut(contenu, taille_max)
        for i, c in enumerate(chunks):
            tous_chunks.append(c)
            toutes_metadonnees.append({"source": os.path.basename(chemin), "chunk": i})
        print(f"   📄 {os.path.basename(chemin)} : {len(chunks)} chunk(s)")

    if not tous_chunks:
        print(f"   ⚠️  Aucun contenu exploitable dans {dossier}")
        return 0

    vecteurs = embeddings.embed_documents(tous_chunks)
    ids = [f"{m['source']}::{m['chunk']}" for m in toutes_metadonnees]

    collection.add(
        ids=ids,
        embeddings=vecteurs,
        documents=tous_chunks,
        metadatas=toutes_metadonnees,
    )

    print(f"   ✅ {len(tous_chunks)} chunks indexés dans la collection '{collection_name}'")
    return len(tous_chunks)



def rechercher(collection_name: str, requete: str, k: int = 5) -> list[str]:
    """
    Recherche sémantique dans une collection Chroma.

    Retourne les k passages les plus pertinents pour la requête donnée.
    Retourne une liste vide si la collection n'existe pas encore ou en
    cas d'erreur — le RAG est un enrichissement du prompt, jamais une
    dépendance dure : un agent doit continuer à fonctionner (avec une
    qualité moindre) même si l'index n'a pas encore été construit.
    """
    if not requete or not requete.strip():
        return []

    try:
        client = _get_client()
        collection = client.get_collection(collection_name)
    except Exception:
        print(f"   ⚠️  Collection '{collection_name}' introuvable — "
              f"as-tu lancé le script d'indexation correspondant ?")
        return []

    try:
        embeddings = _get_embeddings()
        vecteur_requete = embeddings.embed_query(requete[:4000])
        resultats = collection.query(query_embeddings=[vecteur_requete], n_results=k)
        documents = resultats.get("documents", [[]])
        return documents[0] if documents else []
    except Exception as e:
        print(f"   ⚠️  Erreur de recherche RAG ({collection_name}) : {e}")
        return []


def formater_contexte_rag(chunks: list[str], titre: str = "RÈGLES DE RÉFÉRENCE") -> str:
    """
    Met en forme les chunks récupérés pour insertion directe dans un
    prompt. Retourne une chaîne vide si aucun chunk n'a été trouvé —
    le prompt doit être écrit pour fonctionner correctement même sans
    ce bloc (dégradation propre plutôt que plantage).
    """
    if not chunks:
        return ""
    corps = "\n\n".join(f"— {c.strip()}" for c in chunks)
    return (
        f"\n══════════════════════════════════════════════\n"
        f"{titre} (extraites de la base documentaire) :\n\n"
        f"{corps}\n"
        f"══════════════════════════════════════════════\n"
    )


# ── Fonctions génériques d'embeddings, réutilisables par n'importe quel
# agent qui a besoin de comparer des textes entre eux (similarité
# sémantique) sans forcément passer par une collection Chroma indexée.
# Utilisé par agent_contenu.py pour détecter les sections "hors sujet"
# en comparant chaque section du rapport au sujet annoncé. ────────────

def obtenir_embeddings(textes: list[str]) -> list[list[float]]:
    """
    Calcule les embeddings d'une liste de textes avec le même modèle
    Ollama que celui utilisé pour l'indexation RAG (cohérence garantie :
    même modèle = vecteurs comparables entre eux).
    Retourne une liste vide en cas d'erreur (dégradation propre) plutôt
    que de faire planter l'agent appelant.
    """
    if not textes:
        return []
    try:
        embeddings = _get_embeddings()
        return embeddings.embed_documents(textes)
    except Exception as e:
        print(f"   ⚠️  Erreur de calcul d'embeddings : {e}")
        return []


def obtenir_embedding_requete(texte: str) -> list[float] | None:
    """
    Calcule l'embedding d'un seul texte (ex: le sujet du rapport).
    Retourne None en cas d'erreur.
    """
    if not texte or not texte.strip():
        return None
    try:
        embeddings = _get_embeddings()
        return embeddings.embed_query(texte[:4000])
    except Exception as e:
        print(f"   ⚠️  Erreur de calcul d'embedding : {e}")
        return None


def similarite_cosinus(vecteur_a: list[float], vecteur_b: list[float]) -> float:
    """
    Similarité cosinus entre deux vecteurs : 1.0 = identiques en
    orientation (donc sémantiquement très proches), 0.0 = aucun lien,
    négatif = opposés (rare en pratique avec des embeddings de texte).
    Fonction pure, sans dépendance externe (pas besoin de numpy).
    """
    if not vecteur_a or not vecteur_b or len(vecteur_a) != len(vecteur_b):
        return 0.0

    import math
    produit_scalaire = sum(a * b for a, b in zip(vecteur_a, vecteur_b))
    norme_a = math.sqrt(sum(a * a for a in vecteur_a))
    norme_b = math.sqrt(sum(b * b for b in vecteur_b))

    if norme_a == 0 or norme_b == 0:
        return 0.0

    return produit_scalaire / (norme_a * norme_b)