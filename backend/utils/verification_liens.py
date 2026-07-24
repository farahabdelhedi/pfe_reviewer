"""
Vérification DÉTERMINISTE de l'accessibilité des liens d'une
bibliographie/webographie — par de vraies requêtes HTTP, pas par un
jugement du LLM.

Pourquoi ce module existe : un LLM qui lit le TEXTE d'un PDF ne peut
absolument pas savoir si une URL "fonctionne" ou non — il ne fait que
deviner / halluciner quand on lui pose la question (voir le retour
utilisateur : "certains liens sont incorrects ou non fonctionnels" alors
qu'aucune vérification réelle n'avait eu lieu). Ce module remplace donc
ce jugement par un vrai test réseau, avec dégradation propre en cas de
timeout ou d'absence de connexion (comme rag.py le fait déjà pour Chroma).
"""
import re
import concurrent.futures

try:
    import requests
except ImportError:
    requests = None


TIMEOUT_SECONDES = 6
NB_THREADS_MAX = 8
NB_LIENS_MAX_VERIFIES = 30  # garde-fou : ne pas bloquer le pipeline sur un rapport à 200 liens
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 PFEReviewerBot/1.0"
)

MOTIF_URL = re.compile(r'https?://[^\s\)\]\>,;"\']+')

MOTIF_DEBUT_URL = re.compile(r'https?://')
MOTIF_NOUVELLE_ENTREE_BIBLIO = re.compile(r'\[?\d+\]\s')
CARACTERES_CONTINUATION_URL = set('-._/')  # un espace après l'un d'eux, à l'intérieur d'une URL, est presque
                                            # toujours un artefact de mise en page PDF, pas un vrai espace
LONGUEUR_MAX_URL = 500  # garde-fou contre une consommation excessive en cas de motif inattendu


def _recoller_urls_coupees(texte: str) -> str:
    """
    Recolle les URLs fragmentées par la mise en page PDF avant toute
    extraction/vérification de lien.

    Deux artefacts distincts sont corrigés :
      1. Un retour à la ligne inséré au milieu d'une URL continue (ex:
         "https://blog.\\ngopenai.com/...") — le rendu visuel du PDF
         revient à la ligne, mais l'URL source n'a jamais été coupée.
      2. Un espace inséré juste après un tiret interne à l'URL (ex:
         "bridging- the- gap- how- hybrid-..." au lieu de
         "bridging-the-gap-how-hybrid-...") — LaTeX/pymupdf coupe les
         URLs longues aux tirets déjà présents dans l'URL et laisse un
         espace résiduel à cet endroit.

    Sans ce traitement, la vérification ne teste qu'un fragment tronqué
    ("https://blog") qui échoue forcément, signalant à tort un lien
    "cassé" alors que l'URL complète, une fois reconstituée, fonctionne.

    Approche : reconstruction caractère par caractère plutôt qu'une
    regex unique, car les deux artefacts ci-dessus se combinent et ne
    sont pas plus fiables à capturer par un seul motif.
    """
    if not texte:
        return texte

    morceaux = []
    i = 0
    n = len(texte)

    while i < n:
        m = MOTIF_DEBUT_URL.search(texte, i)
        if not m:
            morceaux.append(texte[i:])
            break

        morceaux.append(texte[i:m.start()])
        url_chars = []
        k = m.start()

        while k < n and len(url_chars) < LONGUEUR_MAX_URL:
            c = texte[k]

            if c in ')]>,;"\'':
                break

            if c.isspace():
                dernier = url_chars[-1] if url_chars else ''
                reste = texte[k:].lstrip()
                nouvelle_entree = bool(MOTIF_NOUVELLE_ENTREE_BIBLIO.match(reste))
                if dernier in CARACTERES_CONTINUATION_URL and reste and not nouvelle_entree:
                    # Artefact de mise en page : on saute l'espace/retour
                    # à la ligne résiduel et on continue de lire l'URL.
                    while k < n and texte[k].isspace():
                        k += 1
                    continue
                break  # vrai espace de fin d'URL

            url_chars.append(c)
            k += 1

        morceaux.append(''.join(url_chars))
        i = k

    return ''.join(morceaux)


def extraire_urls(texte: str, max_liens: int = NB_LIENS_MAX_VERIFIES) -> list[str]:
    """
    Extrait les URLs uniques d'un texte, nettoyées de la ponctuation de
    fin de phrase qui colle souvent à l'URL dans un PDF ("...site.com/page.")
    Plafonné à max_liens pour ne jamais bloquer un rapport sur des dizaines
    de vérifications réseau.
    """
    texte = _recoller_urls_coupees(texte)
    urls_brutes = MOTIF_URL.findall(texte or "")
    urls_nettoyees = []
    vues = set()
    for u in urls_brutes:
        u = u.rstrip('.,;:!?)')
        if u and u not in vues:
            vues.add(u)
            urls_nettoyees.append(u)
        if len(urls_nettoyees) >= max_liens:
            break
    return urls_nettoyees


def _verifier_une_url(url: str) -> dict:
    """
    Vérifie une seule URL :
      1. essaie HEAD (rapide, léger) ;
      2. si le serveur refuse HEAD (401/403/405/429, souvent un blocage
         anti-bot), retente en GET ;
      3. classe le résultat en "accessible", "inaccessible" (confirmé,
         seulement pour 404/410/5xx persistant) ou "indeterminee" (401,
         403, 429, timeout, erreur réseau du VÉRIFICATEUR lui-même — un
         blocage anti-bot ou un souci réseau local n'est PAS une preuve
         que le site est cassé, donc jamais présenté comme une certitude
         au LLM).
    """
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    }
    try:
        r = requests.head(url, timeout=TIMEOUT_SECONDES, headers=headers, allow_redirects=True)
        if r.status_code in (401, 403, 405, 429) or r.status_code >= 500:
            r = requests.get(url, timeout=TIMEOUT_SECONDES, headers=headers,
                              allow_redirects=True, stream=True)
        code = r.status_code

        if code < 400:
            return {"url": url, "statut": "accessible", "code": code}

        # Codes 401/403/429 : très souvent un blocage anti-bot (Cloudflare,
        # Akamai...) qui refuse les requêtes automatisées tout en laissant
        # le site parfaitement accessible à un vrai navigateur (cas vécu :
        # un lien OWASP confirmé accessible manuellement mais bloqué ici).
        # Ce n'est donc PAS une preuve fiable que le lien est cassé —
        # à ne jamais présenter comme confirmé au LLM.
        if code in (401, 403, 429):
            return {
                "url": url, "statut": "indeterminee", "code": code,
                "raison": f"code HTTP {code} — probablement un blocage anti-bot du serveur "
                          f"(le site peut très bien être accessible dans un vrai navigateur), "
                          f"pas une preuve fiable que le lien est cassé",
            }

        # 404/410/5xx : signal beaucoup plus fiable d'un lien réellement cassé.
        return {"url": url, "statut": "inaccessible", "code": code}

    except requests.exceptions.SSLError:
        return {"url": url, "statut": "inaccessible", "code": None, "raison": "certificat SSL invalide"}
    except requests.exceptions.ConnectionError:
        # Une erreur de connexion peut venir d'un vrai domaine mort, mais
        # tout autant d'un pare-feu/proxy du réseau qui exécute CE serveur,
        # d'un blocage anti-bot au niveau TCP/TLS, ou d'un hoquet réseau
        # temporaire — rien ne prouve que le lien est cassé pour un usager
        # normal. Traité comme indéterminé plutôt que confirmé, pour éviter
        # exactement le type de faux positif observé sur un lien pourtant
        # vérifié accessible manuellement.
        return {
            "url": url, "statut": "indeterminee", "code": None,
            "raison": "connexion impossible depuis ce serveur (domaine introuvable, "
                      "pare-feu réseau local, ou blocage anti-bot) — pas une preuve fiable "
                      "que le lien est cassé pour un usager normal",
        }
    except requests.exceptions.Timeout:
        return {"url": url, "statut": "indeterminee", "code": None, "raison": "délai dépassé — pas de preuve que le lien est cassé"}
    except Exception as e:
        return {"url": url, "statut": "indeterminee", "code": None, "raison": str(e)[:100]}


def verifier_urls(urls: list[str]) -> list[dict]:
    """
    Vérifie une liste d'URLs en parallèle (I/O-bound → threads suffisent,
    pas besoin de multiprocessing). Dégradation propre : si `requests`
    n'est pas installé, retourne une liste vide plutôt que de planter —
    l'agent doit continuer à fonctionner (sans cette vérification) comme
    n'importe quel enrichissement RAG optionnel.
    """
    if not urls:
        return []
    if requests is None:
        print("   ⚠️  Le paquet 'requests' n'est pas installé — vérification des liens "
              "désactivée pour ce run (pip install requests).")
        return []

    resultats = [None] * len(urls)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(NB_THREADS_MAX, len(urls))) as executor:
        futurs = {executor.submit(_verifier_une_url, u): i for i, u in enumerate(urls)}
        for futur in concurrent.futures.as_completed(futurs):
            i = futurs[futur]
            try:
                resultats[i] = futur.result()
            except Exception as e:
                resultats[i] = {"url": urls[i], "statut": "indeterminee", "code": None, "raison": str(e)[:100]}
    return resultats


def formater_resultats_verification(resultats: list[dict]) -> str:
    """
    Formate les résultats pour injection dans le prompt LLM — un CONSTAT
    FACTUEL vérifié par le code, pas une opinion à valider ou reformuler.
    """
    if not resultats:
        return "(aucun lien détecté dans la bibliographie, ou vérification désactivée)"
    lignes = []
    for r in resultats:
        if r["statut"] == "accessible":
            lignes.append(f"✅ ACCESSIBLE — {r['url']} (code {r['code']})")
        elif r["statut"] == "inaccessible":
            raison = r.get("raison") or f"code HTTP {r['code']}"
            lignes.append(f"❌ INACCESSIBLE — {r['url']} ({raison})")
        else:
            lignes.append(f"⚠️ INDÉTERMINÉ — {r['url']} ({r.get('raison', 'inconnu')}) "
                           f"— NE PAS signaler comme cassé, preuve insuffisante")
    return "\n".join(lignes)


def urls_confirmees_inaccessibles(resultats: list[dict]) -> list[str]:
    """Retourne uniquement les URLs confirmées cassées (statut 'inaccessible')."""
    return [r["url"] for r in resultats if r["statut"] == "inaccessible"]