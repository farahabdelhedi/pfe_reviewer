"""
Vérification DÉTERMINISTE de l'accessibilité des liens d'une
bibliographie/webographie — par de vraies requêtes HTTP, pas par un
jugement du LLM.

Pourquoi ce module existe : un LLM qui lit le TEXTE d'un PDF ne peut
absolument pas savoir si une URL "fonctionne" ou non — il ne fait que
deviner / halluciner quand on lui pose la question. Ce module remplace
donc ce jugement par un vrai test réseau (requests.head/get), avec
dégradation propre en cas de timeout ou d'absence de connexion. AUCUNE
étape de ce module ne passe par un LLM : c'est du code Python pur,
100% déterministe, une vraie requête HTTP par lien.

CORRECTIF (régression réintroduite) : deux protections présentes dans
la version originale avaient été perdues lors d'une réécriture
précédente de ce fichier — remises en place ici :
  1. _corriger_annee_collee() : sans elle, une URL suivie d'une année de
     citation collée sans espace ("https://neo4j.com/docs/.2025") était
     transmise telle quelle à la vérification HTTP, qui échouait
     forcément (l'URL n'existe pas) — signalant à tort un lien "cassé"
     alors que l'URL réelle, une fois l'année retirée, est valide.
  2. _verifier_avec_confirmation() : sans elle, un SEUL échec HTTP
     (souvent transitoire — blocage anti-bot temporaire, hoquet réseau)
     suffisait à déclarer un lien "inaccessible", produisant des faux
     positifs sur des liens réellement valides. Désormais, un lien n'est
     déclaré "inaccessible" qu'après DEUX échecs indépendants.

Le plafond de liens vérifiés provient de config.VERIFICATION_LIENS_MAX
(60 par défaut) — un rapport avec une longue webographie peut
légitimement contenir 40 à 60 liens réels depuis que agent_biblio.py
localise la zone bibliographie/webographie PAGE PAR PAGE.
"""
import re
import time
import concurrent.futures

try:
    import requests
except ImportError:
    requests = None

try:
    from config import VERIFICATION_LIENS_MAX, VERIFICATION_LIENS_TIMEOUT
except ImportError:
    VERIFICATION_LIENS_MAX = 60
    VERIFICATION_LIENS_TIMEOUT = 6


TIMEOUT_SECONDES = VERIFICATION_LIENS_TIMEOUT
NB_THREADS_MAX = 10
NB_LIENS_MAX_VERIFIES = VERIFICATION_LIENS_MAX  # garde-fou : ne pas bloquer le pipeline sur un rapport à des centaines de liens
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

# Une citation d'année juste après un espace (ex: "2025", "(2025)") ne
# doit JAMAIS être avalée comme continuation d'URL, même si le
# caractère précédent est un caractère de continuation ('.', '-'...) —
# c'est presque toujours la date de publication/consultation de la
# référence, pas la suite du chemin de l'URL (cas réel observé :
# "https://neo4j.com/docs/. 2025" avalé en "https://neo4j.com/docs/.2025",
# une URL invalide qui échoue forcément à la vérification HTTP).
_MOTIF_ANNEE_CITATION = re.compile(r'^\(?(?:19|20)\d{2}\)?[.,;)]?\b')

from dataclasses import dataclass

# ── NOUVEAU : une référence web comme UNITÉ, pas juste une URL ────
# Avant, chaque vérification (accessibilité, date de consultation,
# fiabilité) recevait une simple liste d'URLs et devait elle-même
# retrouver "ce qui l'entoure" dans le texte source (find(), fenêtre de
# caractères...). Source de plusieurs bugs distincts mais de même
# origine : URL coupée sur deux lignes, numéro "[22]" mélangé à l'URL
# suivante, date cherchée dans la mauvaise fenêtre, référence suivante
# qui "prête" sa date à la précédente. En calculant UNE SEULE FOIS,
# à l'extraction, la frontière exacte de chaque référence, toutes les
# vérifications qui en dépendent réutilisent la même vérité plutôt que
# de la redeviner chacune à leur façon.
@dataclass
class ReferenceWeb:
    """
    url             : l'URL nettoyée (parenthèse non appariée retirée,
                       année collée retirée, ponctuation de fin de
                       phrase retirée) — la SEULE forme à utiliser pour
                       toute vérification qui a besoin d'une URL valide
                       (requête HTTP, extraction de domaine).
    texte_reference : le texte INTÉGRAL de cette référence telle
                       qu'elle apparaît dans le rapport, de cette URL
                       jusqu'au début de la référence suivante (ou la
                       fin du texte) — la SEULE forme à utiliser pour
                       tout ce qui doit être cherché AUTOUR de l'URL
                       (date de consultation, format APA...).
    """
    url: str
    texte_reference: str


import re

_MOTIF_MARQUEUR_ENTREE = re.compile(r'^\s*\[\d+\]|\n\s*\[\d+\]')


def extraire_references_web(texte: str, max_liens: int = NB_LIENS_MAX_VERIFIES) -> list[ReferenceWeb]:
    """
    Découpe D'ABORD le texte en entrées de bibliographie complètes
    (délimitées par leur marqueur "[n]", pas par la position d'une URL),
    puis associe à chaque entrée l'URL qu'elle contient.

    Pourquoi pas une frontière basée sur l'URL (ancienne approche) :
    certaines citations placent la date de consultation AVANT l'URL
    ("Accessed on: 2026. [Online]. Available: https://...") plutôt
    qu'après (APA classique). Une frontière [url_i, url_i+1[ perd alors
    ce texte, qui tombe dans la référence PRÉCÉDENTE au lieu de la
    bonne. Le marqueur "[n]" numéroté, lui, borne la référence entière
    quel que soit l'endroit où la date apparaît à l'intérieur.

    Repli : si aucun marqueur "[n]" n'est trouvé (bibliographie non
    numérotée), on retombe sur l'ancien découpage par position d'URL —
    dégradation propre, pas de blocage.
    """
    texte_normalise = _recoller_urls_coupees(texte or "")

    positions_marqueurs = [m.start() for m in _MOTIF_MARQUEUR_ENTREE.finditer(texte_normalise)]

    if not positions_marqueurs:
        return _extraire_references_web_par_url(texte_normalise, max_liens)

    positions_marqueurs.append(len(texte_normalise))
    references: list[ReferenceWeb] = []
    urls_vues = set()

    for i in range(len(positions_marqueurs) - 1):
        bloc = texte_normalise[positions_marqueurs[i]:positions_marqueurs[i + 1]]
        m_url = MOTIF_URL.search(bloc)
        if not m_url:
            continue  # entrée sans URL (référence académique pure) — pas une référence WEB

        url = m_url.group(0).rstrip('.,;:!?)')
        url = _corriger_parenthese_non_appariee(url)
        url = _corriger_annee_collee(url)

        if not url or url in urls_vues:
            continue
        urls_vues.add(url)

        references.append(ReferenceWeb(url=url, texte_reference=bloc.strip()))
        if len(references) >= max_liens:
            break

    return references


def _extraire_references_web_par_url(texte_normalise: str, max_liens: int) -> list[ReferenceWeb]:
    """Ancien comportement (frontière = position d'URL) — repli utilisé
    uniquement quand aucun marqueur "[n]" n'est détecté."""
    matches = list(MOTIF_URL.finditer(texte_normalise))
    references: list[ReferenceWeb] = []
    urls_vues = set()

    for i, m in enumerate(matches):
        url = m.group(0).rstrip('.,;:!?)')
        url = _corriger_parenthese_non_appariee(url)
        url = _corriger_annee_collee(url)
        if not url or url in urls_vues:
            continue
        urls_vues.add(url)

        debut = m.start()
        fin = matches[i + 1].start() if i + 1 < len(matches) else len(texte_normalise)
        references.append(ReferenceWeb(url=url, texte_reference=texte_normalise[debut:fin].strip()))
        if len(references) >= max_liens:
            break

    return references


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

    GARDE-FOU (voir _MOTIF_ANNEE_CITATION) : si ce qui suit l'espace
    ressemble à une année de citation (ex: "2025", "(2025)"), on
    n'avale PAS ce texte dans l'URL — même si le caractère précédent
    est un caractère de continuation habituel comme '.' — car c'est
    presque toujours une date de publication/consultation, jamais la
    suite légitime d'une URL.

    Approche : reconstruction caractère par caractère plutôt qu'une
    regex unique, car les artefacts ci-dessus se combinent et ne sont
    pas plus fiables à capturer par un seul motif.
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

            # CORRECTIF : un \n À L'INTÉRIEUR d'une URL détectée est
            # traité SÉPARÉMENT d'un simple espace ' '. Contrairement à
            # l'ancienne version (qui exigeait un caractère de
            # continuation type '-','.','_','/' juste avant N'IMPORTE
            # QUEL caractère isspace(), espace OU \n), un \n est presque
            # TOUJOURS un artefact de mise en page PDF quand il tombe au
            # milieu d'une URL — une URL ne contient jamais de vrai saut
            # de ligne, alors qu'une phrase normale peut légitimement
            # couper à peu près n'importe où, y compris en plein mot
            # ("...341627969_CSMAS_Improvi\nng_Multi-Agent...", cas réel
            # observé : le caractère avant le \n est 'i', jamais un
            # caractère de continuation, donc l'ancienne version tronquait
            # l'URL à ce point et la faisait échouer à tort à la
            # vérification HTTP).
            #
            # Une VRAIE fin d'URL suivie d'un simple espace ' ' reste
            # traitée par l'ancienne règle (plus stricte, caractère de
            # continuation exigé) : un espace normal peut légitimement
            # marquer la fin d'une URL même sans artefact de mise en
            # page, donc on ne veut pas recoller à l'aveugle dans ce cas.
            #
            # Garde-fou : une ligne VIDE (\n\n, sans texte entre les
            # deux) reste toujours une vraie fin d'URL / séparation entre
            # deux entrées de bibliographie — jamais un simple artefact
            # de mise en page à l'intérieur d'un même mot/URL.
            if c == '\n':
                j = k
                nb_retours = 0
                while j < n and texte[j] == '\n':
                    nb_retours += 1
                    j += 1
                if nb_retours >= 2:
                    break  # ligne vide -> vraie séparation, pas un artefact

                dernier = url_chars[-1] if url_chars else ''
                reste = texte[j:].lstrip(' \t')
                nouvelle_entree = bool(MOTIF_NOUVELLE_ENTREE_BIBLIO.match(reste))
                # CORRECTIF : le veto "ressemble à une année de citation"
                # n'est appliqué QUE si le caractère juste avant est un
                # POINT ('.') — motif typique d'une vraie fin de phrase
                # suivie d'une date ("docs/. 2025"). Un tiret, underscore
                # ou slash juste avant ('-', '_', '/') est bien plus
                # caractéristique d'un SLUG d'URL qui continue sur la
                # ligne suivante (cas réel observé : "emissions-factors-"
                # coupée juste avant "2024." — "2024" ici fait partie du
                # chemin de l'URL, pas d'une date de consultation collée,
                # et l'ancien veto, trop large, tronquait l'URL à tort).
                ressemble_annee_citation = (
                    dernier == '.' and bool(_MOTIF_ANNEE_CITATION.match(reste))
                )
                if reste and not nouvelle_entree and not ressemble_annee_citation:
                    k = j
                    while k < n and texte[k] in ' \t':
                        k += 1
                    continue
                break

            if c.isspace():
                dernier = url_chars[-1] if url_chars else ''
                reste = texte[k:].lstrip()
                nouvelle_entree = bool(MOTIF_NOUVELLE_ENTREE_BIBLIO.match(reste))
                # Même restriction du veto que pour le \n ci-dessus.
                ressemble_annee_citation = (
                    dernier == '.' and bool(_MOTIF_ANNEE_CITATION.match(reste))
                )
                if (dernier in CARACTERES_CONTINUATION_URL and reste
                        and not nouvelle_entree and not ressemble_annee_citation):
                    # Artefact de mise en page : on saute l'espace/retour
                    # à la ligne résiduel et on continue de lire l'URL.
                    while k < n and texte[k].isspace():
                        k += 1
                    continue
                break  # vrai espace de fin d'URL (ou une année de citation qui suit)

            url_chars.append(c)
            k += 1

        morceaux.append(''.join(url_chars))
        i = k

    return ''.join(morceaux)


def _corriger_parenthese_non_appariee(url: str) -> str:
    """
    Coupe l'URL juste avant une parenthèse ouvrante SANS fermante
    correspondante — cas observé : l'espace entre une URL et une
    mention "(consulté le ...)" est parfois perdu lors de l'extraction
    du texte d'un PDF (souvent à cause d'un retour à la ligne juste à
    cet endroit), et le regex d'extraction avale alors le début de la
    citation comme si elle faisait partie de l'URL.

    Une URL contenant des parenthèses BIEN appariées (ex: une page
    Wikipedia de désambiguïsation comme ".../Titre_(homonymie)") n'est
    pas affectée : seul un déséquilibre '(' sans ')' correspondant
    déclenche la coupe.
    """
    if url.count('(') > url.count(')'):
        position = url.rfind('(')
        return url[:position].rstrip('-._/')
    return url


_MOTIF_ANNEE_COLLEE_FIN = re.compile(r'\.((?:19|20)\d{2})$')


def _corriger_annee_collee(url: str) -> str:
    """
    Retire un artefact "AAAA" collé en toute fin d'URL, précédé d'un point
    sans espace (ex: "https://neo4j.com/docs/.2025") — cas réel observé :
    une mention de consultation ("consulté en 2025", "(2025)"...) placée
    juste après le lien dans le PDF, sans espace entre les deux (ou avec
    un espace/retour à la ligne mal recollé), se retrouve fusionnée dans
    l'URL extraite par MOTIF_URL (qui ne s'arrête pas sur un simple
    point). Le test réseau porte alors sur une URL invalide qui n'existe
    pas, produisant un faux "lien inaccessible" alors que l'URL réelle
    (sans ce suffixe) est parfaitement valide.

    Ne coupe QUE ce motif précis (point + exactement 4 chiffres d'année
    1900-2099 en toute fin) pour ne jamais tronquer une URL qui se termine
    légitimement par des chiffres faisant partie du chemin.
    """
    return _MOTIF_ANNEE_COLLEE_FIN.sub('', url)


def extraire_urls(texte: str, max_liens: int = NB_LIENS_MAX_VERIFIES) -> list[str]:
    """
    Conservée pour compatibilité (un appelant qui n'a besoin que des
    URLs, sans le texte de référence associé) — délègue entièrement à
    extraire_references_web() plutôt que de dupliquer le nettoyage.
    """
    return [r.url for r in extraire_references_web(texte, max_liens)]

def _verifier_une_url(url: str) -> dict:
    """
    Vérifie une seule URL par une VRAIE requête HTTP (jamais un jugement
    LLM) :
      1. essaie HEAD (rapide, léger) ;
      2. si le serveur refuse HEAD (401/403/405/429, souvent un blocage
         anti-bot), retente en GET ;
      3. classe le résultat en "accessible", "inaccessible" (confirmé,
         SEULEMENT pour 404/410 — le serveur dit explicitement que la
         ressource a disparu — ou pour un 5xx persistant) ou
         "indeterminee" (tout autre code 4xx comme 400/401/403/406/429/
         451, une erreur SSL/TLS, un timeout, ou une erreur réseau du
         VÉRIFICATEUR lui-même — un blocage anti-bot ou un souci réseau
         local n'est PAS une preuve que le site est cassé, donc jamais
         présenté comme une certitude au LLM).
    """
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    }
    try:
        r = requests.head(url, timeout=TIMEOUT_SECONDES, headers=headers, allow_redirects=True)
        if r.status_code in (400, 401, 403, 404, 405, 406, 410, 429, 451) or r.status_code >= 500:
            r = requests.get(url, timeout=TIMEOUT_SECONDES, headers=headers,
                              allow_redirects=True, stream=True)
        code = r.status_code

        if code < 400:
            return {"url": url, "statut": "accessible", "code": code}

        # SEULS 404 (Not Found) et 410 (Gone) sont un signal VRAIMENT
        # fiable qu'une page a réellement disparu — le serveur dit
        # explicitement "cette ressource n'existe plus/pas". Tout autre
        # code 4xx (400, 401, 403, 406, 429, 451...) est traité comme
        # INDÉTERMINÉ : les grands sites (Meta/Facebook, LinkedIn...)
        # renvoient très fréquemment ce type de code pour BLOQUER une
        # requête automatisée (fingerprinting anti-bot, en-têtes ou
        # cookies manquants, rate-limit) tout en laissant le site
        # parfaitement accessible à un vrai navigateur — cas réel
        # observé : https://ai.meta.com/blog/meta-llama-3, confirmé
        # accessible manuellement mais signalé "inaccessible" à tort
        # par l'ancienne version (qui ne faisait cette exception que
        # pour 401/403/429, pas pour les autres codes de blocage tout
        # aussi courants). Élargir cette liste précise à chaque nouveau
        # code observé serait sans fin — ne considérer QUE 404/410 comme
        # fiables évite ce jeu du chat et de la souris.
        if code not in (404, 410):
            return {
                "url": url, "statut": "indeterminee", "code": code,
                "raison": f"code HTTP {code} — probablement un blocage anti-bot du serveur "
                          f"(le site peut très bien être accessible dans un vrai navigateur), "
                          f"pas une preuve fiable que le lien est cassé",
            }

        # 404/410 : signal fiable d'un lien réellement cassé.
        return {"url": url, "statut": "inaccessible", "code": code}

    except requests.exceptions.SSLError as e:
        # Un échec TLS/SSL peut venir d'une incompatibilité du client
        # Python local (version OpenSSL, absence de fingerprinting
        # navigateur attendu par certains WAF) plutôt que d'un certificat
        # réellement invalide pour un usager normal avec un vrai
        # navigateur — jamais présenté comme une certitude au LLM.
        return {
            "url": url, "statut": "indeterminee", "code": None,
            "raison": f"échec de connexion TLS/SSL depuis ce serveur ({str(e)[:80]}) — peut "
                      f"venir d'une incompatibilité du vérificateur automatisé, pas forcément "
                      f"d'un certificat réellement invalide pour un usager normal",
        }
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


def _verifier_avec_confirmation(url: str) -> dict:
    """
    N'autorise le statut "inaccessible" QUE s'il est reproduit sur DEUX
    tentatives HTTP indépendantes (avec une courte pause entre elles) —
    beaucoup d'échecs réseau sont transitoires (blocage anti-bot
    temporaire, hoquet réseau local, redémarrage momentané du serveur
    distant) plutôt que la preuve d'un lien réellement mort. Confirmer
    "inaccessible" après un seul essai produit trop de faux positifs sur
    des liens en réalité valides (cas réel observé). Les statuts
    "accessible" et "indeterminee" n'ont pas besoin de cette
    confirmation : seule une condamnation ("inaccessible") a un coût
    élevé en crédibilité si elle est fausse, donc seule elle exige cette
    double preuve — toujours par vraie requête HTTP, jamais par un LLM.
    """
    premier = _verifier_une_url(url)
    if premier["statut"] != "inaccessible":
        return premier

    time.sleep(1.5)
    second = _verifier_une_url(url)

    if second["statut"] == "inaccessible":
        return second  # confirmé deux fois -> vraiment cassé

    # Le second essai contredit le premier : pas assez fiable pour
    # condamner ce lien -> requalifié en indéterminé, avec la raison
    # des deux tentatives pour transparence.
    return {
        "url": url, "statut": "indeterminee", "code": second.get("code"),
        "raison": f"résultat instable entre deux essais (1er : {premier.get('code') or premier.get('raison')}, "
                  f"2nd : {second.get('statut')}) — pas une preuve fiable que le lien est cassé",
    }


def verifier_urls(urls: list[str]) -> list[dict]:
    """
    Vérifie une liste d'URLs en parallèle (I/O-bound → threads suffisent,
    pas besoin de multiprocessing). Dégradation propre : si `requests`
    n'est pas installé, retourne une liste vide plutôt que de planter —
    l'agent doit continuer à fonctionner (sans cette vérification) comme
    n'importe quel enrichissement optionnel.

    Chaque URL initialement jugée "inaccessible" est revérifiée une
    seconde fois avant confirmation (voir _verifier_avec_confirmation) —
    ce coût supplémentaire ne s'applique qu'aux liens suspects, pas à
    l'ensemble des URLs. TOUJOURS par vraie requête HTTP réelle, jamais
    par un jugement du LLM.
    """
    if not urls:
        return []
    if requests is None:
        print("   ⚠️  Le paquet 'requests' n'est pas installé — vérification des liens "
              "désactivée pour ce run (pip install requests).")
        return []

    resultats = [None] * len(urls)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(NB_THREADS_MAX, len(urls))) as executor:
        futurs = {executor.submit(_verifier_avec_confirmation, u): i for i, u in enumerate(urls)}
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
    """Retourne uniquement les URLs confirmées cassées (statut 'inaccessible',
    après double vérification HTTP)."""
    return [r["url"] for r in resultats if r["statut"] == "inaccessible"]