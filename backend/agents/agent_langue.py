from langchain_ollama import OllamaLLM
from pydantic import BaseModel
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
import json
import re

try:
    from spellchecker import SpellChecker
    _DICT_FR = SpellChecker(language='fr')
except Exception:
    _DICT_FR = None
    print("   ⚠️  pyspellchecker indisponible → validation par dictionnaire désactivée "
          "(pip install pyspellchecker)")

ANGLICISMES_CONNUS_PRIORITAIRES = {
    "meeting", "parking", "footing", "shopping", "camping",
    "planning", "casting", "coaching", "leasing",
}

SUGGESTIONS_ANGLICISMES_CONNUS = {
    "meeting": "réunion",
    "parking": "stationnement",
    "footing": "course à pied",
    "shopping": "achats",
    "planning": "planification",
    "casting": "sélection",
    "coaching": "accompagnement",
    "leasing": "crédit-bail",
}

# Sigles/noms propres explicitement cités dans le prompt comme non-anglicismes.
# CORRECTIF : ajout des marques/composants CPU courants ("core", "intel",
# "amd", "ryzen") — cas observé : "Core" dans "Processeur : Intel Core i5"
# était traduit à tort en "Processeur" (le mot juste avant dans la phrase !)
# car ce nom de composant n'était pas dans la liste blanche.
NOMS_PROPRES_SIGLES_CONNUS = {
    "srtm", "spss", "excel", "python", "biat", "cnss", "pme",
    "digitalisation", "fintech",
    "core", "intel", "amd", "ryzen",
}

EXPRESSIONS_ACCEPTEES = [
    "la plupart des",
    "avec une différence significative",
    "différence significative",
    "en contrepartie",
    "il convient de noter",
    "il est important de",
    "d'autre part",
    "par ailleurs",
]

CONNECTEURS_TOUJOURS_CORRECTS = {
    "ainsi", "afin", "en effet", "d'autre part", "par ailleurs",
    "en contrepartie", "de plus", "cependant", "néanmoins", "toutefois",
}

PHRASES_AUTO_CONTRADICTION = [
    "est une expression normale", "est une expression standard",
    "est une expression courante", "est une expression statistique normale",
    "est normal", "est standard", "expression académique normale",
    "connecteur académique normal", "format académique normal",
    "est correcte", "n'est pas une faute", "n'est pas un anglicisme",
    "commence par un titre", "n'est pas autorisé dans le texte",
    "n'est pas autorisé",
]

# ══════════════════════════════════════════════════════════════
# AGENT LANGUE — version finale
# ══════════════════════════════════════════════════════════════


# ── 1. Le modèle de sortie ──────────────────────────────────────
class ResultatLangue(BaseModel):
    score: int
    priorite: str
    nombre_erreurs: int
    erreurs: list[str]
    anglicismes: list[str]
    style_non_academique: list[str]
    resume: str


# ── 2. Les prompts ──────────────────────────────────────────────
PROMPT_DETECTION_LANGUE = """
Analyse ce texte extrait d'un rapport académique PFE.

Texte :
{texte}

Détermine :
1. Quelle est la langue principale utilisée dans ce rapport ?
   (la langue dans laquelle la majorité du contenu est rédigée)
2. Y a-t-il des sections dans d'autres langues ?
   (résumés, abstract, etc. — sections courtes, pas le contenu principal)

Réponds UNIQUEMENT avec un JSON valide, sans texte avant ni après :
{{
    "langue_principale": <"français" | "anglais" | "arabe">,
    "langues_secondaires": [<liste des langues des résumés/sections courtes>],
    "note": <une phrase expliquant ce que tu as détecté>
}}
"""

PROMPT_LANGUE = """
Tu es un expert en langue française académique.
Analyse la qualité linguistique de cet extrait de rapport PFE rédigé en {langue_principale}.

LANGUES SECONDAIRES ACCEPTABLES : {langues_secondaires}

══════════════════════════════════════════════
DÉFINITION STRICTE D'UN ANGLICISME :
Un anglicisme = un mot ANGLAIS utilisé alors qu'il existe un équivalent français courant.
Exemples VRAIS anglicismes :
  - "le meeting" → doit être "la réunion"
  - "le parking" → doit être "le stationnement"
  - "checker" → doit être "vérifier"

NE SONT PAS DES ANGLICISMES :
  - Les mots français courants même d'origine anglaise :
    satisfaction, performance, management, marketing, formation,
    analyse, communication, information, organisation, digital,
    informatique, développement, internet, réseau, système
  - Les noms propres et sigles : SRTM, SPSS, Excel, Python, BIAT, CNSS, PME
  - Les termes scientifiques universels : khi-carré, corrélation, coefficient
  - Les acronymes techniques standards (CI/CD, DevOps quand utilisé comme
    nom propre de discipline, API, SQL...) et les noms de composants
    matériels (Core, Intel, AMD, Ryzen...)

NE SONT PAS DU STYLE NON ACADÉMIQUE :
  - "la plupart des employés" → expression standard
  - "avec une différence significative" → terme statistique standard
  - "En contrepartie", "Il convient de noter", "En effet" → connecteurs logiques académiques
  - "Il est important de" → formule académique correcte
  - "D'autre part", "Par ailleurs", "Ainsi" → connecteurs académiques normaux
  - Les citations entre parenthèses (Auteur, année : page) → format académique normal
══════════════════════════════════════════════

DÉFINITION STRICTE D'UNE FAUTE DE LANGUE :
Faute réelle = erreur grammaticale ou orthographique qui change le sens ou viole une règle française.
Exemples VRAIS fautes :
  - Accord sujet-verbe incorrect
  - Accord adjectif-nom incorrect
  - Mauvais usage d'un temps verbal
  - Confusion entre homophones (a/à, ou/où, son/sont)

NE SONT PAS DES FAUTES :
  - Les titres de tableaux ou figures
  - Les numéros de page
  - Les références bibliographiques
  - Les titres de sections, chapitres ou parties (ex: "CHAPITRE I", "Introduction", "Conclusion", "Section 2")
    → même s'ils sont en majuscules, même s'ils sont suivis de ":" ou d'un numéro
  - Les lignes de sommaire/table des matières (texte suivi de points ".........." et d'un numéro de page)
  - La ponctuation dans les tableaux statistiques
  - Une "citation" doit être une VRAIE PHRASE avec un sujet et un verbe conjugué. Si ce que tu
    t'apprêtes à citer est un titre, un intitulé ou une ligne de sommaire → NE LE SIGNALE PAS.
══════════════════════════════════════════════

{info_chunk}

Texte à analyser :
{texte}

IMPORTANT — Critères de qualité de ta réponse :
- Si tu n'es pas sûr à 100% → ne signale RIEN
- Maximum 3 erreurs, 3 anglicismes, 3 styles non académiques
- Les termes statistiques (Pourcentage, Fréquence, N, khi-carré) sont du vocabulaire scientifique NORMAL → jamais des erreurs
- Les tableaux SPSS et leurs en-têtes ne sont PAS du texte à analyser
- "avec une différence significative" → expression statistique normale, PAS familière
- "la plupart des employés" → expression correcte, PAS familière
- SRTM est un nom d'entreprise → jamais une faute de majuscule

Réponds UNIQUEMENT avec un JSON valide, sans texte avant ni après :
{{
    "score": <entier 0-10>,
    "priorite": <"haute" si <5, "moyenne" si 5-7, "basse" si >7>,
    "nombre_erreurs": <entier>,
    "erreurs": [
        {{
            "citation": <la phrase EXACTE du texte contenant la faute, copiée mot pour mot — jamais un titre ni une ligne de sommaire>,
            "explication": <quelle règle est violée, en quelques mots>,
            "correction": <la version corrigée de la citation>
        }}
    ],
    "anglicismes": [
        {{
            "mot": <le mot anglais exact tel qu'il apparaît dans le texte>,
            "suggestion": <l'équivalent français à utiliser à la place>,
            "contexte": <la phrase du texte où il apparaît>
        }}
    ],
    "style_non_academique": [
        {{
            "citation": <le fragment EXACT du texte jugé non académique, copié mot pour mot>,
            "raison": <pourquoi ce n'est pas académique, en quelques mots>,
            "reformulation": <une version plus académique>
        }}
    ],
    "resume": <une phrase courte>
}}
"""


# ── 3. Détecter les langues du rapport ──────────────────────────
def detecter_langues(llm, texte: str) -> dict:
    print("   🌍 Détection de la langue du rapport...")

    if not texte or not texte.strip():
        return {
            "langue_principale": "français",
            "langues_secondaires": [],
            "note": "Texte vide — valeur par défaut appliquée"
        }

    echantillon = texte[:3000]
    prompt = PROMPT_DETECTION_LANGUE.format(texte=echantillon)

    langues_valides = {"français", "anglais", "arabe"}

    for _ in range(2):
        reponse = llm.invoke(prompt)
        resultat = _parser_json(reponse)

        if resultat and resultat.get("langue_principale") in langues_valides:
            resultat.setdefault("langues_secondaires", [])
            resultat.setdefault("note", "")

            print(f"   ✅ Langue principale : {resultat['langue_principale']}")
            if resultat["langues_secondaires"]:
                print(f"   ✅ Langues secondaires : {', '.join(resultat['langues_secondaires'])}")
            else:
                print("   ✅ Aucune langue secondaire détectée")
            if resultat["note"]:
                print(f"   📝 {resultat['note']}")

            return resultat

        prompt += "\n\nRappel : réponds UNIQUEMENT avec le JSON demandé, rien d'autre."

    print("   ⚠️  Détection impossible → on suppose seulement français")
    return {
        "langue_principale": "français",
        "langues_secondaires": [],
        "note": "Détection échouée — on suppose français uniquement"
    }


# ── 4. Extraire le contenu principal ────────────────────────────
def extraire_contenu_principal(texte: str) -> str:
    if not texte or not texte.strip():
        return ""

    mots_fin_garde = [
        "introduction", "chapitre 1", "chapitre i",
        "sommaire", "table des matières", "résumé",
        "abstract", "remerciements", "dédicace"
    ]

    debut_contenu = 0
    texte_lower = texte.lower()

    for mot in mots_fin_garde:
        position = texte_lower.find(mot)
        if position > 500:
            debut_contenu = position
            break

    mots_debut_biblio = [
        "bibliographie", "références", "references",
        "webographie", "sitographie", "sources"
    ]

    fin_contenu = len(texte)
    for mot in mots_debut_biblio:
        position = texte_lower.rfind(mot)
        if position > len(texte) * 0.5:
            fin_contenu = position
            break

    mots_remerciements = ["remerciements", "dédicace", "dedicace"]
    for mot in mots_remerciements:
        position = texte_lower.find(mot, debut_contenu)
        if position != -1:
            fin_remerciements = position + 1500
            for mot2 in ["introduction", "chapitre", "résumé", "abstract"]:
                pos2 = texte_lower.find(mot2, fin_remerciements - 500)
                if pos2 != -1:
                    debut_contenu = pos2
                    break

    if fin_contenu - debut_contenu < len(texte) * 0.2:
        contenu = texte
    else:
        contenu = texte[debut_contenu:fin_contenu]

    print(f"   📐 Contenu extrait : {len(contenu)} caractères")
    print(f"   📄 Soit environ {len(contenu) // 1500} pages de contenu réel")

    return contenu


def filtrer_contenu_statistique(texte: str) -> str:
    debut_bloc = [
        r'test kolmogorov-smirnov.*?(?=interprétation|conclusion|section|chapitre|\Z)',
        r'tests statistiques.*?(?=interprétation|conclusion|section|chapitre|\Z)',
        r'paramètres uniformes.*?(?=interprétation|conclusion|section|chapitre|\Z)',
        r'fréquence\s+pourcentage\s+pourcentage valide.*?(?=interprétation|conclusion|section|chapitre|\Z)',
    ]

    texte_filtre = texte
    for motif in debut_bloc:
        texte_filtre = re.sub(motif, '', texte_filtre, flags=re.IGNORECASE | re.DOTALL)

    lignes = texte_filtre.split('\n')
    lignes_gardees = []
    for ligne in lignes:
        ligne_test = ligne.strip()
        if ligne_test and len(re.sub(r'[\d,.\s%éàa-zA-Z]', '', ligne_test)) == 0:
            chiffres = len(re.findall(r'\d', ligne_test))
            lettres = len(re.findall(r'[a-zA-Zàâäéèêëïîôöùûü]', ligne_test))
            if chiffres > 0 and lettres < chiffres:
                continue
        lignes_gardees.append(ligne)

    texte_filtre = '\n'.join(lignes_gardees)

    reduction = len(texte) - len(texte_filtre)
    if reduction > 0:
        print(f"   🧹 Filtrage statistique : {reduction} caractères de tableaux retirés")

    return texte_filtre


# ── 5. Découper intelligemment (version robuste) ────────────────
def decouper_en_sections(
    texte: str,
    taille_max: int = 12000,
    taille_min_fusion: int = 2000,
    max_sections: int = 8,
) -> list[str]:
    texte = (texte or "").strip()
    if not texte:
        return []

    sections = _decouper_par_reperes(texte)

    if not _decoupe_est_coherente(sections):
        sections = subdiviser_section(texte, taille_max)

    sections_calibrees = []
    for s in sections:
        if len(s) > taille_max:
            sections_calibrees.extend(subdiviser_section(s, taille_max))
        else:
            sections_calibrees.append(s)

    sections_calibrees = _fusionner_petites_sections(sections_calibrees, taille_min_fusion, taille_max)

    if len(sections_calibrees) > max_sections:
        sections_calibrees = _echantillonner_sections(sections_calibrees, max_sections)

    if not sections_calibrees:
        sections_calibrees = [texte]

    return sections_calibrees


def _decouper_par_reperes(texte: str) -> list[str]:
    marqueurs = [
        r'chapitre\s+[ivxlcdm\d]+',
        r'partie\s+[ivxlcdm\d]+',
        r'^\s*introduction\s*(générale)?\s*:?\s*$',
        r'^\s*conclusion\s*(générale)?\s*:?\s*$',
    ]
    pattern = '|'.join(f'(?:{m})' for m in marqueurs)

    positions = [0]
    for match in re.finditer(pattern, texte.lower(), flags=re.MULTILINE):
        debut = max(0, match.start() - 2)
        if debut > positions[-1] + 500:
            positions.append(debut)
    positions.append(len(texte))

    sections = []
    for i in range(len(positions) - 1):
        chunk = texte[positions[i]:positions[i + 1]].strip()
        if len(chunk) >= 100:
            sections.append(chunk)

    return sections


def _decoupe_est_coherente(sections: list[str]) -> bool:
    if not sections:
        return False
    if len(sections) > 30:
        return False
    tailles = [len(s) for s in sections]
    if len(sections) > 2 and min(tailles) < 150:
        return False
    return True


def _fusionner_petites_sections(sections: list[str], taille_min: int, taille_max: int) -> list[str]:
    if not sections:
        return sections

    fusionnees = []
    tampon = ""

    for s in sections:
        candidat = f"{tampon}\n\n{s}".strip() if tampon else s
        if len(candidat) <= taille_max:
            tampon = candidat
        else:
            if tampon:
                fusionnees.append(tampon)
            tampon = s

        if len(tampon) >= taille_min:
            fusionnees.append(tampon)
            tampon = ""

    if tampon:
        if fusionnees and len(fusionnees[-1]) + len(tampon) <= taille_max:
            fusionnees[-1] = f"{fusionnees[-1]}\n\n{tampon}"
        else:
            fusionnees.append(tampon)

    return fusionnees


def _echantillonner_sections(sections: list[str], max_sections: int) -> list[str]:
    if len(sections) <= max_sections:
        return sections

    if max_sections == 1:
        return [sections[len(sections) // 2]]

    indices = sorted(set(
        round(i * (len(sections) - 1) / (max_sections - 1))
        for i in range(max_sections)
    ))
    return [sections[i] for i in indices]


def subdiviser_section(texte: str, taille_max: int = 12000) -> list[str]:
    if len(texte) <= taille_max:
        return [texte] if texte.strip() else []

    chunks = []
    debut = 0

    while debut < len(texte):
        fin = debut + taille_max

        if fin >= len(texte):
            chunk = texte[debut:].strip()
            if chunk:
                chunks.append(chunk)
            break

        fin_paragraphe = texte.rfind("\n\n", debut, fin)

        if fin_paragraphe > debut + taille_max * 0.5:
            fin = fin_paragraphe
        else:
            fin_phrase = texte.rfind(". ", debut, fin)
            if fin_phrase > debut + taille_max * 0.3:
                fin = fin_phrase + 1

        chunk = texte[debut:fin].strip()
        if len(chunk) > 100:
            chunks.append(chunk)

        debut = fin

    return chunks


# ── 6. Analyser un seul chunk ───────────────────────────────────
def _parser_json(reponse: str) -> dict | None:
    try:
        debut = reponse.find("{")
        fin = reponse.rfind("}") + 1
        if debut == -1 or fin == 0:
            return None
        return json.loads(reponse[debut:fin])
    except Exception:
        return None


def analyser_chunk(llm, chunk: str, numero: int,
                   total: int, info_langues: dict, max_tentatives: int = 2) -> dict | None:
    langue_principale = info_langues.get("langue_principale", "inconnue")
    langues_secondaires = info_langues.get("langues_secondaires", [])
    langues_sec_str = ", ".join(langues_secondaires) if langues_secondaires else "aucune langue secondaire"
    info = f"Extrait {numero} sur {total}" if total > 1 else "Rapport complet analysé en un seul bloc"

    prompt = PROMPT_LANGUE.format(
        langue_principale=langue_principale,
        langues_secondaires=langues_sec_str,
        info_chunk=info,
        texte=chunk
    )

    derniere_reponse = ""
    for tentative in range(1, max_tentatives + 1):
        derniere_reponse = llm.invoke(prompt)
        resultat = _parser_json(derniere_reponse)

        if resultat is not None and "score" in resultat:
            try:
                resultat["score"] = max(0, min(10, int(resultat["score"])))
            except (TypeError, ValueError):
                resultat["score"] = 5
            return resultat

        if tentative < max_tentatives:
            prompt += "\n\nRappel : réponds UNIQUEMENT avec le JSON demandé, rien d'autre."

    score_match = re.search(r'"score"\s*:\s*(\d+)', derniere_reponse)
    if score_match:
        return {
            "score": max(0, min(10, int(score_match.group(1)))),
            "priorite": "moyenne",
            "nombre_erreurs": 0,
            "erreurs": [],
            "anglicismes": [],
            "style_non_academique": [],
            "resume": "Analyse partielle (réponse mal formée)"
        }

    print(f"   ⚠️  Extrait {numero}/{total} ignoré (réponse invalide)")
    return None


# ── 7. Validation universelle d'un anglicisme ───────────────────
def _retirer_accents(s: str) -> str:
    remplacements = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "à": "a", "â": "a", "ä": "a",
        "ù": "u", "û": "u", "ü": "u",
        "ô": "o", "ö": "o",
        "î": "i", "ï": "i",
        "ç": "c"
    }
    return "".join(remplacements.get(c, c) for c in s)


def est_vrai_anglicisme(entree: dict) -> bool:
    """
    Valide qu'un anglicisme détecté par le modèle est réel.

    CORRECTIF : l'ancienne heuristique de sigle testait
    `mot_original.isalpha()`, ce qui excluait tout mot contenant un "/"
    ou un "-" (ex: "CI/CD") — donc l'exemption sigle ne se déclenchait
    jamais pour ce cas, et le LLM "traduisait" un acronyme technique
    standard. On retire désormais les séparateurs "/" et "-" avant de
    tester si le résultat est un sigle tout en majuscules.
    """
    if not isinstance(entree, dict):
        return False

    mot_original = str(entree.get("mot", "")).strip()
    mot = mot_original.lower()
    suggestion = str(entree.get("suggestion", "")).strip().lower()
    contexte = str(entree.get("contexte", "")).strip().lower()

    if not mot or not suggestion:
        return False

    # Règle — sigle/nom propre explicitement connu (SRTM, SPSS, Excel...)
    if mot in NOMS_PROPRES_SIGLES_CONNUS:
        return False

    # Règle — heuristique générique de sigle : tout en majuscules, court,
    # SANS équivalent français à proprement parler. On retire d'abord les
    # séparateurs "/" et "-" (ex: "CI/CD" -> "CICD") pour que cette
    # exemption s'applique bien aux acronymes composés, pas seulement aux
    # sigles d'un seul bloc.
    mot_sans_separateurs = re.sub(r"[/\-]", "", mot_original)
    if mot_sans_separateurs.isalpha() and mot_sans_separateurs.isupper() and 2 <= len(mot_sans_separateurs) <= 10:
        return False

    # Règle — une suggestion trop "explicative" (parenthèses, "ou équivalent"...)
    if "(" in suggestion or "ou équivalent" in suggestion or "ou un autre" in suggestion:
        return False
    if len(suggestion.split()) > 6:
        return False

    # Règle 2 — ancrage : le mot signalé doit vraiment exister dans le texte
    if contexte and mot not in contexte:
        return False

    # Règle 3 — un mot avec accent est français, pas anglais
    ACCENTS_FRANCAIS = set("éèêëàâùûôîïç")
    if any(c in ACCENTS_FRANCAIS for c in mot):
        return False

    if mot == suggestion:
        return False

    # Règle 4 — validation par dictionnaire français
    if _DICT_FR is not None and mot not in ANGLICISMES_CONNUS_PRIORITAIRES:
        premier_mot = mot.split()[0] if mot.split() else mot
        if premier_mot in _DICT_FR:
            return False

    # Règle 5 — la suggestion doit être un vrai mot français, pas inventé
    if _DICT_FR is not None:
        premier_mot_sug_brut = suggestion.split()[0] if suggestion.split() else suggestion
        if premier_mot_sug_brut not in _DICT_FR:
            return False

    # Règle 6/7 — mot et suggestion ne doivent pas être la même racine
    mot_norm = _retirer_accents(mot).rstrip("s")
    sug_norm = _retirer_accents(suggestion)
    mots_suggestion = sug_norm.split()
    if not mots_suggestion:
        return False
    premier_mot_sug = mots_suggestion[0].rstrip("s")

    if mot_norm == premier_mot_sug or mot_norm in mots_suggestion:
        return False

    return True


def formater_anglicisme(entree: dict) -> str:
    mot = entree.get("mot", "?")
    suggestion = entree.get("suggestion", "?")
    contexte = entree.get("contexte", "")
    return f'"{mot}" → utiliser "{suggestion}" | Contexte : {contexte[:80]}'


def _cite_un_connecteur_toujours_correct(texte: str) -> bool:
    t = texte.lower()
    for mot in CONNECTEURS_TOUJOURS_CORRECTS:
        if f"'{mot}'" in t or f'"{mot}"' in t or f"mot {mot}" in t or f"terme {mot}" in t:
            return True
    return False


def _est_auto_contradictoire(texte: str) -> bool:
    texte_lower = texte.lower()
    if any(phrase in texte_lower for phrase in PHRASES_AUTO_CONTRADICTION):
        return True
    if any(expr in texte_lower for expr in EXPRESSIONS_ACCEPTEES):
        return True
    if _cite_un_connecteur_toujours_correct(texte):
        return True
    return False


def _est_titre_ou_sommaire(texte: str) -> bool:
    t = texte.strip()
    if not t:
        return True

    if re.search(r'[.\-_]{3,}\s*\d*\s*$', t):
        return True

    if re.match(
        r'^(chapitre|section|partie|sommaire|table des mati[eè]res|'
        r'introduction( g[eé]n[eé]rale)?|conclusion( g[eé]n[eé]rale)?|'
        r'bibliographie|annexe|r[eé]sum[eé]|abstract|tableau|figure)\b',
        t, re.IGNORECASE
    ) and len(t) < 120:
        return True

    lettres = [c for c in t if c.isalpha()]
    if lettres and len(t) < 100:
        ratio_majuscules = sum(1 for c in lettres if c.isupper()) / len(lettres)
        if ratio_majuscules > 0.8:
            return True

    return False


def est_vraie_erreur(entree: dict, texte_source: str = "") -> bool:
    if not isinstance(entree, dict):
        return False

    citation = str(entree.get("citation", "")).strip()
    correction = str(entree.get("correction", "")).strip()
    explication = str(entree.get("explication", "")).strip()

    if not citation:
        return False

    if texte_source and citation.lower() not in texte_source.lower():
        return False

    if _est_titre_ou_sommaire(citation):
        return False

    if _est_auto_contradictoire(citation) or _est_auto_contradictoire(explication):
        return False

    if correction and correction.strip().lower() == citation.strip().lower():
        return False

    return True


def formater_erreur(entree: dict) -> str:
    citation = entree.get("citation", "?")
    explication = entree.get("explication", "")
    correction = entree.get("correction", "")

    base = f'"{citation[:120]}"'
    if explication:
        base += f' — {explication}'
    if correction and correction.strip().lower() != citation.strip().lower():
        base += f' → "{correction[:120]}"'
    return base


def est_vrai_style(entree: dict, texte_source: str = "") -> bool:
    if not isinstance(entree, dict):
        return False

    citation = str(entree.get("citation", "")).strip()
    raison = str(entree.get("raison", "")).strip()
    reformulation = str(entree.get("reformulation", "")).strip()

    if not citation:
        return False

    if texte_source and citation.lower() not in texte_source.lower():
        return False

    if _est_titre_ou_sommaire(citation):
        return False

    if _est_auto_contradictoire(citation) or _est_auto_contradictoire(raison):
        return False

    if reformulation and reformulation.strip().lower() == citation.strip().lower():
        return False

    return True


def formater_style(entree: dict) -> str:
    citation = entree.get("citation", "?")
    raison = entree.get("raison", "")
    reformulation = entree.get("reformulation", "")

    base = f'"{citation[:120]}"'
    if raison:
        base += f' — {raison}'
    if reformulation and reformulation.strip().lower() != citation.strip().lower():
        base += f' → "{reformulation[:120]}"'
    return base


# ── 7bis. Filet de sécurité DÉTERMINISTE (regex) ─────────────────
_MOTIF_SE_QUI_QUE = re.compile(r"\bse\s+(qui|que)\b", re.IGNORECASE)

_PLURIEL_VERBES_3E_PERSONNE = {
    "peut": "peuvent", "doit": "doivent", "fait": "font", "va": "vont",
    "veut": "veulent", "dit": "disent", "prend": "prennent",
    "vient": "viennent", "sait": "savent", "voit": "voient",
    "permet": "permettent", "reste": "restent", "semble": "semblent",
    "paraît": "paraissent", "possède": "possèdent", "contient": "contiennent",
    "présente": "présentent", "propose": "proposent", "offre": "offrent",
    "assure": "assurent", "garantit": "garantissent",
}
_MOTIF_ACCORD_SUJET_VERBE = re.compile(
    r"\b(les|des|ces|nos|vos|leurs)\s+(\w+s)\s+("
    + "|".join(re.escape(v) for v in _PLURIEL_VERBES_3E_PERSONNE)
    + r")\b",
    re.IGNORECASE,
)


def _est_en_debut_de_phrase(texte: str, position: int) -> bool:
    avant = texte[:position]
    derniere_frontiere = 0
    for m in re.finditer(r'[.!?]\s+|\n\s*\n', avant):
        derniere_frontiere = m.end()
    intervalle = avant[derniere_frontiere:]
    return intervalle.strip() == ""


def _extraire_contexte(texte: str, debut: int, fin: int, marge: int = 60) -> str:
    debut_fenetre = max(0, debut - marge)
    fin_fenetre = min(len(texte), fin + marge)
    fragment = texte[debut_fenetre:fin_fenetre].strip()

    if debut_fenetre > 0:
        premier_espace = fragment.find(" ")
        if premier_espace != -1:
            fragment = fragment[premier_espace + 1:]
    if fin_fenetre < len(texte):
        dernier_espace = fragment.rfind(" ")
        if dernier_espace != -1:
            fragment = fragment[:dernier_espace]

    return fragment.strip()


def detecter_fautes_deterministes(texte: str) -> list[str]:
    if not texte:
        return []

    resultats = []

    for m in _MOTIF_SE_QUI_QUE.finditer(texte):
        citation = _extraire_contexte(texte, m.start(), m.end())
        mot_fautif = m.group(0)
        correction_mot = re.sub(r"^se\b", "ce", mot_fautif, flags=re.IGNORECASE)
        citation_corrigee = citation.replace(mot_fautif, correction_mot, 1)
        resultats.append(
            f'"{citation[:120]}" — confusion homophone "se"/"ce" : "se" est un '
            f'pronom réfléchi, toujours suivi d\'un verbe, jamais de "qui"/"que" '
            f'→ "{citation_corrigee[:120]}"'
        )

    for m in _MOTIF_ACCORD_SUJET_VERBE.finditer(texte):
        if not _est_en_debut_de_phrase(texte, m.start()):
            continue
        verbe_singulier = m.group(3)
        verbe_pluriel = _PLURIEL_VERBES_3E_PERSONNE.get(verbe_singulier.lower())
        if not verbe_pluriel:
            continue
        citation = _extraire_contexte(texte, m.start(), m.end())
        citation_corrigee = re.sub(
            r"\b" + re.escape(verbe_singulier) + r"\b",
            verbe_pluriel, citation, count=1, flags=re.IGNORECASE
        )
        resultats.append(
            f'"{citation[:120]}" — accord sujet-verbe incorrect : sujet pluriel '
            f'("{m.group(1)} {m.group(2)}") suivi d\'un verbe au singulier '
            f'("{verbe_singulier}") → "{citation_corrigee[:120]}"'
        )

    return resultats


def detecter_anglicismes_deterministes(texte: str) -> list[str]:
    if not texte:
        return []

    resultats = []
    for mot, suggestion in SUGGESTIONS_ANGLICISMES_CONNUS.items():
        motif = re.compile(r'\b' + re.escape(mot) + r's?\b', re.IGNORECASE)
        m = motif.search(texte)
        if not m:
            continue
        contexte = _extraire_contexte(texte, m.start(), m.end(), marge=60)
        resultats.append(
            f'"{m.group(0)}" → utiliser "{suggestion}" | Contexte : {contexte[:80]}'
        )
    return resultats


# ── 8. Fusionner les résultats en UNE note globale ───────────────
def fusionner_resultats(resultats: list[dict], chunks: list[str]) -> dict:
    scores_ponderes = []
    poids_total = 0
    toutes_erreurs = []
    tous_anglicismes = []
    tous_styles = []

    for i, r in enumerate(resultats):
        if r is None:
            continue

        poids = len(chunks[i])
        scores_ponderes.append(r.get("score", 5) * poids)
        poids_total += poids

        texte_source = chunks[i] if i < len(chunks) else ""

        for e in r.get("erreurs", []):
            if isinstance(e, dict):
                if not est_vraie_erreur(e, texte_source):
                    continue
                texte_formate = formater_erreur(e)
            elif isinstance(e, str) and e.strip():
                if _est_auto_contradictoire(e) or _est_titre_ou_sommaire(e):
                    continue
                texte_formate = e
            else:
                continue

            if not any(texte_formate[:40] in ex for ex in toutes_erreurs):
                toutes_erreurs.append(texte_formate)

        for a in r.get("anglicismes", []):
            if not est_vrai_anglicisme(a):
                continue
            texte_formate = formater_anglicisme(a)
            if texte_formate.lower() not in [x.lower() for x in tous_anglicismes]:
                tous_anglicismes.append(texte_formate)

        for s in r.get("style_non_academique", []):
            if isinstance(s, dict):
                if not est_vrai_style(s, texte_source):
                    continue
                texte_formate = formater_style(s)
            elif isinstance(s, str) and s.strip():
                if _est_auto_contradictoire(s) or _est_titre_ou_sommaire(s):
                    continue
                texte_formate = s
            else:
                continue

            if texte_formate.lower() not in [x.lower() for x in tous_styles]:
                tous_styles.append(texte_formate)

    nb_chunks_valides = len([r for r in resultats if r is not None])

    if poids_total == 0 or nb_chunks_valides == 0:
        return {
            "score": 5,
            "priorite": "moyenne",
            "nombre_erreurs": 0,
            "erreurs": [],
            "anglicismes": [],
            "style_non_academique": [],
            "resume": "Analyse impossible (aucune section exploitable) — note neutre attribuée par défaut"
        }

    score_final = round(sum(scores_ponderes) / poids_total)
    score_final = max(0, min(10, score_final))

    if score_final < 5:
        priorite = "haute"
    elif score_final <= 7:
        priorite = "moyenne"
    else:
        priorite = "basse"

    resume = (
        f"Note globale de qualité linguistique : {score_final}/10 "
        f"(calculée sur {nb_chunks_valides} "
        f"{'section analysée' if nb_chunks_valides == 1 else 'sections analysées'})"
    )

    return {
        "score": score_final,
        "priorite": priorite,
        "nombre_erreurs": len(toutes_erreurs),
        "erreurs": toutes_erreurs[:10],
        "anglicismes": tous_anglicismes[:10],
        "style_non_academique": tous_styles[:10],
        "resume": resume
    }


# ── 9. Fonction principale ──────────────────────────────────────
def analyser_langue(texte_rapport: str) -> ResultatLangue:
    print("🔍 Agent langue — démarrage...")

    if not texte_rapport or not texte_rapport.strip():
        print("   ⚠️  Rapport vide → analyse impossible")
        return ResultatLangue(**fusionner_resultats([], []))

    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_TOKENS
    )

    info_langues = detecter_langues(llm, texte_rapport)

    print("🔍 Extraction du contenu principal...")
    contenu = extraire_contenu_principal(texte_rapport)

    print("🔍 Filtrage des tableaux statistiques...")
    contenu = filtrer_contenu_statistique(contenu)

    print("🔍 Détections déterministes (regex) supplémentaires...")
    erreurs_deterministes = detecter_fautes_deterministes(contenu)
    if erreurs_deterministes:
        print(f"   🎯 {len(erreurs_deterministes)} faute(s) mécanique(s) détectée(s) "
              f"par le filet déterministe (indépendant du LLM).")

    anglicismes_deterministes = detecter_anglicismes_deterministes(contenu)
    if anglicismes_deterministes:
        print(f"   🎯 {len(anglicismes_deterministes)} anglicisme(s) connu(s) détecté(s) "
              f"par le filet déterministe (indépendant du LLM).")

    print("🔍 Découpage par sections du rapport...")
    chunks = decouper_en_sections(contenu)
    print(f"   📑 {len(chunks)} section(s) retenue(s) pour l'analyse")

    resultats = []
    for i, chunk in enumerate(chunks, 1):
        print(f"   🔎 Analyse section {i}/{len(chunks)}...")
        try:
            r = analyser_chunk(llm, chunk, i, len(chunks), info_langues)
        except Exception as e:
            print(f"   ⚠️  Erreur sur la section {i}/{len(chunks)} : {e}")
            r = None
        resultats.append(r)

    print("📥 Calcul de la note globale...")
    donnees = fusionner_resultats(resultats, chunks)

    if erreurs_deterministes:
        erreurs_fusionnees = list(erreurs_deterministes)
        for e in donnees["erreurs"]:
            deja_presente = any(
                e[:40].lower() in ex.lower() or ex[:40].lower() in e.lower()
                for ex in erreurs_fusionnees
            )
            if not deja_presente:
                erreurs_fusionnees.append(e)
        donnees["erreurs"] = erreurs_fusionnees[:10]
        donnees["nombre_erreurs"] = len(donnees["erreurs"])

    if anglicismes_deterministes:
        anglicismes_fusionnes = list(anglicismes_deterministes)
        for a in donnees["anglicismes"]:
            deja_presente = any(
                a[:20].lower() in ax.lower() or ax[:20].lower() in a.lower()
                for ax in anglicismes_fusionnes
            )
            if not deja_presente:
                anglicismes_fusionnes.append(a)
        donnees["anglicismes"] = anglicismes_fusionnes[:10]

    print(f"   🎯 {donnees['resume']}")

    return ResultatLangue(**donnees)


# ── 10. Test direct ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_langue(texte)

    print("\n" + "=" * 50)
    print("📊 RÉSULTAT DE L'AGENT LANGUE")
    print("=" * 50)
    print(f"🎯 Score        : {resultat.score}/10")
    print(f"⚡ Priorité     : {resultat.priorite}")
    print(f"❌ Nb problèmes : {resultat.nombre_erreurs}")
    print(f"📝 Résumé       : {resultat.resume}")

    print("\n🔎 Problèmes détectés :")
    if resultat.erreurs:
        for i, e in enumerate(resultat.erreurs, 1):
            print(f"   {i}. {e}")
    else:
        print("   ✅ Aucun problème !")

    print("\n🇬🇧 Anglicismes :")
    if resultat.anglicismes:
        for a in resultat.anglicismes:
            print(f"   ⚠️  {a}")
    else:
        print("   ✅ Aucun anglicisme !")

    print("\n📢 Style non académique :")
    if resultat.style_non_academique:
        for s in resultat.style_non_academique:
            print(f"   ⚠️  {s}")
    else:
        print("   ✅ Style correct !")