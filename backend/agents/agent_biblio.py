from langchain_ollama import OllamaLLM
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from pydantic import BaseModel
from utils import rag
from utils import verification_liens
import json
import re

# ── 1. Le modèle de sortie structurée ──────────────────────────
class ResultatBiblio(BaseModel):
    score: int                  # note sur 10
    priorite: str               # "haute", "moyenne" ou "basse"
    nombre_erreurs: int         # combien d'erreurs trouvées
    erreurs: list[str]          # liste des erreurs détectées
    resume: str                 # résumé en une phrase

# ── 2. Le prompt spécialisé (avec emplacement pour le contexte RAG) ──
PROMPT_BIBLIO = """
Tu es un expert en bibliographie académique.
Analyse la section bibliographie de ce rapport PFE.

Vérifie ces points précis :
- Les références ont-elles un format cohérent (auteur, titre, année, source) ? Cite l'exemple précis de la référence en défaut, et indique le format corrigé exact à utiliser à la place.
- Concernant l'ACCESSIBILITÉ des liens : NE JUGE JAMAIS toi-même si un lien "fonctionne"
  ou est "cassé" — tu ne peux pas le savoir en lisant du texte. Un résultat de
  VÉRIFICATION RÉELLE (faite par un outil, pas par toi) est fourni ci-dessous :
  base-toi UNIQUEMENT dessus pour ce point.
  S'IL Y A des liens internet dans la bibliographie : ont-ils une date de dernière consultation ?
  Si la bibliographie ne contient AUCUN lien internet (aucune URL, aucun site web cité), ignore
  complètement ce point — ne le mentionne pas dans les erreurs.
- Y a-t-il des doublons ? Cite les deux entrées concernées, et précise laquelle garder et laquelle supprimer.
- Les sources sont-elles fiables (pas de Wikipedia, blogs personnels) ? Si oui, propose une source académique de remplacement pour ce même sujet.
- Les références sont-elles récentes (après 2015 de préférence) ? Les sources théoriques
  fondatrices et largement citées dans leur domaine (comme Maslow, Herzberg, Parasuraman,
  ou tout autre auteur dont le travail est un point de référence classique du sujet — pas
  seulement les noms cités ici en exemple) restent acceptables même anciennes.

RÈGLE ABSOLUE — CHAQUE ERREUR DOIT AVOIR UNE SOLUTION CONCRÈTE :
il ne suffit jamais de constater un problème, tu dois TOUJOURS donner la
correction exacte et actionnable qui va avec, comme le ferait un vrai
correcteur académique professionnel. N'écris jamais une solution vague
du type "à corriger" ou "à vérifier" — donne la valeur, le format ou
l'action précise à appliquer. Chaque string de la liste "erreurs" DOIT
suivre EXACTEMENT ce format, sans exception :
"<description précise du problème avec citation exacte de la référence en défaut> → Solution : <correction concrète et actionnable>"
{regles_rag}
IMPORTANT : si des règles de référence sont fournies ci-dessus, base ton
évaluation du FORMAT sur ces règles précises plutôt que sur ta seule
mémoire de la norme — cite la règle violée quand tu signales une erreur.

RÉSULTAT DE LA VÉRIFICATION AUTOMATIQUE DES LIENS (faite par un outil réseau réel, pas par toi) :
{resultat_verification_liens}

RÈGLE STRICTE : n'écris JAMAIS "ce lien ne fonctionne pas / n'est pas accessible / est cassé"
sauf pour une URL listée ci-dessus comme "❌ INACCESSIBLE". N'invente aucun jugement
d'accessibilité de ta propre initiative — tu n'as aucun moyen de le vérifier toi-même.

Voici le texte du rapport :
{texte}

Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni après :
{{
    "score": <nombre entier entre 0 et 10>,
    "priorite": <"haute" si score < 5, "moyenne" si score entre 5 et 7, "basse" si score > 7>,
    "nombre_erreurs": <nombre entier>,
    "erreurs": [<liste de strings, CHAQUE string au format EXACT "<problème avec citation exacte> → Solution : <correction concrète et actionnable>", jamais un problème seul sans sa solution>],
    "resume": <une seule phrase résumant l'état de la bibliographie>
}}
"""

RAG_COLLECTION = "biblio_apa7"

TAILLE_MAX_SECTION_BIBLIO = 20000  # plafond pour ne pas envoyer un rapport entier au LLM


def _extraire_section_bibliographie(texte_rapport: str, taille_max: int = TAILLE_MAX_SECTION_BIBLIO) -> str:
    """
    Extrait le texte à partir du titre "Bibliographie"/"Bibliography" (ou
    "Webographie"/"Webography"/"Références"/"Works cited") jusqu'à la fin
    du document, plutôt que de prendre aveuglément les N derniers
    caractères du RAPPORT ENTIER.

    Pourquoi c'est nécessaire : sur un rapport long (thèse de 70+ pages),
    texte_rapport[-8000:] peut ne couvrir qu'une partie de la Webographie
    et TRONQUER le début de la Bibliographie (les toutes premières
    références) — le LLM analyse alors une liste de références coupée et
    incohérente, ce qui peut suffire à lui faire halluciner des problèmes
    de format qui n'existent pas réellement.

    Ne cherche le titre que dans la seconde moitié du document, pour
    éviter de confondre une mention du mot dans la table des matières
    (ex: "Bibliography . . . . . . . . . 68") avec le vrai titre de
    section — la table des matières est toujours suivie de pointillés ou
    d'un numéro de page sur la même ligne, donc `$` (fin de ligne) juste
    après le mot ne matche pas ce cas.
    """
    motifs = [
        r'^\s*bibliograph(?:y|ie)\s*$',
        r'^\s*webograph(?:y|ie)\s*$',
        r'^\s*r[ée]f[ée]rences?\s*$',
        r'^\s*works?\s+cited\s*$',
    ]
    pattern = '|'.join(f'(?:{m})' for m in motifs)

    seuil = len(texte_rapport) * 0.5  # la biblio est presque toujours dans la 2e moitié du rapport
    matches = [
        m for m in re.finditer(pattern, texte_rapport, re.IGNORECASE | re.MULTILINE)
        if m.start() >= seuil
    ]

    if matches:
        debut = matches[0].start()
        section = texte_rapport[debut:]
        if len(section) > taille_max:
            section = section[:taille_max]
        return section

    print("   ⚠️  Section Bibliographie/Webographie introuvable par titre — "
          "repli sur les derniers caractères du document (moins fiable sur un long rapport).")
    return texte_rapport[-8000:]


def _contient_annee(texte: str) -> bool:
    """Détecte une année (1900-2099) dans un texte, entre parenthèses ou non."""
    return bool(re.search(r'\((?:19|20)\d{2}\)|\b(?:19|20)\d{2}\b', texte))


def _contient_source(texte: str) -> bool:
    """Détecte des indices qu'une source/éditeur est bien présente dans la citation."""
    return bool(re.search(r'journal|revue|éditeur|edition|press|university|vol\.|pp\.', texte, re.IGNORECASE))


def _est_auto_contradictoire_biblio(erreur: str) -> bool:
    """
    Rejette une erreur bibliographique qui se contredit elle-même :
    - elle affirme "aucune année"/"aucune source" alors que la citation
      collée dans le même texte en contient une,
    - elle propose une classification hasardeuse marquée d'un "?"
      (ex: "(Wikipedia ?)"), signe que le modèle devine sans base.
    Même logique que le filtre d'auto-contradiction de agent_langue.py.
    """
    e_lower = erreur.lower()

    if "aucune année" in e_lower and _contient_annee(erreur):
        return True
    if "aucune source" in e_lower and _contient_source(erreur):
        return True
    if re.search(r'\([^)]*\?\)', erreur):
        return True

    return False


def _extraire_parenthese_finale(texte: str) -> str:
    """
    Extrait le contenu entre la première parenthèse ouvrante et la
    dernière parenthèse fermante de la phrase. Prend la première/dernière
    plutôt qu'une regex sans parenthèses imbriquées, car une citation
    contient souvent elle-même une année entre parenthèses, ex:
    "(Dupont, P. (2005). Titre...)".
    """
    texte = texte.strip()
    debut = texte.find('(')
    fin = texte.rfind(')')
    if debut == -1 or fin == -1 or fin <= debut:
        return ""
    return texte[debut + 1:fin]


# Auteurs théoriques fondateurs cités en exemple dans le prompt comme
# "restant acceptables même anciens" — même liste que celle donnée au LLM,
# pour que le filtre Python fasse respecter par le code ce que le prompt
# demande déjà en texte (le LLM ne suit pas toujours cette consigne).
AUTEURS_CLASSIQUES = [
    "maslow", "herzberg", "parasuraman", "zeithaml", "berry",
    "porter", "kotler", "mintzberg", "taylor", "fayol",
    "hofstede", "vroom", "mcgregor", "mcclelland", "adams",
]


def _est_auteur_classique_signale_a_tort(erreur: str) -> bool:
    """
    Rejette une erreur de type "référence pas assez récente" quand la
    citation visée mentionne un auteur théorique fondateur (voir
    AUTEURS_CLASSIQUES) — le prompt demande explicitement au LLM de ne
    pas signaler ces auteurs comme trop anciens, mais rien ne garantit
    qu'il respecte cette consigne à chaque run. Ce filtre fait respecter
    la règle de façon déterministe, comme un filet de sécurité.
    Ne s'applique qu'aux reproches de récence (pas aux doublons/format/
    fiabilité, où citer un auteur classique n'est pas hors-sujet).
    """
    e_lower = erreur.lower()
    concerne_recence = any(m in e_lower for m in ["récent", "ancienne", "ancien"])
    if not concerne_recence:
        return False

    return any(auteur in e_lower for auteur in AUTEURS_CLASSIQUES)


def _est_reproche_fantome(erreur: str, texte_source: str) -> bool:
    """
    Rejette un reproche de format/fiabilité vide ou non ancré :
    - la citation donnée en exemple n'apparaît pas réellement dans le
      texte de la bibliographie (réponse générique inventée plutôt
      qu'un vrai exemple tiré du rapport),
    - OU le reproche ne précise aucun défaut concret (pas de "sans
      année", "manque", etc.) alors que la citation citée contient
      déjà elle-même une année et une source visibles.
    Ne s'applique qu'aux reproches de format/fiabilité : les doublons
    et la récence citent des références réelles entre parenthèses à
    titre d'annotation, pas de défaut à vérifier de la même façon.
    """
    e_lower = erreur.lower()
    concerne_format_ou_fiabilite = "format" in e_lower or "fiable" in e_lower
    if not concerne_format_ou_fiabilite:
        return False

    citation = _extraire_parenthese_finale(erreur)
    if not citation:
        return False

    fragment = citation[:40].strip().lower()
    if fragment and fragment not in texte_source.lower():
        return True

    mots_defaut_concret = [
        "sans année", "sans auteur", "sans date", "sans titre",
        "sans source", "sans éditeur", "manque", "absence de",
        "incomplet", "incomplète", "manquant", "manquante",
    ]
    a_un_defaut_precis = any(m in e_lower for m in mots_defaut_concret)

    if not a_un_defaut_precis and _contient_annee(citation) and _contient_source(citation):
        return True

    return False


def _est_jugement_accessibilite_non_confirme(erreur: str, urls_cassees: list[str]) -> bool:
    """
    Rejette toute erreur qui affirme qu'un lien est cassé / inaccessible /
    ne fonctionne pas, SAUF si elle correspond réellement à une URL
    confirmée inaccessible par la vérification HTTP réelle
    (utils/verification_liens.py) — empêche le LLM de deviner ce qu'il
    ne peut pas savoir en lisant seulement du texte (voir le cas observé :
    "certains liens sont incorrects ou non fonctionnels", sans qu'aucune
    vérification réelle n'ait eu lieu).

    Inclut désormais le mot brut "inaccessible" seul (ex: "INACCESSIBLE
    → Solution : ...") : un cas réel a montré le LLM produire un jugement
    d'accessibilité SANS même citer d'URL, qui passait entre les mailles
    de l'ancienne liste de motifs (celle-ci ne cherchait que des tournures
    précises comme "n'est pas accessible", jamais le mot seul).
    """
    e_lower = erreur.lower()
    mots_accessibilite = [
        "inaccessible", "n'est pas accessible", "pas accessibles", "non accessible",
        "ne fonctionne pas", "non fonctionnel", "lien cassé", "lien mort",
        "incorrect ou non fonctionnel", "lien brisé", "liens sont incorrects",
        "code http 4", "code http 5", "erreur 404", "erreur 403", "erreur 500",
    ]
    concerne_accessibilite = any(m in e_lower for m in mots_accessibilite)
    if not concerne_accessibilite:
        return False  # ne concerne pas l'accessibilité -> pas rejeté par CE filtre

    # Concerne l'accessibilité : n'est confirmé QUE si l'erreur cite une
    # vraie URL ET que cette URL fait partie des liens réellement
    # confirmés cassés par la vérification HTTP. Une erreur qui ne cite
    # AUCUNE URL du tout (cas observé : "INACCESSIBLE" seul, sans lien)
    # est automatiquement rejetée ici, puisqu'aucune url de urls_cassees
    # ne peut alors être "dans" une chaîne qui n'en contient aucune.
    return not any(url in erreur for url in urls_cassees)


# Poids retiré à la note sur 10 selon la catégorie de l'erreur — reflète
# la gravité réelle plutôt que de compter chaque erreur de façon identique.
# Ordre important : la première catégorie qui matche dans la liste est
# retenue. "wikipedia"/"blog" (preuve concrète de non-fiabilité) et
# "consultation"/"lien" (règle précise sur la date) sont placés AVANT le
# mot générique "fiable" seul — sinon une erreur qui dit "les sources ne
# sont pas fiables... URL sans date de consultation" est classée comme
# un vrai problème de fiabilité (2.5) alors que le seul défaut réel est
# l'absence de date de consultation (0.5), simplement parce que le mot
# "fiable" apparaît dans la phrase du LLM avant les mots plus précis.
POIDS_PAR_CATEGORIE = [
    (["wikipedia", "blog"], 2.5),
    (["lien inaccessible", "lien cassé", "inaccessible"], 1.5),  # confirmé par vérif réelle
    (["consultation", "dernière consultation"], 0.5),
    (["lien internet", "url"], 0.5),
    (["fiable"], 2.5),
    (["format", "incohérent"], 1.5),
    (["récent", "ancienne", "ancien"], 1.0),
    (["doublon"], 1.0),
]


def _poids_erreur(erreur: str) -> float:
    """Détermine le poids (gravité) d'une erreur bibliographique selon sa catégorie."""
    e_lower = erreur.lower()
    for mots_cles, poids in POIDS_PAR_CATEGORIE:
        if any(m in e_lower for m in mots_cles):
            return poids
    return 1.0  # poids par défaut si la catégorie n'est pas reconnue


def _recalculer_score_et_resume(erreurs_filtrees: list) -> tuple:
    """
    Recalcule score/priorité/résumé de façon déterministe à partir des
    erreurs qui ont survécu au filtrage, pondérées par leur gravité
    (voir POIDS_PAR_CATEGORIE) plutôt qu'en comptant chaque erreur de
    façon identique. Nécessaire car le score produit par le modèle est
    basé sur SA liste d'erreurs d'origine — si on en retire certaines
    comme fausses alertes après coup, le score reste périmé si on ne
    le recalcule pas.
    """
    n = len(erreurs_filtrees)
    penalite_totale = sum(_poids_erreur(str(e)) for e in erreurs_filtrees)
    score = max(0, min(10, round(10 - penalite_totale)))

    if score < 5:
        priorite = "haute"
    elif score <= 7:
        priorite = "moyenne"
    else:
        priorite = "basse"

    if n == 0:
        resume = "Aucun problème bibliographique confirmé après vérification."
    else:
        resume = f"{n} problème(s) bibliographique(s) confirmé(s) après vérification."

    return score, priorite, resume


# ── 3. La fonction principale de l'agent ────────────────────────
def analyser_bibliographie(texte_rapport: str) -> ResultatBiblio:
    """
    Prend le texte complet du rapport et analyse sa bibliographie.
    Interroge d'abord la base documentaire (RAG) avec le texte de la
    bibliographie elle-même comme requête : seules les règles de format
    pertinentes pour les TYPES de références réellement présentes dans
    ce rapport (livre, site web, thèse...) sont injectées dans le prompt,
    plutôt que de charger tout le corpus à chaque fois.
    Vérifie aussi réellement (HTTP) l'accessibilité des liens cités,
    plutôt que de laisser le LLM deviner.
    Retourne un ResultatBiblio structuré.
    """
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_TOKENS
    )

    texte_biblio = _extraire_section_bibliographie(texte_rapport)
    print(f"   📑 Section bibliographie/webographie extraite : {len(texte_biblio)} caractères "
          f"(sur {len(texte_rapport)} au total dans le rapport).")

    print("📚 Recherche des règles de format pertinentes (RAG)...")
    chunks_pertinents = rag.rechercher(RAG_COLLECTION, texte_biblio, k=5)
    regles_rag = rag.formater_contexte_rag(
        chunks_pertinents,
        titre="RÈGLES DE FORMAT APA 7 PERTINENTES POUR CE RAPPORT"
    )
    if chunks_pertinents:
        print(f"   ✅ {len(chunks_pertinents)} règle(s) de référence injectée(s)")
    else:
        print("   ⚠️  Aucune règle trouvée — l'agent analysera sans base documentaire "
              "(as-tu lancé `python -m scripts.ingest_biblio` ?)")

    print("🔗 Vérification réelle de l'accessibilité des liens...")
    urls_trouvees = verification_liens.extraire_urls(texte_biblio)
    resultats_verif = verification_liens.verifier_urls(urls_trouvees)
    urls_cassees = verification_liens.urls_confirmees_inaccessibles(resultats_verif)
    resultat_verification_liens_txt = verification_liens.formater_resultats_verification(resultats_verif)

    if urls_trouvees:
        print(f"   🔎 {len(urls_trouvees)} lien(s) détecté(s), "
              f"{len(urls_cassees)} confirmé(s) inaccessible(s).")
    else:
        print("   ℹ️  Aucun lien détecté dans la bibliographie.")

    print("🔍 Agent bibliographie en cours d'analyse...")

    prompt_final = PROMPT_BIBLIO.format(
        texte=texte_biblio,
        regles_rag=regles_rag,
        resultat_verification_liens=resultat_verification_liens_txt,
    )
    reponse_brute = llm.invoke(prompt_final)

    print("📥 Réponse reçue, parsing JSON...")

    try:
        debut = reponse_brute.find("{")
        fin = reponse_brute.rfind("}") + 1
        json_propre = reponse_brute[debut:fin]

        donnees = json.loads(json_propre)

        # Filtre déterministe : rejette toute mention de "lien internet / date de
        # consultation" si la bibliographie ne contient en réalité aucune URL.
        # Corrige un biais du modèle qui répond littéralement à la question du
        # prompt même quand elle ne s'applique pas — indépendant de la qualité
        # du prompt ou du modèle utilisé.
        contient_un_lien = bool(re.search(r'https?://|www\.', texte_biblio, re.IGNORECASE))
        erreurs_filtrees = []
        for e in donnees.get("erreurs", []):
            e_lower = str(e).lower()
            if not contient_un_lien and any(mot in e_lower for mot in ["lien internet", "consultation", "url", "site web"]):
                continue
            if _est_auto_contradictoire_biblio(str(e)):
                continue
            if _est_reproche_fantome(str(e), texte_biblio):
                continue
            if _est_auteur_classique_signale_a_tort(str(e)):
                continue
            if _est_jugement_accessibilite_non_confirme(str(e), urls_cassees):
                continue
            erreurs_filtrees.append(e)

        nb_rejetees = len(donnees.get("erreurs", [])) - len(erreurs_filtrees)
        if nb_rejetees:
            print(f"   🧹 {nb_rejetees} fausse(s) alerte(s) retirée(s) (auto-contradiction, "
                  f"hors-sujet, ou accessibilité non confirmée par vérification réelle)")

        # Ajout déterministe : chaque lien confirmé cassé par la vérification
        # réelle est signalé, QUE le LLM l'ait mentionné ou non — on ne
        # dépend plus de sa capacité à le remarquer dans le texte.
        for url in urls_cassees:
            message = (
                f"Lien inaccessible (vérifié automatiquement) : {url} → "
                f"Solution : vérifie si l'URL a changé (rechercher le nouveau lien via le "
                f"titre de la page), remplace la référence par une source équivalente encore "
                f"active, ou retire cette entrée de la bibliographie si aucune alternative fiable n'existe."
            )
            if not any(url in e for e in erreurs_filtrees):
                erreurs_filtrees.append(message)

        donnees["erreurs"] = erreurs_filtrees
        donnees["nombre_erreurs"] = len(erreurs_filtrees)

        score, priorite, resume = _recalculer_score_et_resume(erreurs_filtrees)
        donnees["score"] = score
        donnees["priorite"] = priorite
        donnees["resume"] = resume

        resultat = ResultatBiblio(**donnees)
        return resultat

    except Exception as e:
        print(f"⚠️ Erreur parsing JSON : {e}")
        print(f"Réponse brute : {reponse_brute}")
        return ResultatBiblio(
            score=0,
            priorite="haute",
            nombre_erreurs=0,
            erreurs=["Erreur d'analyse - réessayer"],
            resume="Impossible d'analyser la bibliographie"
        )


# ── 4. Test direct ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_bibliographie(texte)

    print("\n" + "="*50)
    print("📊 RÉSULTAT DE L'AGENT BIBLIOGRAPHIE")
    print("="*50)
    print(f"🎯 Score        : {resultat.score}/10")
    print(f"⚡ Priorité     : {resultat.priorite}")
    print(f"❌ Nb erreurs   : {resultat.nombre_erreurs}")
    print(f"📝 Résumé       : {resultat.resume}")
    print(f"\n🔎 Erreurs détectées :")
    for i, erreur in enumerate(resultat.erreurs, 1):
        print(f"   {i}. {erreur}")