"""
Agent d'analyse de la STRUCTURE d'un rapport PFE.

Architecture (cohérente avec detection_structure.py et config.py déjà
en place) :
  1. detection_structure.detecter_structure_complete() fait TOUT le
     travail déterministe : présence des sections, numérotation des
     chapitres, détection de l'institution. Aucun LLM là-dedans.
  2. Le LLM n'intervient QUE pour juger la cohérence des transitions
     entre chapitres (extraites par detection_structure.extraire_transitions),
     ce qu'un regex ne peut pas trancher.
  3. Le RAG cherche d'abord une collection propre à l'institution
     détectée ("structure_iset", "structure_isgis"...), et se rabat sur
     "structure_generique" si elle n'existe pas ou est vide — cohérent
     avec ingest_guides_structure.py qui construit une collection par
     sous-dossier de GUIDES_DIR.
  4. Le score est calculé en Python à partir de POIDS_SECTIONS_STRUCTURE
     (config.py) — reproductible, jamais inventé par le LLM.

CORRECTIF : le critère "chapitres_numerotes" prenait en compte
uniquement la PRÉSENCE de chapitres (len(detection.chapitres) > 0),
jamais leur COHÉRENCE (detection.numerotation_coherente) — un rapport
avec une numérotation totalement désordonnée (chapitres hors séquence,
numéros répétés, sauts) pouvait donc obtenir 10/10 sur ce critère. Le
signal numerotation_coherente est maintenant fiable depuis le passage
à detection_structure.py v2 (sommaire comme source de vérité), donc il
est désormais intégré au calcul du score.
"""
import json

from langchain_ollama import OllamaLLM
from pydantic import BaseModel

from config import (
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    RAG_TOP_K, POIDS_SECTIONS_STRUCTURE,
    SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION,
)
from utils import rag
from detection_structure import (
    DetectionStructure, detecter_structure_complete, extraire_transitions,
    detecter_institution,
)

# Utilisé uniquement si NI la collection de l'institution NI la
# collection générique n'ont pu être trouvées (RAG non indexé du tout) —
# dégradation propre plutôt que prompt vide.
EXIGENCES_GENERIQUES = """
Un rapport de PFE doit comporter : une page de garde identifiant
l'institution, l'étudiant et l'encadrant ; un sommaire ; des
remerciements ; un résumé (et éventuellement un abstract) ; une
introduction générale posant la problématique et annonçant le plan ;
des chapitres numérotés de façon continue et cohérente (cadrage, étude
théorique, réalisation) ; une conclusion générale qui reprend les
objectifs et répond à la problématique. Les transitions entre chapitres
doivent former une progression logique, pas une simple juxtaposition.
"""

NOMS_LISIBLES = {
    "page_garde": "page de garde",
    "sommaire": "sommaire / table des matières",
    "resume_abstract": "résumé / abstract",
    "remerciements": "remerciements",
    "introduction": "introduction générale",
    "chapitres_numerotes": "chapitres numérotés",
    "conclusion_generale": "conclusion générale",
}


# ── 1. Modèle de sortie structurée ────────────────────────────────
class ResultatStructure(BaseModel):
    score: int
    priorite: str
    nombre_erreurs: int
    erreurs: list[str]
    sections_manquantes: list[str]
    institution_detectee: str | None
    resume: str


# ── 2. Sélection de la collection RAG selon l'institution ─────────

def _nom_collection_institution(institution: str | None) -> str:
    if institution:
        return f"structure_{institution.lower()}"
    return "structure_generique"


def _recuperer_contexte_rag(institution: str | None, requete: str) -> tuple[str, str]:
    """
    Cherche d'abord dans la collection propre à l'institution détectée
    (ex: "structure_iset"). Si elle n'existe pas ou ne renvoie rien, se
    rabat sur "structure_generique". Retourne (contexte formaté pour le
    prompt, nom de la collection effectivement utilisée ou "" si aucune).
    Dégradation propre à chaque étape, comme rag.rechercher() le fait déjà.
    """
    collection_specifique = _nom_collection_institution(institution)
    chunks = rag.rechercher(collection_specifique, requete, k=RAG_TOP_K)
    collection_utilisee = collection_specifique if chunks else ""

    if not chunks and collection_specifique != "structure_generique":
        chunks = rag.rechercher("structure_generique", requete, k=RAG_TOP_K)
        collection_utilisee = "structure_generique" if chunks else ""

    contexte = rag.formater_contexte_rag(chunks, titre="EXIGENCES STRUCTURELLES DE RÉFÉRENCE")
    if not contexte:
        contexte = rag.formater_contexte_rag([EXIGENCES_GENERIQUES], titre="EXIGENCES GÉNÉRIQUES (repli, RAG non indexé)")

    return contexte, collection_utilisee


# ── 3. Prompt — jugement qualitatif des transitions uniquement ────

PROMPT_TRANSITIONS = """
Tu es un expert en rédaction académique de rapports PFE. La présence
des sections obligatoires a DÉJÀ été vérifiée automatiquement — ne
juge PAS cela. Juge UNIQUEMENT la cohérence des transitions entre
chapitres ci-dessous.
{contexte_rag}

TRANSITIONS ENTRE CHAPITRES À ÉVALUER :
{transitions_formatees}

Pour chaque transition, la fin du chapitre précédent annonce-t-elle ou
prépare-t-elle logiquement le chapitre suivant ? Ou les chapitres
semblent-ils juxtaposés sans lien ?

IMPORTANT :
- Chaque problème DOIT citer un extrait EXACT (mot pour mot) parmi les
  extraits fournis ci-dessus.
- Ne signale rien si tu n'es pas sûr à 100%.
- S'il n'y a aucune transition à évaluer (0 ou 1 chapitre détecté),
  renvoie une liste vide.

Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni après :
{{
    "transitions_coherentes": <true ou false — true seulement si TOUTES les transitions sont logiques>,
    "erreurs": [
        {{"citation": "<extrait exact>", "explication": "<pourquoi c'est un problème de transition>"}}
    ]
}}
"""


def _formater_transitions(transitions: list[dict]) -> str:
    if not transitions:
        return "(aucune transition à évaluer — moins de 2 chapitres détectés)"
    blocs = []
    for i, t in enumerate(transitions, 1):
        blocs.append(
            f"### Transition {i} : {t['de']} → {t['vers']}\n"
            f"...fin du chapitre précédent : \"{t['extrait_fin']}\"\n"
            f"...début du chapitre suivant : \"{t['extrait_debut']}\""
        )
    return "\n\n".join(blocs)


def _citation_est_juste_un_titre(citation: str, titre_de: str, titre_vers: str) -> bool:
    """
    Détecte si une citation n'est en réalité que le titre du chapitre
    lui-même (ou une portion très proche) — pas un vrai passage du
    corps du texte démontrant une rupture de transition.

    Pourquoi c'est nécessaire : extrait_debut COMMENCE TOUJOURS par le
    titre du chapitre suivant (c'est là que detection_structure.py a
    détecté la frontière). Donc n'importe quelle citation reprenant ce
    titre passe automatiquement le test "la citation apparaît dans
    l'extrait" — sans démontrer la moindre incohérence réelle. Un titre
    de chapitre n'est jamais, en soi, une preuve de juxtaposition sans
    lien logique.
    """
    citation_l = citation.lower().strip()
    for titre in (titre_de, titre_vers):
        titre_l = (titre or "").lower().strip()
        if not titre_l:
            continue
        plus_court = min(len(citation_l), len(titre_l))
        plus_long = max(len(citation_l), len(titre_l))
        if plus_long == 0:
            continue
        if citation_l in titre_l or titre_l in citation_l:
            if plus_court / plus_long > 0.7:  # forte similarité -> essentiellement le même texte
                return True
    return False


def _est_erreur_ancree(erreur: dict, transitions: list[dict]) -> bool:
    """
    Rejette une erreur de transition si sa citation n'apparaît dans
    AUCUN des extraits réellement fournis au LLM — empêche toute
    invention d'exemple. Rejette AUSSI une citation qui n'est que le
    titre du chapitre recopié (voir _citation_est_juste_un_titre) — un
    titre n'est jamais une preuve d'incohérence en soi.
    """
    if not isinstance(erreur, dict):
        return False
    citation = str(erreur.get("citation", "")).strip()
    # Seuil de 20 caractères (pas 8) : une citation courte comme
    # "chapitre" apparaît presque partout par coïncidence et ne prouve
    # rien de spécifique — on exige une phrase assez longue pour être
    # réellement identifiable comme LA citation visée par le LLM.
    if not citation or len(citation) < 20:
        return False
    for t in transitions:
        if _citation_est_juste_un_titre(citation, t.get("de", ""), t.get("vers", "")):
            continue  # ne compte pas comme une preuve -> essaie une autre transition
        if citation.lower() in t["extrait_fin"].lower() or citation.lower() in t["extrait_debut"].lower():
            return True
    return False


def formater_erreur_structure(erreur: dict) -> str:
    citation = erreur.get("citation", "?")
    explication = erreur.get("explication", "")
    base = f'"{citation[:120]}"'
    if explication:
        base += f" — {explication}"
    return base


# ── 4. Score déterministe (Python, pondéré par config.py) ─────────

def _calculer_score(
    detection: DetectionStructure, transitions_coherentes: bool, institution_confirmee: bool
) -> tuple[int, str, list[str]]:
    """
    Score = 10 * somme des poids (config.POIDS_SECTIONS_STRUCTURE) des
    critères satisfaits. Les poids totalisent 1.0 par construction
    (documenté dans config.py), donc ce calcul reste toujours sur une
    échelle de 0 à 10 sans normalisation supplémentaire à gérer.

    Si l'institution n'a PAS été identifiée avec certitude
    (institution_confirmee=False), les sections listées dans
    SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION (ex: le résumé) ne
    sont pas pénalisées si absentes — on n'a alors aucune preuve
    qu'elles soient obligatoires pour ce rapport précis, seulement pour
      les institutions dont on connaît le guide.

    CORRECTIF : "chapitres_numerotes" ne vérifiait auparavant QUE la
    présence d'au moins un chapitre détecté (len(detection.chapitres) > 0),
    jamais la cohérence de leur numérotation. Un rapport avec des
    chapitres complètement désordonnés (hors séquence, numéros répétés,
    sauts) pouvait donc obtenir 10/10 sur ce critère alors que
    detection.anomalies_numerotation listait déjà le problème. Ce champ
    n'était utilisé que pour l'affichage (sections_manquantes), jamais
    pour le score lui-même — corrigé ci-dessous.
    """
    criteres_satisfaits = {
        "page_garde": detection.page_garde,
        "sommaire": detection.sommaire,
        "resume_abstract": detection.resume_abstract,
        "remerciements": detection.remerciements,
        "introduction": detection.introduction,
        "chapitres_numerotes": len(detection.chapitres) > 0 and detection.numerotation_coherente,
        "conclusion_generale": detection.conclusion_generale,
        "transitions_coherentes": transitions_coherentes,
    }

    if not institution_confirmee:
        for critere in SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION:
            criteres_satisfaits[critere] = True  # neutralisé : pas de pénalité sans preuve d'obligation

    score_pondere = sum(
        POIDS_SECTIONS_STRUCTURE.get(critere, 0)
        for critere, satisfait in criteres_satisfaits.items()
        if satisfait
    )
    score = round(10 * score_pondere)
    score = max(0, min(10, score))

    sections_manquantes = [
        NOMS_LISIBLES[critere]
        for critere, satisfait in criteres_satisfaits.items()
        if not satisfait and critere in NOMS_LISIBLES
        and not (critere == "chapitres_numerotes" and detection.anomalies_numerotation)
    ]
    # Le résumé reste listé comme "absent" dans le rapport si c'est le
    # cas réel (transparence), même s'il n'a pas été pénalisé dans le
    # score — juste avec une mention explicite du repli générique.
    if not institution_confirmee and not detection.resume_abstract and "resume_abstract" in SECTIONS_OBLIGATION_INCERTAINE_SANS_INSTITUTION:
        sections_manquantes.append(
            "résumé / abstract (absent, mais institution non identifiée — non pénalisé)"
        )
    sections_manquantes.extend(detection.anomalies_numerotation)

    if score < 5:
        priorite = "haute"
    elif score <= 7:
        priorite = "moyenne"
    else:
        priorite = "basse"

    return score, priorite, sections_manquantes


# ── 5. La fonction principale de l'agent ──────────────────────────

def analyser_structure(texte_rapport: str, chemin_pdf: str | None = None) -> ResultatStructure:
    print("🔍 Agent structure en cours d'analyse...")

    # 1. Détection déterministe complète (aucun appel LLM)
    detection = detecter_structure_complete(texte_rapport)

    # 1bis. Repli OCR ciblé : si l'institution n'a pas été trouvée dans le
    # texte natif (cas fréquent d'un logo d'établissement en image sur la
    # page de garde, sans texte sélectionnable), on tente une OCR de la
    # SEULE page de garde plutôt que de tout le document (rapide, ciblé).
    # Dégradation propre : si chemin_pdf n'est pas fourni, ou si l'OCR
    # échoue ou ne trouve rien, on continue avec institution_detectee=None
    # comme avant — ce repli n'ajoute jamais d'erreur bloquante.
    if detection.institution_detectee is None and chemin_pdf:
        print("   🔎 Institution non détectée dans le texte natif — tentative OCR de la page de garde...")
        from utils.pdf_reader import ocr_page_image
        texte_ocr = ocr_page_image(chemin_pdf, numero_page=0)
        if texte_ocr:
            institution_ocr = detecter_institution(texte_ocr)
            if institution_ocr:
                detection.institution_detectee = institution_ocr
                print(f"   ✅ Institution détectée via OCR : {institution_ocr}")
            else:
                print("   ⚠️  OCR effectuée, mais aucune institution reconnue dans le texte extrait.")
        else:
            print("   ⚠️  OCR indisponible ou n'a rien retourné.")

    for champ, label in NOMS_LISIBLES.items():
        if champ == "chapitres_numerotes":
            present = len(detection.chapitres) > 0
        else:
            present = getattr(detection, champ)
        print(f"   {'✅' if present else '❌'} {label}")
    print(f"   📑 {len(detection.chapitres)} chapitre(s) détecté(s)"
          + (f" — institution détectée : {detection.institution_detectee}" if detection.institution_detectee else " — institution non identifiée")
          + f" — source : {detection.chapitres_source}")
    if not detection.numerotation_coherente:
        for a in detection.anomalies_numerotation:
            print(f"   ⚠️  {a}")

    # 2. RAG — collection propre à l'institution, repli générique
    print("   📚 Recherche des exigences structurelles (RAG)...")
    contexte_rag, collection_utilisee = _recuperer_contexte_rag(
        detection.institution_detectee,
        "structure attendue introduction chapitres conclusion transitions",
    )
    if collection_utilisee:
        print(f"   ✅ Critères trouvés dans la collection '{collection_utilisee}'.")
    else:
        print("   ⚠️  Aucune collection RAG indexée trouvée — repli sur les exigences génériques codées en dur.")

    # 3. Transitions — extraites déterministiquement, jugées par le LLM
    transitions = extraire_transitions(texte_rapport, detection.chapitres)
    print(f"   🔗 {len(transitions)} transition(s) de chapitre à évaluer.")

    erreurs_confirmees = []
    transitions_coherentes = len(detection.chapitres) >= 2  # valeur par défaut si le LLM échoue
    jugement_llm_indisponible = False

    if transitions:
        llm = OllamaLLM(model=LLM_MODEL, temperature=LLM_TEMPERATURE, num_predict=LLM_MAX_TOKENS)
        prompt_final = PROMPT_TRANSITIONS.format(
            contexte_rag=contexte_rag,
            transitions_formatees=_formater_transitions(transitions),
        )
        reponse_brute = llm.invoke(prompt_final)
        print("📥 Réponse reçue, parsing JSON...")

        try:
            debut_json = reponse_brute.find("{")
            fin_json = reponse_brute.rfind("}") + 1
            donnees_llm = json.loads(reponse_brute[debut_json:fin_json])

            erreurs_brutes = donnees_llm.get("erreurs", [])
            erreurs_confirmees = [e for e in erreurs_brutes if _est_erreur_ancree(e, transitions)]
            nb_rejetees = len(erreurs_brutes) - len(erreurs_confirmees)
            if nb_rejetees:
                print(f"   🧹 {nb_rejetees} erreur(s) de transition non ancrée(s) retirée(s).")

            # On ignore volontairement le booléen brut "transitions_coherentes"
            # renvoyé par le LLM : s'il vaut False mais que la/les erreur(s)
            # qu'il cite pour le justifier ont été rejetées par
            # _est_erreur_ancree (non ancrées dans le texte réel), ce False
            # n'est pas fiable. Seules les erreurs CONFIRMÉES doivent faire
            # baisser le score — sinon on pénalise un rapport correct à
            # cause d'un jugement LLM que notre propre vérification a
            # invalidé.
            transitions_coherentes = len(erreurs_confirmees) == 0

        except Exception as e:
            print(f"⚠️ Erreur parsing JSON transitions : {e}")
            # IMPORTANT : ne PAS pénaliser silencieusement le score ici.
            # Un JSON invalide est un échec TECHNIQUE du LLM, pas une
            # preuve que les transitions sont incohérentes — pénaliser
            # quand même créerait un score trompeur (le rapport perdrait
            # des points pour un problème jamais montré à l'utilisateur,
            # comme observé sur un vrai cas : "aucun problème détecté"
            # affiché alors que 0.10 de poids était perdu en coulisses).
            # On traite ça comme "jugement qualitatif indisponible" :
            # transitions_coherentes reste à sa valeur par défaut
            # (True si >=2 chapitres, cohérent avec "pas de preuve de
            # problème"), et on le signale explicitement dans le résumé.
            transitions_coherentes = True
            jugement_llm_indisponible = True
    else:
        # Moins de 2 chapitres : aucune transition à juger, ce critère
        # n'est ni validé ni pénalisé en tant que "transition" (le
        # manque de chapitres est déjà pénalisé via chapitres_numerotes)
        transitions_coherentes = False

    # 4. Score déterministe
    institution_confirmee = bool(collection_utilisee) and collection_utilisee != "structure_generique"
    score, priorite, sections_manquantes = _calculer_score(detection, transitions_coherentes, institution_confirmee)
    erreurs_formatees = [formater_erreur_structure(e) for e in erreurs_confirmees]

    resume = (
        f"Structure évaluée à {score}/10 "
        f"({len(sections_manquantes)} point(s) manquant(s) ou incohérent(s))."
    )
    if jugement_llm_indisponible:
        resume += " (jugement qualitatif des transitions indisponible ce run — non pénalisé)"

    return ResultatStructure(
        score=score,
        priorite=priorite,
        nombre_erreurs=len(erreurs_formatees),
        erreurs=erreurs_formatees,
        sections_manquantes=sections_manquantes,
        institution_detectee=detection.institution_detectee,
        resume=resume,
    )


# ── 6. Test direct ────────────────────────────────────────────────
if __name__ == "__main__":
    from utils.pdf_reader import lire_pdf

    chemin = input("Entre le chemin du rapport PDF : ")
    texte = lire_pdf(chemin)

    resultat = analyser_structure(texte, chemin_pdf=chemin)

    print("\n" + "=" * 50)
    print("📊 RÉSULTAT DE L'AGENT STRUCTURE")
    print("=" * 50)
    print(f"🎯 Score               : {resultat.score}/10")
    print(f"⚡ Priorité            : {resultat.priorite}")
    print(f"🏫 Institution         : {resultat.institution_detectee or 'non identifiée'}")
    print(f"❌ Nb problèmes        : {resultat.nombre_erreurs}")
    print(f"📝 Résumé              : {resultat.resume}")
    print(f"\n🔎 Problèmes de transition détectés :")
    if resultat.erreurs:
        for i, erreur in enumerate(resultat.erreurs, 1):
            print(f"   {i}. {erreur}")
    else:
        print("   ✅ Aucun problème de transition détecté !")
    print(f"\n📋 Sections manquantes / anomalies :")
    if resultat.sections_manquantes:
        for s in resultat.sections_manquantes:
            print(f"   ⚠️  {s}")
    else:
        print("   ✅ Structure complète !")