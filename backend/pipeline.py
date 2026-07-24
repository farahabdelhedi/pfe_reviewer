from langgraph.graph import StateGraph, END
from typing import TypedDict
from utils.pdf_reader import lire_pdf
from agents.agent_biblio import analyser_bibliographie
from agents.agent_structure import analyser_structure
from agents.agent_langue import analyser_langue
from agents.agent_contenu import analyser_contenu

# ══════════════════════════════════════════════════════
# 1. L'ÉTAT PARTAGÉ — la mémoire commune de tous les agents
# ══════════════════════════════════════════════════════
class EtatRapport(TypedDict):
    chemin_pdf: str          # chemin vers le fichier PDF
    texte: str               # texte extrait du PDF
    resultat_biblio: dict    # résultat de l'agent bibliographie
    resultat_structure: dict # résultat de l'agent structure
    resultat_langue: dict    # résultat de l'agent langue
    resultat_contenu: dict   # résultat de l'agent contenu
    rapport_final: dict      # rapport final agrégé


# ══════════════════════════════════════════════════════
# 2. LES NŒUDS — chaque nœud = une étape du pipeline
# ══════════════════════════════════════════════════════

def node_lire_pdf(state: EtatRapport) -> dict:
    """
    Nœud 1 : lit le PDF et stocke le texte dans l'état.
    """
    print("\n📄 Étape 1 : Lecture du PDF...")
    texte = lire_pdf(state["chemin_pdf"])
    print(f"✅ PDF lu — {len(texte)} caractères extraits")
    return {"texte": texte}


def node_agent_biblio(state: EtatRapport) -> dict:
    """
    Nœud 2 : analyse la bibliographie.
    """
    print("\n📚 Étape 2 : Analyse de la bibliographie...")
    resultat = analyser_bibliographie(state["texte"])
    return {"resultat_biblio": resultat.model_dump()}


def node_agent_structure(state: EtatRapport) -> dict:
    """
    Nœud 3 : analyse la structure du rapport.
    """
    print("\n🏗️  Étape 3 : Analyse de la structure...")
    resultat = analyser_structure(state["texte"])
    return {"resultat_structure": resultat.model_dump()}


def node_agent_langue(state: EtatRapport) -> dict:
    """
    Nœud 4 : analyse la qualité linguistique.
    """
    print("\n🇫🇷 Étape 4 : Analyse de la langue...")
    resultat = analyser_langue(state["texte"])
    return {"resultat_langue": resultat.model_dump()}


def node_agent_contenu(state: EtatRapport) -> dict:
    """
    Nœud 5 : analyse le contenu et la cohérence.
    """
    print("\n📖 Étape 5 : Analyse du contenu...")
    resultat = analyser_contenu(state["texte"])
    return {"resultat_contenu": resultat.model_dump()}


def node_agregateur(state: EtatRapport) -> dict:
    """
    Nœud 6 : agrège tous les résultats en un rapport final.
    """
    print("\n⚙️  Étape 6 : Agrégation des résultats...")

    # On récupère les résultats de chaque agent
    biblio    = state["resultat_biblio"]
    structure = state["resultat_structure"]
    langue    = state["resultat_langue"]
    contenu   = state["resultat_contenu"]

    # Calcul du score global pondéré
    # Biblio et structure sont plus importantes dans un PFE
    score_global = (
        biblio["score"]    * 0.30 +  # 30% bibliographie
        structure["score"] * 0.30 +  # 30% structure
        langue["score"]    * 0.20 +  # 20% langue
        contenu["score"]   * 0.20    # 20% contenu
    )

    # On collecte toutes les erreurs avec leur priorité
    toutes_erreurs = []

    for erreur in biblio.get("erreurs", []):
        toutes_erreurs.append({
            "agent": "Bibliographie",
            "erreur": erreur,
            "priorite": biblio["priorite"]
        })

    for erreur in structure.get("erreurs", []):
        toutes_erreurs.append({
            "agent": "Structure",
            "erreur": erreur,
            "priorite": structure["priorite"]
        })

    for erreur in langue.get("erreurs", []):
        toutes_erreurs.append({
            "agent": "Langue",
            "erreur": erreur,
            "priorite": langue["priorite"]
        })

    for erreur in contenu.get("erreurs", []):
        toutes_erreurs.append({
            "agent": "Contenu",
            "erreur": erreur,
            "priorite": contenu["priorite"]
        })

    # Tri des erreurs par priorité : haute → moyenne → basse
    ordre_priorite = {"haute": 0, "moyenne": 1, "basse": 2}
    toutes_erreurs.sort(
        key=lambda e: ordre_priorite.get(e["priorite"], 3)
    )

    # Construction du rapport final
    rapport_final = {
        "score_global": round(score_global, 1),
        "scores_par_agent": {
            "bibliographie": biblio["score"],
            "structure":     structure["score"],
            "langue":        langue["score"],
            "contenu":       contenu["score"]
        },
        "total_erreurs": len(toutes_erreurs),
        "erreurs_prioritisees": toutes_erreurs,
        "resumes": {
            "bibliographie": biblio["resume"],
            "structure":     structure["resume"],
            "langue":        langue["resume"],
            "contenu":       contenu["resume"]
        }
    }

    return {"rapport_final": rapport_final}


# ══════════════════════════════════════════════════════
# 3. CONSTRUCTION DU GRAPHE LANGGRAPH
# ══════════════════════════════════════════════════════

def construire_pipeline():
    """
    Construit et retourne le graphe LangGraph complet.
    """
    # Créer le graphe avec notre état
    graph = StateGraph(EtatRapport)

    # Ajouter tous les nœuds
    graph.add_node("lire_pdf",        node_lire_pdf)
    graph.add_node("agent_biblio",    node_agent_biblio)
    graph.add_node("agent_structure", node_agent_structure)
    graph.add_node("agent_langue",    node_agent_langue)
    graph.add_node("agent_contenu",   node_agent_contenu)
    graph.add_node("agregateur",      node_agregateur)

    # Définir le point d'entrée
    graph.set_entry_point("lire_pdf")

    # Connecter les nœuds
    # lire_pdf → les 4 agents
    graph.add_edge("lire_pdf",        "agent_biblio")
    graph.add_edge("lire_pdf",        "agent_structure")
    graph.add_edge("lire_pdf",        "agent_langue")
    graph.add_edge("lire_pdf",        "agent_contenu")

    # les 4 agents → agrégateur
    graph.add_edge("agent_biblio",    "agregateur")
    graph.add_edge("agent_structure", "agregateur")
    graph.add_edge("agent_langue",    "agregateur")
    graph.add_edge("agent_contenu",   "agregateur")

    # agrégateur → fin
    graph.add_edge("agregateur", END)

    # Compiler le graphe
    pipeline = graph.compile()
    return pipeline


# ══════════════════════════════════════════════════════
# 4. AFFICHAGE DU RAPPORT FINAL
# ══════════════════════════════════════════════════════

def afficher_rapport(rapport: dict):
    """
    Affiche le rapport final de façon lisible dans le terminal.
    """
    print("\n")
    print("=" * 60)
    print("         RAPPORT DE RÉVISION — SYSTÈME PFE REVIEWER")
    print("=" * 60)

    score = rapport["score_global"]
    print(f"\n🎯 SCORE GLOBAL : {score}/10")

    # Emoji selon le score
    if score >= 8:
        print("   ✅ Excellent rapport !")
    elif score >= 6:
        print("   ⚠️  Rapport correct, quelques améliorations nécessaires")
    else:
        print("   ❌ Rapport à revoir sérieusement")

    print("\n📊 SCORES PAR DIMENSION :")
    scores = rapport["scores_par_agent"]
    print(f"   📚 Bibliographie : {scores['bibliographie']}/10")
    print(f"   🏗️  Structure     : {scores['structure']}/10")
    print(f"   🇫🇷 Langue        : {scores['langue']}/10")
    print(f"   📖 Contenu       : {scores['contenu']}/10")

    print(f"\n📝 RÉSUMÉS PAR AGENT :")
    resumes = rapport["resumes"]
    print(f"   Bibliographie : {resumes['bibliographie']}")
    print(f"   Structure     : {resumes['structure']}")
    print(f"   Langue        : {resumes['langue']}")
    print(f"   Contenu       : {resumes['contenu']}")

    print(f"\n🔎 CORRECTIONS PRIORITAIRES ({rapport['total_erreurs']} au total) :")
    for i, erreur in enumerate(rapport["erreurs_prioritisees"], 1):
        emoji = "🔴" if erreur["priorite"] == "haute" else \
                "🟡" if erreur["priorite"] == "moyenne" else "🟢"
        print(f"   {i}. {emoji} [{erreur['agent']}] {erreur['erreur']}")

    print("\n" + "=" * 60)


# ══════════════════════════════════════════════════════
# 5. TEST DIRECT
# ══════════════════════════════════════════════════════

if __name__ == "__main__":

    chemin = input("Entre le chemin du rapport PDF : ")

    print("\n🚀 Démarrage du pipeline multi-agents...")

    # Construire le pipeline
    pipeline = construire_pipeline()

    # Lancer le pipeline avec l'état initial
    etat_initial = {
        "chemin_pdf":        chemin,
        "texte":             "",
        "resultat_biblio":   {},
        "resultat_structure":{},
        "resultat_langue":   {},
        "resultat_contenu":  {},
        "rapport_final":     {}
    }

    # Exécution du pipeline
    etat_final = pipeline.invoke(etat_initial)

    # Afficher le rapport
    afficher_rapport(etat_final["rapport_final"])