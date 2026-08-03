/**
 * JurIA — logique du frontend
 *
 * Adapte API_BASE si ton backend Flask (voir server.py) ne tourne pas
 * sur localhost:5000.
 */
(() => {
  "use strict";

  const API_BASE = "http://localhost:5000";

  // ═══════════════════════════════════════════════
  // Onglets (Analyser / Vérificateur plagiat / Assistant)
  // ═══════════════════════════════════════════════
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".panel");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => {
        t.classList.remove("is-active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("is-active");
      tab.setAttribute("aria-selected", "true");

      const cible = tab.dataset.target;
      panels.forEach((panel) => {
        panel.hidden = panel.id !== cible;
      });
    });
  });

  // ═══════════════════════════════════════════════
  // Éléments de l'onglet "Analyser un rapport"
  // ═══════════════════════════════════════════════
  const uploadStage = document.getElementById("upload-stage");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  const previewStage = document.getElementById("preview-stage");
  const fileNameEl = document.getElementById("file-name");
  const btnChangeFile = document.getElementById("btn-change-file");
  const pdfFrame = document.getElementById("pdf-preview-frame");
  const btnAnalyser = document.getElementById("btn-analyser");

  const errorStage = document.getElementById("error-stage");
  const errorMessageEl = document.getElementById("error-message");
  const btnRetry = document.getElementById("btn-retry");

  const analysisStage = document.getElementById("analysis-stage");
  const analysisTitle = document.getElementById("analysis-title");
  const progressFill = document.getElementById("progress-bar-fill");
  const progressLabel = document.getElementById("progress-label");
  const scoreGlobal = document.getElementById("score-global");
  const scoreValueEl = document.getElementById("score-global-value");
  const scoreMentionEl = document.getElementById("score-global-mention");
  const scoreNoteEl = document.getElementById("score-global-note");
  const btnNouveauRapport = document.getElementById("btn-nouveau-rapport");

  // Toutes les "grandes étapes" de l'onglet Analyse (une seule visible à la fois)
  const ETAPES_UI = [uploadStage, previewStage, errorStage, analysisStage];

  function afficherEtapeUI(etape) {
    ETAPES_UI.forEach((el) => {
      el.hidden = el !== etape;
    });
  }

  // ═══════════════════════════════════════════════
  // Ordre séquentiel des agents + libellés + poids
  // (poids identiques à config.POIDS_AGENTS côté backend)
  // ═══════════════════════════════════════════════
  const AGENTS = [
    { id: "structure", label: "Structure du rapport", poids: 0.30 },
    { id: "biblio", label: "Bibliographie", poids: 0.30 },
    { id: "langue", label: "Langue et style", poids: 0.20 },
    { id: "contenu", label: "Contenu", poids: 0.20 },
  ];

  const LIBELLES_LISTES = {
    sections_manquantes: "Sections manquantes ou anomalies",
    anglicismes: "Anglicismes relevés",
    style_non_academique: "Style non académique",
    points_forts: "Points forts",
    incoherences: "Incohérences relevées",
    hors_sujet: "Passages qui s'éloignent du sujet",
  };

  // ═══════════════════════════════════════════════
  // Ressources contextuelles "Aide" — proposées sous le résultat d'un
  // agent quand sa priorité est haute/moyenne (inutile de proposer de
  // l'aide sur un point déjà excellent). On utilise des liens de
  // RECHERCHE YouTube ciblés (jamais une vidéo précise en dur) : une
  // vidéo précise peut être supprimée demain (lien mort), alors qu'une
  // recherche reste toujours valide et montre plusieurs résultats
  // pertinents. Le lien Scribbr est un vrai guide de référence stable.
  // ═══════════════════════════════════════════════
  const RESSOURCES_PAR_AGENT = {
    structure: [
      { titre: "Vidéos : structurer un rapport de PFE", url: "https://www.youtube.com/results?search_query=comment+structurer+un+rapport+de+PFE", type: "🎥" },
      { titre: "Vidéos : rédiger une introduction générale", url: "https://www.youtube.com/results?search_query=r%C3%A9diger+introduction+g%C3%A9n%C3%A9rale+m%C3%A9moire", type: "🎥" },
    ],
    biblio: [
      { titre: "Vidéos : citer sa bibliographie en APA 7", url: "https://www.youtube.com/results?search_query=comment+citer+bibliographie+APA+7+fran%C3%A7ais", type: "🎥" },
      { titre: "Guide de référence APA 7 (Scribbr)", url: "https://www.scribbr.fr/normes-apa/", type: "📄" },
    ],
    langue: [
      { titre: "Vidéos : améliorer son style académique", url: "https://www.youtube.com/results?search_query=am%C3%A9liorer+style+r%C3%A9daction+acad%C3%A9mique+fran%C3%A7ais", type: "🎥" },
    ],
    contenu: [
      { titre: "Vidéos : bien formuler sa problématique", url: "https://www.youtube.com/results?search_query=formuler+probl%C3%A9matique+m%C3%A9moire+PFE", type: "🎥" },
    ],
  };

  // ═══════════════════════════════════════════════
  // État courant
  // ═══════════════════════════════════════════════
  let fichierCourant = null;
  let urlApercuCourante = null;
  let reportIdCourant = null;

  // ═══════════════════════════════════════════════
  // Sélection du fichier (clic + glisser-déposer)
  // ═══════════════════════════════════════════════
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    const fichier = e.dataTransfer.files && e.dataTransfer.files[0];
    if (fichier) traiterFichierChoisi(fichier);
  });

  fileInput.addEventListener("change", () => {
    const fichier = fileInput.files && fileInput.files[0];
    if (fichier) traiterFichierChoisi(fichier);
  });

  function traiterFichierChoisi(fichier) {
    const estPdf = fichier.type === "application/pdf" || fichier.name.toLowerCase().endsWith(".pdf");
    if (!estPdf) {
      afficherErreurGenerale("Merci de déposer un fichier au format PDF.");
      return;
    }

    fichierCourant = fichier;

    if (urlApercuCourante) URL.revokeObjectURL(urlApercuCourante);
    urlApercuCourante = URL.createObjectURL(fichier);

    fileNameEl.textContent = fichier.name;
    pdfFrame.src = urlApercuCourante;

    afficherEtapeUI(previewStage);
  }

  btnChangeFile.addEventListener("click", reinitialiserTout);

  function reinitialiserTout() {
    fichierCourant = null;
    reportIdCourant = null;
    if (urlApercuCourante) {
      URL.revokeObjectURL(urlApercuCourante);
      urlApercuCourante = null;
    }
    fileInput.value = "";
    pdfFrame.src = "";
    reinitialiserEtapesAgents();
    definirProgression(0, "");
    scoreGlobal.hidden = true;
    btnNouveauRapport.hidden = true;
    afficherEtapeUI(uploadStage);
  }

  // ═══════════════════════════════════════════════
  // Lancement de l'analyse — agent par agent, en séquence
  // ═══════════════════════════════════════════════
  btnAnalyser.addEventListener("click", lancerAnalyse);
  btnRetry.addEventListener("click", () => {
    if (fichierCourant) lancerAnalyse();
    else afficherEtapeUI(uploadStage);
  });
  btnNouveauRapport.addEventListener("click", reinitialiserTout);

  async function lancerAnalyse() {
    if (!fichierCourant) {
      afficherErreurGenerale("Merci de sélectionner un rapport PDF avant de lancer l'analyse.");
      return;
    }

    reinitialiserEtapesAgents();
    scoreGlobal.hidden = true;
    btnNouveauRapport.hidden = true;
    analysisTitle.textContent = "Analyse en cours…";
    definirProgression(0, "Démarrage de l'analyse…");
    afficherEtapeUI(analysisStage);

    // 1. Dépôt du fichier — extraction du texte côté serveur
    try {
      reportIdCourant = await deposerFichier(fichierCourant);
    } catch (erreur) {
      afficherErreurGenerale(erreur.message || "Le dépôt du fichier a échoué.");
      return;
    }

    // 2. Analyse SÉQUENTIELLE : un agent attend la fin du précédent
    //    (pas de Promise.all — volontairement l'un après l'autre)
    const resultats = {};

    for (let i = 0; i < AGENTS.length; i++) {
      const agent = AGENTS[i];
      const li = document.querySelector(`.agent-step[data-agent="${agent.id}"]`);

      definirProgression(i / AGENTS.length, `Analyse en cours : ${agent.label} (${i + 1}/${AGENTS.length})`);
      marquerEtapeAgent(li, "en-cours");

      try {
        const resultat = await analyserAgent(agent.id, reportIdCourant);
        resultats[agent.id] = resultat;
        afficherResultatAgent(li, resultat, agent.id);
        marquerEtapeAgent(li, "termine", resultat.priorite);
      } catch (erreur) {
        resultats[agent.id] = null;
        afficherEchecAgent(li, erreur.message || "Cette analyse a échoué.");
        marquerEtapeAgent(li, "erreur");
      }

      definirProgression((i + 1) / AGENTS.length, `${agent.label} terminée (${i + 1}/${AGENTS.length})`);
    }

    // 3. Score global pondéré + mention, une fois les 4 agents passés
    analysisTitle.textContent = "Analyse terminée";
    definirProgression(1, "Analyse terminée ✓");
    afficherScoreGlobal(resultats);
    btnNouveauRapport.hidden = false;
  }

  function definirProgression(fraction, texte) {
    const pourcentage = Math.round(fraction * 100);
    progressFill.style.width = `${pourcentage}%`;
    progressFill.classList.toggle("is-empty", pourcentage === 0);
    progressFill.classList.toggle("is-complete", pourcentage === 100);
    progressLabel.textContent = texte || `${pourcentage}%`;
  }

  async function deposerFichier(fichier) {
    const donnees = new FormData();
    donnees.append("fichier", fichier);

    const reponse = await fetch(`${API_BASE}/api/upload`, {
      method: "POST",
      body: donnees,
    });

    const corps = await reponse.json().catch(() => null);
    if (!reponse.ok || !corps || !corps.report_id) {
      throw new Error((corps && corps.erreur) || "Le dépôt du fichier a échoué.");
    }
    return corps.report_id;
  }

  async function analyserAgent(agentId, reportId) {
    const reponse = await fetch(`${API_BASE}/api/analyser/${agentId}/${reportId}`, {
      method: "POST",
    });

    const corps = await reponse.json().catch(() => null);
    if (!reponse.ok || !corps) {
      throw new Error((corps && corps.erreur) || `L'analyse (${agentId}) a échoué.`);
    }
    return corps;
  }

  // ═══════════════════════════════════════════════
  // Affichage — une étape agent à la fois
  // ═══════════════════════════════════════════════
  function reinitialiserEtapesAgents() {
    document.querySelectorAll(".agent-step").forEach((li) => {
      const icone = li.querySelector(".agent-step-icon");
      const corps = li.querySelector(".agent-step-body");
      const scoreExistant = li.querySelector(".agent-step-score");

      icone.textContent = "○";
      corps.hidden = true;
      corps.innerHTML = "";
      if (scoreExistant) scoreExistant.remove();

      li.classList.remove("is-active", "is-done", "is-error", "has-priorite-haute", "has-priorite-moyenne");
    });
  }

  function marquerEtapeAgent(li, statut, priorite) {
    const icone = li.querySelector(".agent-step-icon");
    li.classList.remove("is-active", "is-done", "is-error", "has-priorite-haute", "has-priorite-moyenne");

    if (statut === "en-cours") {
      li.classList.add("is-active");
      icone.textContent = "◐";
    } else if (statut === "termine") {
      li.classList.add("is-done");
      icone.textContent = "✓";
      if (priorite === "haute") li.classList.add("has-priorite-haute");
      if (priorite === "moyenne") li.classList.add("has-priorite-moyenne");
    } else if (statut === "erreur") {
      li.classList.add("is-error");
      icone.textContent = "!";
    }
  }

  function afficherResultatAgent(li, resultat, agentId) {
    const corps = li.querySelector(".agent-step-body");
    corps.hidden = false;
    corps.innerHTML = "";

    // Petit score à droite du nom de l'agent
    const score = document.createElement("span");
    score.className = "agent-step-score";
    score.textContent = `${resultat.score ?? "—"}/10`;
    li.querySelector(".agent-step-head").appendChild(score);

    // Verdict en une phrase (le "resume" que chaque agent backend calcule déjà)
    const verdict = document.createElement("p");
    verdict.className = "agent-step-verdict";
    verdict.textContent = resultat.resume || "Analyse terminée.";
    corps.appendChild(verdict);

    // Erreurs détectées, ou confirmation qu'il n'y en a pas
    const erreurs = Array.isArray(resultat.erreurs) ? resultat.erreurs : [];
    if (erreurs.length > 0) {
      corps.appendChild(construireListe("Erreurs détectées", erreurs));
    } else {
      const ok = document.createElement("p");
      ok.className = "agent-step-ok";
      ok.textContent = "✅ Aucune erreur détectée sur ce point.";
      corps.appendChild(ok);
    }

    // Champs additionnels propres à certains agents (structure, langue, contenu)
    for (const champ of Object.keys(LIBELLES_LISTES)) {
      const liste = resultat[champ];
      if (Array.isArray(liste) && liste.length > 0) {
        corps.appendChild(construireListe(LIBELLES_LISTES[champ], liste, champ === "points_forts"));
      }
    }

    // Ressources contextuelles ("aide") : seulement si l'agent a une
    // priorité qui justifie une amélioration (pas de bruit sur un point
    // déjà excellent).
    const ressources = RESSOURCES_PAR_AGENT[agentId];
    if (ressources && ressources.length > 0 && resultat.priorite !== "basse") {
      corps.appendChild(construireListeRessources("💡 Pour t'aider à progresser", ressources));
    }
  }

  function construireListe(titre, elements, estPositif) {
    const bloc = document.createElement("div");
    bloc.className = "agent-step-list";

    const titreEl = document.createElement("p");
    titreEl.className = "agent-step-list-title";
    titreEl.textContent = titre;
    bloc.appendChild(titreEl);

    const ul = document.createElement("ul");
    ul.className = estPositif ? "agent-step-ul is-positif" : "agent-step-ul";
    elements.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = typeof item === "string" ? item : JSON.stringify(item);
      ul.appendChild(li);
    });
    bloc.appendChild(ul);

    return bloc;
  }

  function construireListeRessources(titre, ressources) {
    const bloc = document.createElement("div");
    bloc.className = "agent-step-list agent-step-ressources";

    const titreEl = document.createElement("p");
    titreEl.className = "agent-step-list-title";
    titreEl.textContent = titre;
    bloc.appendChild(titreEl);

    const ul = document.createElement("ul");
    ul.className = "agent-step-ul";
    ressources.forEach((r) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = r.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = `${r.type} ${r.titre}`;
      li.appendChild(a);
      ul.appendChild(li);
    });
    bloc.appendChild(ul);

    return bloc;
  }

  function afficherEchecAgent(li, message) {
    const corps = li.querySelector(".agent-step-body");
    corps.hidden = false;
    corps.innerHTML = "";
    const p = document.createElement("p");
    p.className = "agent-step-fail";
    p.textContent = `⚠️ ${message}`;
    corps.appendChild(p);
  }

  // ═══════════════════════════════════════════════
  // Score global pondéré + mention
  // ═══════════════════════════════════════════════
  function calculerScoreGlobal(resultats) {
    let total = 0;
    for (const agent of AGENTS) {
      const r = resultats[agent.id];
      const score = r && typeof r.score === "number" ? r.score : 0;
      total += score * agent.poids;
    }
    return Math.round(total * 10) / 10;
  }

  function mentionPourScore(score) {
    if (score < 4) return { texte: "Faible", classe: "is-bad" };
    if (score < 6) return { texte: "Assez bien", classe: "is-warn" };
    if (score < 7.5) return { texte: "Bien", classe: "" };
    if (score < 9) return { texte: "Très bien", classe: "is-good" };
    return { texte: "Excellent", classe: "is-excellent" };
  }

  function phraseScoreGlobal(score, nbEchecs) {
    let phrase;
    if (score < 4) phrase = "Des corrections importantes sont nécessaires avant le dépôt.";
    else if (score < 6) phrase = "Le rapport est correct mais plusieurs points méritent d'être retravaillés.";
    else if (score < 7.5) phrase = "Le rapport est globalement solide, quelques ajustements restent utiles.";
    else if (score < 9) phrase = "Le rapport est de très bonne qualité, les points restants sont mineurs.";
    else phrase = "Le rapport est excellent et prêt à être déposé.";

    if (nbEchecs > 0) {
      phrase += ` (${nbEchecs} analyse${nbEchecs > 1 ? "s n'ont" : " n'a"} pas pu être terminée${nbEchecs > 1 ? "s" : ""} — score calculé sur le reste.)`;
    }
    return phrase;
  }

  function afficherScoreGlobal(resultats) {
    const score = calculerScoreGlobal(resultats);
    const mention = mentionPourScore(score);
    const nbEchecs = Object.values(resultats).filter((r) => r === null).length;

    scoreValueEl.textContent = score;
    scoreMentionEl.textContent = mention.texte;
    scoreMentionEl.className = "badge";
    if (mention.classe) scoreMentionEl.classList.add(mention.classe);
    scoreNoteEl.textContent = phraseScoreGlobal(score, nbEchecs);

    scoreGlobal.hidden = false;
  }

  // ═══════════════════════════════════════════════
  // Erreur générale (ex : dépôt du fichier impossible)
  // ═══════════════════════════════════════════════
  function afficherErreurGenerale(message) {
    errorMessageEl.textContent = message;
    afficherEtapeUI(errorStage);
  }
  // ═══════════════════════════════════════════════
  // Assistant — chat avec l'API /api/chat
  // ═══════════════════════════════════════════════
  const chatMessagesEl = document.getElementById("chat-messages");
  const chatInputEl = document.getElementById("chat-input");
  const chatSendBtn = document.getElementById("chat-send");
  const chatFileInput = document.getElementById("chat-file-input");
  const chatMicBtn = document.getElementById("chat-mic-btn");

  let historiqueChat = [];

  // Mémorise le dernier message envoyé par l'utilisateur ALORS QU'AUCUN
  // rapport n'était encore chargé — c'est très probablement la question
  // ("vérifie ma bibliographie...") qui a poussé l'utilisateur à uploader
  // un PDF juste après. On s'en sert pour la renvoyer automatiquement à
  // l'assistant une fois le rapport chargé, au lieu de la laisser sans
  // réponse (voir renvoyerDerniereQuestionApresUpload ci-dessous).
  let dernierMessageSansRapport = null;

  // Le titre "Assistant JurIA" occupe la zone de conversation tant
  // qu'aucun message n'a été envoyé — il disparaît dès le premier échange.
  function retirerTitreVide() {
    const titreVide = document.getElementById("chat-titre-vide");
    if (titreVide) titreVide.remove();
  }

  function ajouterMessageChat(role, texte) {
    retirerTitreVide();
    const bulle = document.createElement("div");
    bulle.className = role === "user" ? "chat-bulle chat-bulle-user" : "chat-bulle chat-bulle-assistant";
    bulle.textContent = texte;
    chatMessagesEl.appendChild(bulle);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
    return bulle;
  }

  // Bulle "en train d'écrire" avec 3 points animés (style Messenger),
  // affichée pendant qu'on attend la réponse du serveur.
  function ajouterBulleChargement() {
    retirerTitreVide();
    const bulle = document.createElement("div");
    bulle.className = "chat-bulle chat-bulle-assistant";
    bulle.innerHTML = '<span class="chat-typing"><span></span><span></span><span></span></span>';
    chatMessagesEl.appendChild(bulle);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
    return bulle;
  }

  // Remplace les points animés par le vrai texte une fois la réponse reçue.
  function remplacerBulleChargement(bulle, texte, estErreur) {
    bulle.innerHTML = "";
    bulle.textContent = texte;
    if (estErreur) bulle.classList.add("chat-bulle-erreur");
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  // Appelle /api/chat pour un message donné et affiche la réponse.
  // Réutilisée à la fois par l'envoi normal (bulle utilisateur déjà
  // affichée par l'appelant) et par le renvoi automatique après upload.
  async function appelerApiChat(message) {
    const bulleChargement = ajouterBulleChargement();

    try {
      const reponse = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          report_id: reportIdCourant || null,
          historique: historiqueChat,
        }),
      });

      const corps = await reponse.json().catch(() => null);

      if (!reponse.ok || !corps || corps.erreur) {
        remplacerBulleChargement(bulleChargement, (corps && corps.erreur) || "Une erreur est survenue, réessaie.", true);
        return;
      }

      remplacerBulleChargement(bulleChargement, corps.reponse, false);

      // BUG CORRIGÉ : le backend signale via garder_historique=false les
      // tours transitoires (ex: "aucun rapport chargé") qui ne doivent
      // PAS être renvoyés au LLM lors d'un prochain tour — sinon, une
      // fois le rapport chargé, renvoyerDerniereQuestionApresUpload()
      // envoie la MÊME question juste après cet échange dans l'historique,
      // et le LLM (confus par la répétition) produit une réponse évasive
      // au lieu de rappeler l'outil d'analyse (cas observé en prod : "je
      // ne peux pas répondre... informations incomplètes ou incorrectes").
      // Absence du champ (ancien backend) -> comportement historique
      // (on garde), pour rester rétrocompatible.
      const garderHistorique = corps.garder_historique !== false;
      if (garderHistorique) {
        historiqueChat.push({ role: "user", content: message });
        historiqueChat.push({ role: "assistant", content: corps.reponse });
      }
    } catch (erreur) {
      remplacerBulleChargement(bulleChargement, "Impossible de contacter l'assistant. Le serveur est-il lancé ?", true);
    }
  }

  async function envoyerMessageChat() {
    const message = chatInputEl.value.trim();
    if (!message) return;

    // Mémorise cette question si aucun rapport n'est encore chargé :
    // c'est probablement elle qui va pousser l'utilisateur à uploader
    // un PDF juste après (voir renvoyerDerniereQuestionApresUpload).
    dernierMessageSansRapport = reportIdCourant ? null : message;

    chatInputEl.value = "";
    chatInputEl.disabled = true;
    chatSendBtn.disabled = true;

    ajouterMessageChat("user", message);

    try {
      await appelerApiChat(message);
    } finally {
      chatInputEl.disabled = false;
      chatSendBtn.disabled = false;
      chatInputEl.focus();
    }
  }

  // Une fois un rapport chargé DEPUIS LE CHAT, si la dernière question de
  // l'utilisateur avait été posée alors qu'aucun rapport n'était encore
  // disponible, on la renvoie automatiquement à l'assistant — sinon elle
  // reste sans réponse, comme si l'utilisateur avait juste uploadé un
  // fichier sans jamais reposer sa question.
  async function renvoyerDerniereQuestionApresUpload() {
    if (!dernierMessageSansRapport) return;
    const message = dernierMessageSansRapport;
    dernierMessageSansRapport = null;
    await appelerApiChat(message);
  }

  // Upload d'un rapport PDF directement depuis le chat — réutilise le
  // même endpoint /api/upload que l'onglet "Analyser", et le même
  // reportIdCourant partagé, pour que les deux onglets restent synchronisés.
  async function deposerFichierDepuisChat(fichier) {
    const estPdf = fichier.type === "application/pdf" || fichier.name.toLowerCase().endsWith(".pdf");
    if (!estPdf) {
      ajouterMessageChat("assistant", "Je ne peux lire que des fichiers PDF pour l'instant.");
      return;
    }

    ajouterMessageChat("user", `📎 ${fichier.name}`);
    const bulleChargement = ajouterBulleChargement();

    try {
      const donnees = new FormData();
      donnees.append("fichier", fichier);

      const reponse = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: donnees });
      const corps = await reponse.json().catch(() => null);

      if (!reponse.ok || !corps || !corps.report_id) {
        remplacerBulleChargement(bulleChargement, (corps && corps.erreur) || "Le dépôt du fichier a échoué.", true);
        return;
      }

      reportIdCourant = corps.report_id;
      fichierCourant = fichier;
      remplacerBulleChargement(
        bulleChargement,
        `Rapport « ${fichier.name} » chargé.`,
        false
      );

      // Si l'upload a été déclenché par une question posée avant que le
      // rapport ne soit disponible, on la repose automatiquement à
      // l'assistant maintenant qu'il a accès au rapport — sinon elle
      // resterait sans réponse.
      await renvoyerDerniereQuestionApresUpload();
    } catch (erreur) {
      remplacerBulleChargement(bulleChargement, "Impossible de déposer le fichier. Le serveur est-il lancé ?", true);
    }
  }

  // ═══════════════════════════════════════════════
  // Reconnaissance vocale — bouton micro (comme le mode vocal de ChatGPT)
  // Utilise l'API Web Speech du navigateur (aucun backend nécessaire) :
  // on parle, le texte se retranscrit en direct dans le champ, puis dès
  // qu'on arrête de parler, le message part automatiquement.
  // ═══════════════════════════════════════════════
  const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition;
  let reconnaissanceVocale = null;
  let ecouteEnCours = false;
  let transcriptionFinale = "";

  function creerReconnaissanceVocale() {
    const reco = new SpeechRecognitionAPI();
    reco.lang = navigator.language || "fr-FR";
    reco.continuous = false;   // s'arrête toute seule après un silence
    reco.interimResults = true; // affiche le texte au fur et à mesure

    reco.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const resultat = event.results[i];
        if (resultat.isFinal) {
          transcriptionFinale += resultat[0].transcript;
        } else {
          interim += resultat[0].transcript;
        }
      }
      chatInputEl.value = (transcriptionFinale + interim).trim();
    };

    reco.onerror = (event) => {
      ecouteEnCours = false;
      chatMicBtn.classList.remove("is-recording");
      chatMicBtn.setAttribute("aria-pressed", "false");

      // "aborted" = l'utilisateur a cliqué pour arrêter volontairement,
      // et "no-speech" = simplement rien entendu : pas la peine de
      // spammer le chat pour ces deux cas, l'utilisateur peut juste
      // recliquer sur le micro.
      if (event.error === "aborted" || event.error === "no-speech") {
        return;
      }

      const MESSAGES_ERREUR_MIC = {
        "not-allowed": "Je n'ai pas pu accéder à ton micro. Vérifie les autorisations du navigateur pour ce site.",
        "service-not-allowed": "Je n'ai pas pu accéder à ton micro. Vérifie les autorisations du navigateur pour ce site.",
        "network": "La reconnaissance vocale a besoin d'une connexion internet stable. Vérifie ta connexion et réessaie.",
        "audio-capture": "Aucun micro détecté. Vérifie qu'un micro est bien branché et sélectionné dans les paramètres de ton navigateur.",
        "language-not-supported": "La langue détectée n'est pas supportée par la reconnaissance vocale de ton navigateur.",
      };

      const message = MESSAGES_ERREUR_MIC[event.error]
        || `La reconnaissance vocale a échoué (${event.error}). Réessaie, ou tape ta question directement.`;

      ajouterMessageChat("assistant", message);
    };

    reco.onend = () => {
      ecouteEnCours = false;
      chatMicBtn.classList.remove("is-recording");
      chatMicBtn.setAttribute("aria-pressed", "false");

      const texteFinal = transcriptionFinale.trim();
      if (texteFinal) {
        chatInputEl.value = texteFinal;
        envoyerMessageChat();
      }
    };

    return reco;
  }

  if (chatMicBtn) {
    if (!SpeechRecognitionAPI) {
      // Navigateur sans support (ex: Firefox) : bouton désactivé plutôt
      // qu'un clic qui ne ferait jamais rien.
      chatMicBtn.disabled = true;
      chatMicBtn.title = "La reconnaissance vocale n'est pas supportée par ce navigateur (essaie Chrome ou Edge).";
    } else {
      chatMicBtn.addEventListener("click", () => {
        if (ecouteEnCours) {
          reconnaissanceVocale.stop();
          return;
        }

        transcriptionFinale = "";
        chatInputEl.value = "";
        reconnaissanceVocale = creerReconnaissanceVocale();

        try {
          reconnaissanceVocale.start();
          ecouteEnCours = true;
          chatMicBtn.classList.add("is-recording");
          chatMicBtn.setAttribute("aria-pressed", "true");
        } catch (erreur) {
          ecouteEnCours = false;
          chatMicBtn.classList.remove("is-recording");
        }
      });
    }
  }

  if (chatSendBtn) {
    chatSendBtn.addEventListener("click", envoyerMessageChat);
    chatInputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter") envoyerMessageChat();
    });

    if (chatFileInput) {
      chatFileInput.addEventListener("change", () => {
        const fichier = chatFileInput.files && chatFileInput.files[0];
        chatFileInput.value = ""; // permet de re-choisir le même fichier plus tard
        if (fichier) deposerFichierDepuisChat(fichier);
      });
    }
  }

  // ═══════════════════════════════════════════════
  // Centre d'aide — icône "Aide" en haut, panneau à 3 sections
  // (Guides par établissement / Vidéos conseillées / Conseils de rédaction)
  // ═══════════════════════════════════════════════
  const btnAide = document.getElementById("btn-aide");
  const aideOverlay = document.getElementById("aide-overlay");
  const aideClose = document.getElementById("aide-close");
  const aideSections = document.querySelectorAll(".aide-section");

  let guidesDejaCharges = false;
  let videosDejaAffichees = false;
  let redactionDejaAffichee = false;

  function ouvrirAide() {
    aideOverlay.hidden = false;
  }

  function fermerAide() {
    aideOverlay.hidden = true;
  }

  if (btnAide) btnAide.addEventListener("click", ouvrirAide);
  if (aideClose) aideClose.addEventListener("click", fermerAide);
  if (aideOverlay) {
    aideOverlay.addEventListener("click", (e) => {
      if (e.target === aideOverlay) fermerAide(); // clic sur le fond, pas le panneau
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && aideOverlay && !aideOverlay.hidden) fermerAide();
  });

  aideSections.forEach((section) => {
    const toggle = section.querySelector(".aide-section-toggle");
    const corps = section.querySelector(".aide-section-body");
    const nomSection = section.dataset.section;

    toggle.addEventListener("click", async () => {
      const estOuvert = !corps.hidden;
      corps.hidden = estOuvert;
      section.classList.toggle("is-open", !estOuvert);

      if (estOuvert) return; // on vient de fermer, rien à charger

      if (nomSection === "guides") {
        await afficherSectionGuides(corps);
      } else if (nomSection === "videos") {
        afficherSectionVideos(corps);
      } else if (nomSection === "redaction") {
        afficherSectionRedaction(corps);
      }
    });
  });

  // ── Guides par établissement (chargés depuis le backend) ─────
  async function afficherSectionGuides(corps) {
    if (guidesDejaCharges) return; // déjà rempli lors d'une ouverture précédente
    corps.innerHTML = '<p class="aide-loading">Chargement des guides…</p>';

    try {
      const reponse = await fetch(`${API_BASE}/api/guides`);
      const guidesParInstitution = await reponse.json();

      corps.innerHTML = "";
      const institutions = Object.keys(guidesParInstitution);

      if (institutions.length === 0) {
        corps.innerHTML = '<p class="aide-vide">Aucun guide n\'a encore été déposé pour le moment.</p>';
        guidesDejaCharges = true;
        return;
      }

      institutions.forEach((institution) => {
        const bloc = document.createElement("div");
        bloc.className = "aide-guide-institution";

        const titre = document.createElement("p");
        titre.className = "aide-guide-institution-titre";
        titre.textContent = institution;
        bloc.appendChild(titre);

        const ul = document.createElement("ul");
        ul.className = "aide-guide-liste";
        guidesParInstitution[institution].forEach((nomFichier) => {
          const li = document.createElement("li");
          const a = document.createElement("a");
          a.href = `${API_BASE}/api/guides/${encodeURIComponent(institution)}/${encodeURIComponent(nomFichier)}`;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = `📄 ${nomFichier}`;
          li.appendChild(a);
          ul.appendChild(li);
        });
        bloc.appendChild(ul);
        corps.appendChild(bloc);
      });

      guidesDejaCharges = true;
    } catch (erreur) {
      corps.innerHTML = '<p class="aide-erreur">Impossible de charger les guides pour le moment.</p>';
    }
  }

  // ── Vidéos conseillées ────────────────────────────────────────
  // LISTE À COMPLÉTER TOI-MÊME avec les vraies vidéos que tu sélectionnes
  // sur YouTube (titre + URL exacte de la vidéo). Rien n'est deviné ici :
  // remplace/complète les entrées ci-dessous par tes propres choix.
  const VIDEOS_CONSEILLEES = [
    // { titre: "Comment structurer un rapport de PFE", url: "https://www.youtube.com/watch?v=XXXXXXXXXXX" },
    // { titre: "Bien citer sa bibliographie en APA 7", url: "https://www.youtube.com/watch?v=XXXXXXXXXXX" },
    // { titre: "Rédiger une conclusion générale efficace", url: "https://www.youtube.com/watch?v=XXXXXXXXXXX" },
  ];

  function afficherSectionVideos(corps) {
    if (videosDejaAffichees) return;
    corps.innerHTML = "";

    if (VIDEOS_CONSEILLEES.length === 0) {
      corps.innerHTML = '<p class="aide-vide">Aucune vidéo n\'a encore été ajoutée. Complète le tableau VIDEOS_CONSEILLEES dans app.js.</p>';
      videosDejaAffichees = true;
      return;
    }

    const ul = document.createElement("ul");
    ul.className = "aide-video-liste";
    VIDEOS_CONSEILLEES.forEach((v) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = v.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = `🎥 ${v.titre}`;
      li.appendChild(a);
      ul.appendChild(li);
    });
    corps.appendChild(ul);
    videosDejaAffichees = true;
  }

  // ── Conseils de rédaction + documents utiles ─────────────────
  const CONSEILS_REDACTION = [
    "Rédige d'abord un plan détaillé (chapitres et sous-parties) avant de te lancer dans l'écriture — ça évite les redites et les oublis.",
    "Une introduction générale doit annoncer clairement la problématique, le contexte et le plan du rapport.",
    "Chaque chapitre doit se terminer par une courte transition qui annonce le chapitre suivant.",
    "Utilise un style impersonnel et évite les tournures familières (« on », « je pense que »).",
    "Relis-toi à voix haute pour repérer les phrases trop longues ou mal construites.",
    "Vérifie que chaque affirmation importante est appuyée par une source citée.",
    "La conclusion générale doit répondre explicitement à la problématique posée en introduction, pas juste résumer.",
  ];

  // Documents génériques utiles pour N'IMPORTE QUEL rapport PFE (pas
  // propres à une institution précise — voir la section Guides pour ça).
  const DOCS_REDACTION = [
    { titre: "Guide de référence APA 7 (Scribbr)", url: "https://www.scribbr.fr/normes-apa/" },
  ];

  function afficherSectionRedaction(corps) {
    if (redactionDejaAffichee) return;
    corps.innerHTML = "";

    const ulConseils = document.createElement("ul");
    ulConseils.className = "aide-conseils-liste";
    CONSEILS_REDACTION.forEach((conseil) => {
      const li = document.createElement("li");
      li.textContent = conseil;
      ulConseils.appendChild(li);
    });
    corps.appendChild(ulConseils);

    if (DOCS_REDACTION.length > 0) {
      const titreDocs = document.createElement("p");
      titreDocs.className = "aide-docs-titre";
      titreDocs.textContent = "📄 Documents utiles";
      corps.appendChild(titreDocs);

      const ulDocs = document.createElement("ul");
      ulDocs.className = "aide-docs-liste";
      DOCS_REDACTION.forEach((doc) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = doc.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = doc.titre;
        li.appendChild(a);
        ulDocs.appendChild(li);
      });
      corps.appendChild(ulDocs);
    }

    redactionDejaAffichee = true;
  }
})();