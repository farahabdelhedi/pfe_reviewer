# Guide général de structure d'un rapport PFE (ENIS)
*Principes dégagés à partir de l'analyse d'un rapport PFE type — applicables quel que soit le nombre de chapitres ou le sujet*

---

## Idée centrale

Un rapport PFE n'a **pas de nombre de chapitres imposé** (2, 3, 4, 5... tout est possible selon la nature du projet). Ce qui est fixe, ce sont :
- les **pages préliminaires** obligatoires,
- une **logique narrative en 3 mouvements** que le rapport doit suivre, peu importe comment on découpe les chapitres,
- une **conclusion générale** et des **annexes bibliographiques**.

Le découpage en chapitres n'est qu'un outil de présentation : il doit suivre la logique du projet, pas un gabarit rigide.

---

## 1. Pages préliminaires (quasi toujours identiques)

| Élément | Rôle |
|---|---|
| Page de garde | Identification officielle (ENIS, ministère, jury, date, titre, auteur) |
| Résumés (français / anglais / arabe) | Synthèse du projet + mots-clés, pour chaque langue |
| Dédicaces | Facultatif mais courant, très personnel |
| Remerciements | Encadrants, entreprise, jury |
| Table des matières, liste des figures, liste des tableaux | Générées automatiquement |
| Liste des abréviations | Toutes les acronymes utilisés, ordre alphabétique |

Ces éléments sont quasi invariants d'un rapport à l'autre — c'est la partie la plus "formulaire" du document.

---

## 2. La logique narrative en 3 mouvements

Peu importe le nombre de chapitres choisi, un rapport PFE réussi raconte toujours la même histoire en trois temps. On peut la répartir en 2 chapitres, en 5, peu importe — c'est le **fil conducteur**, pas un plan figé.

### Mouvement 1 — Pourquoi ce projet ? (le contexte et le problème)
Répond à : *Quel est le problème, et pourquoi personne n'y a encore répondu correctement ?*

Ingrédients possibles (à choisir/adapter selon le sujet, pas tous obligatoires) :
- présentation de l'organisme d'accueil
- concepts théoriques nécessaires à la compréhension du domaine
- état de l'art / solutions existantes et leurs limites
- énoncé explicite de la problématique
- solution proposée en réponse à cette problématique
- méthodologie de gestion de projet adoptée (Scrum, etc.), backlog, planning

### Mouvement 2 — Comment le projet est-il pensé ? (la conception)
Répond à : *Quelle architecture, quels choix, pour répondre au problème posé ?*

Ingrédients possibles :
- spécification des besoins (acteurs, fonctionnel, non-fonctionnel)
- architecture globale du système
- choix technologiques justifiés (souvent via un tableau comparatif d'alternatives)
- description des mécanismes clés propres au projet (pipeline, algorithme, flux de données, modèle, etc.)

### Mouvement 3 — Comment est-ce concrètement réalisé et validé ? (la réalisation)
Répond à : *Le système fonctionne-t-il vraiment, et comment le prouve-t-on ?*

Ingrédients possibles :
- environnement technique et outils utilisés
- présentation de l'implémentation (API, interfaces, captures d'écran)
- scénario(s) de test ou d'utilisation concrets, de bout en bout
- évaluation des résultats / performance / limites observées

**Ce découpage en 3 mouvements peut donner :**
- 2 chapitres (contexte+conception fusionnés / réalisation)
- 3 chapitres (un par mouvement — le cas le plus courant)
- 4+ chapitres (si la conception ou la réalisation est assez riche pour être scindée en deux, ex. "Conception" puis "Implémentation" séparées de "Tests & évaluation")

Le nombre de chapitres doit refléter **le poids réel de chaque partie dans le travail effectué**, pas une convention arbitraire.

---

## 3. Introduction générale et conclusions de chapitre — logique, pas gabarit

- **Introduction générale** (hors chapitres) : contexte large → problème → mention rapide de l'organisme/stage → objectif du projet → annonce du plan (adapté au nombre réel de chapitres choisis).
- **Chaque chapitre**, quel que soit son contenu, s'ouvre sur une courte introduction (son rôle dans l'histoire globale) et se ferme sur une conclusion qui fait le pont vers le chapitre suivant. C'est ce qui donne l'impression de continuité même si le découpage varie.

---

## 4. Conclusion générale et perspectives

Quatre composantes, indépendamment du nombre de chapitres :
1. Rappel de ce qui a été concrètement réalisé
2. Apport ou enseignement du travail (pas juste "j'ai fini", mais "voici ce que cela montre")
3. Limites assumées honnêtement
4. Perspectives concrètes d'amélioration

---

## 5. Bibliographie / Webographie

- Numérotation par ordre de citation, format cohérent (souvent IEEE)
- Séparer sources académiques (papers, livres) et sources web (documentation, blogs) si le volume le justifie — sinon une seule liste suffit

---

## Principes transversaux (valables quel que soit le plan retenu)

- **Chaque figure/tableau** est numéroté, légendé, et commenté dans le texte — jamais isolé.
- **Les tableaux comparatifs** sont l'outil privilégié pour justifier un choix (technologie, outil, solution existante face à la vôtre) : ils montrent une démarche d'ingénieur plutôt qu'un choix arbitraire.
- **Chaque section théorique** doit se reconnecter explicitement au projet ("nous nous appuyons sur...", "cela justifie le choix de...") — un rapport PFE n'est pas un cours, c'est une démonstration.
- **La proportion des sections** doit refléter l'effort réel : si la conception a été le cœur du travail, elle doit occuper plus de pages que la présentation de l'organisme d'accueil.
- **Un terme/acronyme** est défini à sa première occurrence puis utilisé de façon uniforme.
- **La progression doit rester lisible** de bout en bout : un lecteur qui saute l'introduction d'un chapitre doit pouvoir deviner sa place dans l'histoire globale (contexte → conception → réalisation) grâce aux transitions.

---

## Comment décider de VOTRE découpage

Posez-vous ces questions plutôt que de copier un plan :
1. Mon projet a-t-il une phase de recherche/état de l'art suffisamment riche pour mériter son propre chapitre, ou peut-elle tenir en une section ?
2. Ma conception (architecture, choix techniques) est-elle complexe au point de nécessiter un chapitre dédié, ou peut-elle être regroupée avec l'implémentation ?
3. Ai-je plusieurs scénarios de test/validation distincts qui justifieraient un chapitre "Évaluation" séparé de l'"Implémentation" ?
4. Le volume de chaque partie est-il équilibré (un chapitre de 3 pages à côté d'un chapitre de 40 pages est un signal qu'il faut refondre le découpage) ?

La bonne structure est celle qui rend **votre** travail le plus clair — le nombre de chapitres est une conséquence de cette clarté, pas un point de départ.
