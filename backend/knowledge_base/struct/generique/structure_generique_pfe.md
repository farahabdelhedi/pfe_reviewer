# Structure obligatoire commune à tout rapport PFE tunisien

## Sources
Ce document synthétise UNIQUEMENT les éléments structurels qui
convergent entre plusieurs guides officiels tunisiens réels et
indépendants, tous publiés sur des domaines universitaires officiels
(.rnu.tn) :

- Institut Supérieur de Gestion Industrielle de Sfax (ISGIS), *Guide de
  rédaction du rapport de PFE* — https://isgis.rnu.tn
- Institut Supérieur des Études Technologiques de Jendouba (ISET
  Jendouba), *Guide de Rédaction du rapport de PFE* — http://www.isetj.rnu.tn
- Faculté des Sciences de Gafsa (FSGF), *Guide de rédaction de mémoire
  de PFE* — https://fsgf.rnu.tn

**Principe de construction** : un élément n'est retenu dans ce document
GÉNÉRIQUE que s'il apparaît (explicitement ou par convention forte) dans
plusieurs de ces guides indépendants. Les exigences propres à une seule
institution (mise en page précise, nombre de pages exact, police
imposée...) ne sont volontairement PAS incluses ici — elles varient
d'un établissement à l'autre et doivent être ajoutées dans le dossier
`guides/<institution>/` correspondant, pas dans ce fichier générique.

## Éléments structurels obligatoires (convergence confirmée)

### Page de garde
Les trois guides font référence à un modèle de page de garde officiel
propre à leur établissement — la page de garde elle-même est donc une
exigence universelle, même si son contenu exact varie.

### Sommaire / table des matières
Élément standard attendu en début de document, listant les chapitres et
leur pagination.

### Remerciements
Section courte, factuelle, en début de rapport.

### Résumé (et éventuellement abstract)
Un résumé concis du travail réalisé, distinct de l'introduction.

### Introduction générale
Doit poser le contexte (mise en situation), la problématique, les
objectifs, et annoncer le plan du rapport. Convergence explicite ISGIS
et ISET Jendouba : l'introduction ne doit **jamais** dévoiler les
résultats du travail.

### Chapitres numérotés et séparés
Les trois sources s'accordent sur un développement organisé en
chapitres numérotés. Le guide FSGF va jusqu'à imposer une page
séparatrice avant chaque chapitre — signe fort que le découpage en
chapitres distincts est une convention largement partagée, pas propre
à une seule école.

### Conclusion générale
Convergence explicite ISGIS et ISET Jendouba : la conclusion doit
reprendre les objectifs annoncés en introduction et présenter les
résultats comme des réponses aux problèmes posés — pas une simple
clôture formelle.

### Bibliographie
Présente dans les trois guides. Convergence sur deux règles précises
(ISGIS, ISET Jendouba, FSGF) :
- Toute référence citée dans la bibliographie doit être mentionnée au
  moins une fois dans le corps du texte (et vice versa).
- Les sources non contrôlées (moteurs de recherche, Wikipedia citée
  nommément par un des guides) sont déconseillées comme référence
  académique.

## Ce qui N'EST PAS retenu ici (variable selon l'institution)
- Nombre de pages maximal (ex: 60 pages pour FSGF — peut différer
  ailleurs).
- Police, marges, interligne, mise en forme typographique précise.
- Nombre exact de chapitres attendu.
- Présence ou non d'une dédicace (mentionnée dans certains guides,
  absente d'autres).

Si tu connais l'institution précise d'un rapport, privilégie toujours
le guide propre à cette institution (dossier `guides/<institution>/`)
pour ces points — ce document générique ne sert que de repli quand
l'institution n'est pas identifiée par `detecter_institution()`.
