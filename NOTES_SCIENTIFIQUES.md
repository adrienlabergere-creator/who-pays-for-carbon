# Notes scientifiques (revue du code, décembre 2026)

Ce fichier liste les points relevés pendant la revue du code qui touchent, ou pourraient toucher, la méthode.
Aucun de ces points n'a été corrigé dans le code : les hypothèses, les formules et les paramètres par défaut
sont inchangés. Ils sont signalés ici pour que l'équipe décide. Les notes sont en français, comme l'interface
de l'application ; le code, le README et le papier restent en anglais.

## Ce qui a été vérifié

Le refactoring (sorties isolées du mode quick, paramètres explicites au lieu de modifier `config`, découpage de
`main.py`, gestion des avertissements, contrôle des tirages du bootstrap) ne change aucun résultat. Pour le
vérifier sans les données Bloomberg, l'ancien code (commit 789d745) et le nouveau ont été lancés sur les mêmes
entrées : les fichiers publics du dépôt, plus un export Bloomberg synthétique et des fichiers TPI synthétiques
(même format, valeurs aléatoires). Résultat, en mode complet comme en mode quick : tous les CSV de
`results/tables` et de `data/processed`, et les fichiers `.tex` de `paper/tables`, sont identiques à l'octet
près, et les neuf figures sont identiques au pixel près. `summary.json` contient seulement deux clés nouvelles
(`draw_diagnostics`, `run`).

Le script de comparaison est dans le dépôt : `scripts/compare_outputs.py`. Sa docstring donne la procédure
complète (deux copies du dépôt avec `git worktree`, un export Bloomberg synthétique créé par
`scripts/compare_outputs.py --synthetic-bloomberg`, puis la comparaison dossier par dossier). Chacun peut donc
refaire la vérification, et la refaire avec le vrai fichier Bloomberg.

Ce test montre que le code fait le même calcul qu'avant. Il ne reproduit pas les chiffres du rapport, qui
demandent le vrai fichier Bloomberg.

## Points à discuter

1. Le plus important : des tirages du bootstrap où le contrôle de siège n'est pas estimé. Dans le bootstrap de
   θ (rééchantillonnage par secteur) et dans la propagation des scores de mispricing, environ 11 % des tirages
   (224 sur 2 000, et 103 refits sur 1 000 dans la propagation) ont une matrice de régression de rang
   incomplet. Ces comptes viennent du test sur données synthétiques ; la régression sur les multiples utilise
   pourtant les vraies données de valorisation (`data/processed/companies.csv`), donc l'ordre de grandeur
   devrait être le même avec le vrai fichier. La cause : seules deux entreprises ont un siège hors d'Europe
   (ZIM et CEMEX). Quand aucune des deux n'est tirée (probabilité 0,9^10 x 0,875^8, soit environ 12 %), la
   variable `europe_hq` est constante et se confond avec la constante. statsmodels renvoie alors la solution de
   norme minimale, ce qui revient à estimer θ sans le contrôle de siège dans ces tirages. Ils étaient déjà
   inclus avant (l'avertissement était masqué par `warnings.filterwarnings("ignore")`) ; ils sont gardés, mais
   désormais comptés dans le journal et dans `summary.json` (`draw_diagnostics`). Deux suites possibles :
   le mentionner dans le papier (section sur l'incertitude de θ), ou refaire l'estimation sans ce contrôle et
   comparer. Rééchantillonner en gardant au moins une entreprise non européenne serait une troisième option.
   Les deux dernières changeraient les intervalles de θ et des scores.

2. Couverture du ciment. Le dénominateur de `coverage.csv` prend les codes d'activité 6 et 29 du registre, mais
   deux comptes de cimenteries rattachés à l'échantillon sont enregistrés sous le code 30 (chaux), soit 0,28 Mt
   en 2025. Ils sont dans le numérateur et pas dans le dénominateur : la couverture du ciment est surestimée
   d'environ 0,3 point (61,98 % au lieu d'environ 61,65 %). Effet négligeable, mais facile à corriger.

3. Intervalle du pricing gap. L'intervalle à 90 % ne reprend que l'écart-type du pass-through implicite, pas
   l'incertitude sur la valeur des quotas (PV_opp) ni sur le pass-through supposé. C'est déjà indiqué dans le
   papier (légende de la figure `fig:twofig` : « 90% CI from π̂_s only ») et dans l'application. Rien à faire,
   sauf si l'équipe veut un intervalle plus complet.

4. Dépendance à l'ordre des entreprises. Dans `exposure.run`, un seul générateur aléatoire par scénario est
   utilisé à la suite pour toutes les entreprises. Les tirages d'une entreprise dépendent donc de sa position
   dans `universe.csv` : ajouter ou déplacer une entreprise change légèrement les résultats des autres. C'est
   reproductible à graine fixée, mais pas stable si l'univers change. Une graine par entreprise réglerait ce
   point (et changerait tous les chiffres une fois).

5. Imputation du levier. Dans `valuation.prepare`, une dette nette / EBITDA manquante est remplacée par 0
   sans message. Aucune entreprise n'est concernée avec les données actuelles ; le contrôle des entrées le
   signale maintenant si cela arrive.

6. TPI absent lors d'un recalcul complet. Si les fichiers TPI ne sont pas présents, `make run` saute le test
   de robustesse TPI : `summary.json` n'a plus la clé `tpi_robustness` et l'ancien `tpi_targets.csv` reste en
   place sans être recalculé. Le rapport cite ces résultats : il faut donc les fichiers TPI pour une
   reproduction complète.

7. Figure 2. L'axe (symlog) ne montre pas les valeurs négatives : le 5e centile de la Climate VaR est négatif
   pour six compagnies aériennes. C'est déjà indiqué dans la légende de la figure `fig:cvar` du papier
   (« Lower bounds below zero, a windfall, are not shown ») ; l'application, elle, montre ces valeurs.

8. Fichier `results/run_quick.txt`. C'est un ancien journal du mode quick avec 37 entreprises (constructeurs
   automobiles inclus). Il ne correspond plus à l'univers actuel de 28 entreprises ; il peut être supprimé.
