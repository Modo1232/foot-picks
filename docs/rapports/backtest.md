# Rapport BACKTEST v1 (29/11/2026) — l'outil ne place jamais de pari

> **Corrections après audit (objections 15–25, phase 3 ; 30/11/2026, agent BACKTEST)**
> - **15 (majeur) — corrigée.** La CLV positive du « filtre seul » et des variantes v2 était un artefact de la dévigoration
>   proportionnelle sur cotes longues. Toute MESURE (CLV, proba équitable de clôture, référence du filtre CLV en backtest et
>   `consensus_fair_probs` en direct, CLV du go/no-go) utilise désormais « power » (`metrics.devig_method: power`) ; la
>   proportionnelle reste affichée en sensibilité. **C'est une correction de mesure, pas un réglage** : aucune autre règle ni aucun
>   paramètre n'a changé (journal : `correction_mesure`). Fonctions exportées pour le direct : `footpicks.backtest.metrics.clv_from_close`,
>   `fair_probs`, `devig_method` (branchement dans `picks/settle` : agent PROPOSITIONS).
> - **16 (majeur) — corrigée / documentée.** « Sans marché · FR simulée » (+9,6 %) : artefact (0 pari gagné sur 18, cote moyenne 15,1 ;
>   power : +0,07 %). Lignes FR simulée à cote moyenne > 6 marquées « artefact de simulation » dans le HTML.
> - **17, 18, 20, 21, 25 — traitées par l'agent PROPOSITIONS** (`picks/`, `cli.py`, `data/`, `scripts/`). 18 et 20 : tests d'audit passés, xfail retirés.
> - **19 (mineur) — corrigée.** 0,775 venait de DC et GBM v1 ; ré-estimé sur le mélange v2 (2223 + pseudo-test, paires du même relevé) :
>   0,996 [0,881 ; 1,118], produit non rejeté ; config mise à jour ; combinés toujours désactivés.
> - **22 (mineur) — corrigée.** Tri stable (date, match_id) dans Dixon-Coles ; test : une saison est identique bit à bit avec ou sans saisons futures ; xfail retiré.
> - **23 (mineur) — documentée.** La décision sur les absences (`abs_` rejeté) a regardé le pseudo-test (2324 → 2425).
> - **24 (mineur) — corrigée.** Doublons retirés avant Holm : 14 variantes v2 distinctes sur 42.

**ARGENT RÉEL : NON.** Aucune variante n'est significative après correction de Holm (0/18 en holdout, 0/12 en validation).
La CLV moyenne est négative partout (≈ −5 à −7 % pour le mélange) : les cotes prises sont moins bonnes que la clôture équitable.
Le ROI positif du holdout (+14,3 %) repose sur 60 petites mises (18,50 € misés au total) et son IC95 contient largement 0.
Rapport complet : `docs/backtest_v1.html`. Lancement unique du holdout : `docs/rapports/holdout_run.log`.

## Ce qui a été lancé
- `python -m footpicks.backtest.run --phase validation` (2223-2425, 5 330 matchs ; 2526 jamais chargée), puis
  `--phase holdout` **une seule fois** (2526, 1 752 matchs) après GO du chef de projet. Un 2e lancement est refusé sans `--force`.
- Probas : `predict_walk_forward` (params figés). Aucun paramètre réglé : seuils, marge, mises viennent de `config.yaml`.
- Variantes pré-enregistrées : {mélange, DC, GBM} × {FR simulée, Bet365 réelle} × {règles, à plat} = 12, plus 6 en holdout
  avec la référence « moyenne du marché » (avg_* sans marge pour toute la saison 2526). Principale : mélange + FR simulée + règles.
- **Résultat principal = holdout 2526.** La validation a servi à choisir la variante de modèle et l'ablation : elle est **optimiste**.

## Résultats de la variante principale
| | Validation (optimiste) | Holdout 2526 | août-déc 2025 | janv-mai 2026 |
|---|---|---|---|---|
| propositions (simples/combinés) | 190 (190/0) | 60 (54/6) | 52 | 8 |
| ROI [IC95 bootstrap par journée] | −4,6 % [−25,9 ; +16,7] | +14,3 % [−13,7 ; +37,6] | +19,1 % [−9,5 ; +43,7] | −70,9 % |
| p unilatérale (brute / Holm) | 0,67 / 1,00 | 0,14 / 1,00 | — | — |
| réussite / cote moyenne | 31,1 % / 4,56 | 45,0 % / 2,72 | | |
| CLV moyenne (part > 0) | −6,91 % (14 %) | −6,49 % (15 %) | −5,16 % | −15,1 % |
| bankroll 100 € → / drawdown max | 98,12 € / 6,85 € | 102,64 € / 2,42 € | | |
| pire série de pertes | 23 paris (3,80 €) | 7 paris (2,20 €) | | |
Holdout : 4 mois rentables sur 6. Ventilation : 1X2 53 paris (+19 %), DC 1, combinés 6 (−71 %, 1 gagné).
En janv-mai 2026, Pinnacle disparaît (100/950 matchs cotés) : la variante principale ne parie presque plus.

## Stratégie à plat et autres variantes (ROI ; aucune significative après Holm)
- À plat mélange + FR simulée : validation 376 paris −11,5 % ; holdout 85 paris −6,5 % [−32,7 ; +20,8].
- Bet365 réelle, mélange + règles : validation −0,1 % (740), holdout +6,9 % (243). À plat : +0,5 % / +3,7 %.
- Repli moyenne (holdout seul), mélange + règles : 172 paris, +5,0 % [−12,1 ; +22,2], CLV −5,2 % (61 CLV en repli avgc) ;
  août-déc +8,2 % (93), janv-mai +0,7 % (79). À plat : −0,3 % (318).
- Dixon-Coles seul : −24 à −49 % en règles (STOP à 50 € atteint) ; GBM : de −15 % à +8,5 %, à plat toujours < 0.
- Repère : un parieur aléatoire face à 6,5 % de marge ≈ −6 %. Les variantes « à plat » (les plus nombreuses) sont proches de ce repère ou en dessous.

## Qualité des probabilités (log loss, échantillon commun avec Pinnacle)
| | 1X2 val. | 1X2 holdout | O/U val. | O/U holdout | BTTS val. / holdout |
|---|---|---|---|---|---|
| Mélange | 0,9646 | 0,9599 | 0,6690 | 0,6811 | 0,6821 / 0,6844 |
| Pinnacle ouverture | 0,9655 | 0,9628 | 0,6691 | 0,6807 | — |
| Pinnacle clôture | 0,9628 | 0,9641 | 0,6668 | 0,6775 | — |
Le mélange égale Pinnacle ouverture parce qu'il l'utilise en entrée. En holdout 1X2 il fait un peu mieux que les deux Pinnacle
sur 898 matchs (clôture anormalement faible cette saison) ; en O/U il reste derrière la clôture. Calibration par déciles correcte (HTML).

## Règles implémentées (`propose_day`, fonction pure réutilisable)
Edge = p × cote − 1 > 0 ; simple : cote ≥ 1,50, une sélection par match (meilleure EV en €) ; combiné : 2 matchs différents,
chaque jambe d'edge > 0, cote ≥ 1,50, proba = produit (indépendance supposée), mise ÷ 2 **après** le plafond (combiné ≤ 1 €) ;
Kelly 1/4 × bankroll courante, plafond 2 €, 4 €/jour, arrondi au 0,10 € le plus proche, < 0,10 € → rien ; option d'EV maximale
parmi {aucune, 1 simple, 2 simples, 1 combiné, 1 simple + 1 combiné (même sélection interdite)} ; égalité → mise totale la plus faible ;
STOP définitif à 50 €. Journée = date calendaire (l'heure de coup d'envoi n'est jamais utilisée). CLV = log(cote / clôture équitable).
FR simulée : un marché sans Pinnacle ouverture est non pariable (règle appliquée par marché, 1X2/DC et O/U séparément).

## Tests (`tests/test_backtest.py`, 22 tests ; suite complète : 95 passés, 1 ignoré)
Cote min., max. 2 par jour, plafonds 2 €/4 € (et plafond journalier quand il s'applique), combiné ½ et jambes de matchs différents,
stop permanent à 50 €, rien si aucun candidat, Kelly et arrondi, cotes FR/Bet365/moyenne, CLV et repli avgc, Holm/bootstrap.
Anti-fuite : `propose_day` refuse toute colonne de résultat ou de clôture ; un espion vérifie que le moteur ne lui passe que des
colonnes pré-match ; modifier les résultats du jour J ne change pas les décisions du jour J ; probas inchangées pour les matchs
≤ D quand on perturbe résultats et clôtures ≥ D (synthétique, 2 dates ; vraie base EPL 2425, 1 date). CLI : holdout lancé une fois,
refus, `--force` journalisé, HTML et résumé < 30 lignes.

## Points à signaler
- Correctif MODÈLE (repli moyenne marché en entrée, `market_probs(fallback_avg=True)`) arrivé pendant mon travail : les log loss de
  validation sont inchangés à 4 décimales, mais les probas du mélange bougent (écart max 0,0026) et la variante principale passe de
  197 propositions / −9,7 % à 190 / −4,6 %. Chiffres ci-dessus = version finale, celle figée pour le holdout.
- Le résumé imprimé au lancement du holdout était tronqué (29 lignes) : mise en forme corrigée et résumé/HTML régénérés depuis
  les résultats sauvegardés, **sans recalcul** (entrées RÉÉDITION et NOTE dans le journal).
- Lors d'une exécution sous forte contention CPU (un autre pytest en parallèle), le test anti-fuite synthétique a échoué une fois,
  puis a passé à chaque relance (une isolée, deux suites complètes). Cause non établie (piste : non-déterminisme multi-thread de LightGBM). À surveiller.
- Limites : pas de xG, ni blessures ni compos ; cotes FR simulées (marge uniforme) ; Pinnacle absent après mi-janvier 2026 ;
  indépendance des combinés ; heure de relevé des cotes d'ouverture approximative ; les modèles connaissent le samedi pour un match du dimanche.

## v2 — règles (29/11/2026 ; rien relancé sur 2526 ; tests : `tests/test_backtest_v2.py`)
- Conservé : cote ≥ 1,50, 0 à 2 propositions par décision, Kelly 1/4, 2 €/pari, 4 €/décision, bankroll 100 €, STOP à 50 €.
- **Combinés désactivés par défaut** (`picks.combos.enabled: false`). Activés, ils ne partagent jamais un MATCH avec un simple (objection 13)
  et leur proba = produit × min(1, `joint_ratio`) avec un avertissement (`combo_joint_factor`).
- **Test d'indépendance** (`python -m footpicks.backtest.combos`, validation 2223-2425, IC95 bootstrap par date, 2 000 tirages) :
  fréquence « deux jambes gagnantes » / moyenne(p1 × p2), paires du même jour, matchs différents.
  | échantillon | n paires | obs. | ratio / produit **modèle** | ratio / produit **marché** (Pinnacle) | corr. résidus |
  |---|---|---|---|---|---|
  | combinés proposés par la v1 (12 variantes) | 140 | 0,264 | 0,822 [0,611 ; 1,045] | 1,021 [0,753 ; 1,292] | −0,12 [−0,29 ; +0,05] |
  | candidats edge > 0 (6 couples modèle × cotes) | 141 544 | 0,150 | **0,775 [0,745 ; 0,804]** | 0,978 [0,940 ; 1,014] | +0,001 [−0,006 ; +0,008] |
  | toutes les sélections cotées | 200 000 | 0,250 | 0,998 [0,992 ; 1,004] | 0,998 [0,992 ; 1,004] | +0,001 |
  | contrôle positif : nul + moins de 2,5 buts, même match | 5 269 | 0,184 | 1,496 [1,41 ; 1,58] | 1,523 [1,44 ; 1,61] | +0,29 |
  Lecture : entre deux matchs différents, **l'indépendance n'est pas rejetée** (aucune des 4 strates championnat × marché ne la rejette à 5 % ;
  même championnat, toutes cotes : 0,983 [0,960 ; 1,005], légère tendance négative à surveiller ; le contrôle positif prouve que le test détecte une dépendance). Mais le **produit des probas du modèle** sur des jambes
  choisies pour leur edge est rejeté : 22 % de « deux gagnantes » en moins que prévu (blend + FR simulée : 0,62 [0,32 ; 0,99] ; DC 0,67-0,70 ;
  GBM 0,83-0,85 ; blend + Bet365 1,05 [0,91 ; 1,19]). C'est la malédiction du vainqueur (p surestimée sur chaque jambe), au carré dans un combiné.
  D'où, en config : `product_rejected: true, joint_ratio: 0.775` (valeur du test, pas réglée sur un ROI).
  **Objection 19 (30/11/2026)** : ce 0,775 était estimé sur DC et GBM v1 (6 couples à poids égal, probas v1, paires « même date »), pas sur le modèle utilisé ;
  ré-estimé sur le mélange v2 (2223-2425, paires du même relevé, `python -m footpicks.backtest.combos --v2`) : 0,996 [0,881 ; 1,118] → config `product_rejected: false, joint_ratio: 0.996`.
- **−71 % des combinés v1 (holdout, lecture des résultats figés)** : 6 combinés, 1,20 € misés, 1 gagné, −0,85 €. Avec les probas du marché,
  on attendait 1,55 gagné et P(≤ 1 gagné) = 51 % (41 % avec le modèle) : **le chiffre est du bruit**. La structure est ailleurs : double marge
  ⇒ espérance ≈ (1/1,065)² − 1 ≈ −12 %, plus la surestimation du modèle ci-dessus. (Les « 8 paris » à −70,9 % sont la variante principale en janv-mai 2026, autre sujet.)
- **Filtre CLV** (`picks.clv_filter`, `min_market_edge: 0.02` fixé a priori = 2 × la CLV moyenne exigée au go/no-go) : cote > 1/p_marché × 1,02 ET edge modèle > 0.
  p_marché = moyenne `avg_*` sans marge (repli Pinnacle) ; Bet365 est dans cette moyenne et ne peut pas en être retiré ; en direct, `consensus_fair_probs`
  exclut le bookmaker proposé (The Odds API). Honnêtement : la cote FR simulée vaut 1/(p_Pinnacle × 1,065), elle ne passe que si p_moyenne/p_Pinnacle > 1,086
  (rare, surtout des outsiders) ; `fr_avg` ne passe jamais. Validation (comptage, sans ROI) : FR simulée 6 candidats passent sur 376 (edge > 0, cote ≥ 1,50) ;
  Bet365 99 sur 2 137. Le backtest v2 « FR simulée » aura donc presque 0 proposition : c'est attendu ; le filtre n'a de sens qu'en direct (vraies cotes Winamax/Betclic).
- **Horloge** (`backtest.group_by: cutoff`) : une décision par relevé (`info_cutoff`, ven./mar. 12:00) avec tous les matchs de la fenêtre ; bankroll = paris dont
  `result_time` < relevé ; plafonds par relevé (donc ≤ 4 propositions/semaine) ; `group_by: date` reproduit la v1. Essais consignés dans `docs/essais/configurations.jsonl`.

## v2 — résultats après audit (30/11/2026 ; `PYTHONPATH=src python -m footpicks.backtest.v2 run` ; rapport `docs/backtest_v2.html`)
**ARGENT RÉEL : NON. La v2 ne bat pas le marché.** Mesure « power » (objection 15) ; règles et paramètres inchangés ; probas en cache
(aucun réentraînement). 0 variante v2 significative après Holm (14 variantes distinctes, 42 avant dédoublonnage). En pseudo-test, la CLV
power des propositions Bet365 v2 est négative (mélange −4,3 % [−10,8 ; +1,4], 6 paris ; sans marché −1,0 % [−11,4 ; +9,8], 5 paris),
sous le seuil go/no-go de +1 %. **Le « filtre seul +0,4 % » du rapport précédent était un artefact de la méthode proportionnelle
(power : −4,45 %**, 1 638 sélections Bet365 1617-2425, calcul de l'auditeur ; mêmes sélections du pseudo-test : −5,1 %). Le modèle sans marché perd
≈ 20·10⁻³ de log loss contre Pinnacle partout (inchangé).
- Protocole : `predict_walk_forward(version="v1")` contre `version="v2"` (`blend_`, `nomkt_`) sur les **mêmes match_id** (5 330 + 1 752),
  règles v2 de config.yaml, cotes FR simulée / Bet365 / repli moyenne, 100 € par période, IC par bootstrap des relevés. Lancement journalisé
  (`backtest_v2` ×3, `holdout` ×1 pour 2526 = **GRILLÉE**). Le recalcul a été lancé deux fois (11:31, 11:33) : le premier comptait les doublons
  parmi les « significatives » et n'avait pas de plancher de p-valeur (2 variantes à 1 et 5 paris données significatives à tort) ; seul le second est
  retenu (note dans `correction_mesure`).
- **p-valeur** : plancher 0,5^D (test du signe, D = relevés) ajouté au bootstrap ; sans lui, un seul pari gagnant (2526, sans marché, cote 5,5) sortait p = 10⁻⁴.
  Négligeable dès 14 relevés (v1 et l'ancien v2 non concernés).

| Log loss 1X2 (Brier) | Mélange v1 | Mélange v2 | Sans marché v2 | Pinnacle ouv. | Pinnacle clô. |
|---|---|---|---|---|---|
| Validation 2223 (1 826) | 0,9783 | 0,9786 (0,5826) | 0,9966 (0,5943) | 0,9775 (0,5818) | 0,9749 (0,5802) |
| Pseudo-test 2324-2425 (3 504) | 0,9574 | 0,9570 (0,5686) | 0,9796 (0,5838) | 0,9593 (0,5700) | 0,9565 (0,5681) |
| 2526 GRILLÉE (898 avec Pinnacle) | 0,9598 | 0,9603 (0,5714) | 0,9834 (0,5854) | 0,9628 (0,5725) | 0,9641 (0,5736) |
(Inchangées : la correction ne touche que la mesure des paris.)

| Bet365 réelle, simples : n (gagnés) / ROI / **CLV power [IC95]** / CLV prop. | Validation 2223 | Pseudo-test 2324-2425 | 2526 GRILLÉE |
|---|---|---|---|
| Mélange v1 | 4 (2) / +68 % / **+7,8 %** [+3,6 ; +12,0] / +8,9 % | 4 (0) / −100 % / **−7,2 %** [−16,9 ; −1,6] / −5,3 % | 2 (1) / +83 % / **−8,0 %** / −4,5 % |
| Mélange v2 | 5 (2) / +86 % / **+5,9 %** [+1,8 ; +12,0] / +7,1 % | 6 (1) / −34 % / **−4,3 %** [−10,8 ; +1,4] / −2,1 % | 2 (1) / +136 % / **−8,0 %** / −4,5 % |
| Sans marché v2 | 3 (1) / −49 % / **+4,8 %** [−1,7 ; +11,1] / +5,5 % | 5 (3) / +223 % (p 0,031, Holm 0,44) / **−1,0 %** [−11,4 ; +9,8] / +0,4 % | 1 (1) / +450 % / **−2,2 %** / +1,8 % |
| Filtre CLV seul, sans modèle : power (n) / prop. d'avant l'audit (n) | **+5,2 %** (6) / +1,5 % (65) | **−2,8 %** (11) / +0,4 % (157) ARTEFACT | **−12,8 %** (3) / +1,8 % (74) |
| Toutes sélections Bet365 (cote ≥ 1,50) : power / prop. | −6,1 % / −5,3 % | −7,0 % / −5,9 % | −6,6 % / −5,4 % |
- **Lecture** : le filtre mesuré en power est beaucoup plus sévère sur les cotes longues : 1 à 6 propositions par période et par modèle (cote moyenne ≈ 4-5),
  contre 28 à 100 avant. Avec si peu de paris, ROI et CLV sont du bruit. La CLV positive de la **validation** (5 paris, saison où la v2 a été choisie,
  optimiste) ne se retrouve pas en pseudo-test (négative pour les trois modèles) ni en 2526. Aucune variante ne passe le seuil de +1 % en pseudo-test.
- **Sensibilité « avant / après »** (HTML) : les paris du rapport précédent (filtre et clôture proportionnels), remesurés en power sans refaire la simulation :
  pseudo-test mélange v2 −1,0 % → **−6,0 %**, sans marché +0,5 % → **−5,7 %**, mélange v1 +0,2 % → −4,8 % ; validation sans marché +2,2 % → −2,4 %.
- **« Sans marché v2 · FR simulée » (+9,6 % [+4,0 ; +17,1] avant l'audit) : artefact.** 0 pari gagné sur 18, cote moyenne 15,1 : la cote FR simulée recopie
  Pinnacle ouverture, le filtre gardait des lignes où Pinnacle ≫ moyenne et la clôture proportionnelle sous-estimait la cote équitable des outsiders.
  En power : +0,07 % (validation), −12,3 % en pseudo-test (0 gagné sur 36). Avec le filtre power, cette variante n'a plus aucune proposition ; FR simulée : 0
  partout sauf 1 pari en 2526 (sans marché) ; **repli moyenne : 0** partout (attendu).
- **Combinés** (variante « activés ») : 0 combiné proposé → identique aux simples (doublons retirés du Holm). Ratio ré-estimé (objection 19) : 0,996 ;
  contrôle non journalisé : 0 combiné aussi avec ce ratio.
- **Absences (diagnostic, relevé tardif, 2425 couverts)** : log loss 1X2 sans abs_ 0,9635, **avec abs_ 0,9710 (pire)** ; paris Bet365 clôture 9 / 7
  (CLV power −2,2 % / −2,6 %) : échantillon minuscule. **La décision de rejeter abs_ a regardé le pseudo-test** (objection 23 : 2223 n'a aucune
  couverture, le groupe a été jugé sur 2324 → 2425) ; prudente, mais ces saisons ne sont plus vierges pour abs_.
- **Tests multiples** : Holm sur 14 variantes v2 distinctes (42 = 3 périodes × 2 modèles × 3 sources × combinés oui/non + 6 absences ; doublons = même
  suite de paris dans la même période) : 0 significative. `count_trials()` = 120 lignes (dont 87 de sélection de modèle).
- **Marges FR réelles** (notebook `notebooks/peut_on_battre_winamax_betclic.ipynb`, 55 matchs relevés fin novembre 2026, petit échantillon) :
  1X2 Betclic ≈ 11 %, Winamax ≈ 14 %, Pinnacle ≈ 4 % : l'hypothèse « FR simulée » à 6,5 % est **optimiste**.
- Tests : `tests/test_backtest*.py`, `tests/test_models*.py`, `tests/audit` passent. Limites : pas de xG, pas de compos, absences sans date de publication,
  2526 grillée, cotes FR simulées (construites en proportionnelle, règle de simulation inchangée), probas en cache calculées avant le tri stable de DC
  (écart ≤ 1,5·10⁻⁴), API-Football suspendu.
