# Rapport BACKTEST v1 (29/11/2026) — l'outil ne place jamais de pari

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

## v2 — résultats (30/11/2026 ; `PYTHONPATH=src python -m footpicks.backtest.v2 run` ; rapport `docs/backtest_v2.html`)
**ARGENT RÉEL : NON. La v2 ne bat pas le marché.** 0 variante v2 significative après Holm (42 variantes) ; en pseudo-test, la CLV des
propositions Bet365 v2 (mélange −1,0 % [−4,0 ; +2,0], sans marché +0,5 % [−2,0 ; +2,9]) est sous le seuil go/no-go de +1 %, IC95 contenant 0,
et pas meilleure que le **filtre CLV seul, sans modèle** (+0,4 %, 157 sélections). Le modèle sans marché perd ≈ 20·10⁻³ de log loss contre Pinnacle partout.
- Protocole : `predict_walk_forward(version="v1")` (mélange v1.1) contre `version="v2"` (`blend_` et `nomkt_`) sur les **mêmes match_id** (5 330 + 1 752),
  règles v2 de config.yaml pour tous (rien réglé), cotes FR simulée / Bet365 réelle / repli moyenne, chaque période part de 100 €, IC par bootstrap des relevés.
  Lancement unique journalisé (`backtest_v2` ×3, `holdout` ×1 pour 2526, + 2 lignes de diagnostic CLV) ; 2526 relue = **GRILLÉE** (`LECTURE_V2` dans `holdout_run.log`).

| Log loss 1X2 (Brier) | Mélange v1 | Mélange v2 | Sans marché v2 | Pinnacle ouv. | Pinnacle clô. |
|---|---|---|---|---|---|
| Validation 2223 (1 826) | 0,9783 | 0,9786 (0,5826) | 0,9966 (0,5943) | 0,9775 (0,5818) | 0,9749 (0,5802) |
| Pseudo-test 2324-2425 (3 504) | 0,9574 | 0,9570 (0,5686) | 0,9796 (0,5838) | 0,9593 (0,5700) | 0,9565 (0,5681) |
| 2526 GRILLÉE (898 avec Pinnacle) | 0,9598 | 0,9603 (0,5714) | 0,9834 (0,5854) | 0,9628 (0,5725) | 0,9641 (0,5736) |
O/U 2,5 pseudo-test : mélange v2 0,6671 = Pinnacle ouverture 0,6671 > clôture 0,6637 ; sans marché 0,6737. v1 et v2 (mélanges) sont indiscernables.

| Bet365 réelle, simples | Validation 2223 | Pseudo-test 2324-2425 | 2526 GRILLÉE |
|---|---|---|---|
| Mélange v1 : n / ROI / CLV | 31 / −25,6 % / +0,2 % | 48 / −13,3 % / +0,2 % | 16 / +50,0 % / +5,1 % |
| Mélange v2 : n / ROI [IC95] / CLV [IC95] | 28 / −15,1 % [−100 ; +110] / +2,5 % [−3,2 ; +8,4] | 69 / +6,9 % [−51 ; +70] / −1,0 % [−4,0 ; +2,0] | 18 / +76,0 % [−100 ; +261] / +3,3 % [−2,6 ; +10,3] |
| Sans marché v2 | 39 / +89,1 % [−13 ; +196] / +2,2 % | 100 / −3,0 % [−47 ; +49] / +0,5 % | 44 / −33,0 % / −0,1 % |
| Filtre CLV seul, sans modèle (CLV) | +1,5 % (65) | +0,4 % (157) | +1,8 % (74) |
Bankrolls finales 84,5 € à 140 € ; pires séries 7 à 19 paris perdants ; mois rentables 20 à 67 % ; aucun STOP. 2526 août-déc : v2 7 paris ; janv-mai : 11 paris (GRILLÉE, bruit).
- **Profil** : le filtre CLV ne laisse passer que des cotes Bet365 longues (cote moyenne 7 à 8, réussite 10-25 %) : ROI ±100 % au hasard.
  Une CLV positive vient du filtre (Bet365 plus généreux que la moyenne sur quelques cotes), pas du modèle. Toutes sélections Bet365 : CLV ≈ −5,5 % (la marge).
- **FR simulée** : 0 à 3 propositions pour les mélanges, 18-36 pour le sans marché (anomalies où Pinnacle ouverture ≫ moyenne) ; **repli moyenne : 0** partout (attendu).
- **Combinés** (variante pré-enregistrée « activés + joint_ratio 0,775 ») : **0 combiné proposé** sur toutes les périodes → identique aux simples.
- **Ventilation** (HTML) : par championnat et par marché (1X2 / DC / O/U) pour v1, v2, sans marché ; tous les sous-groupes ont < 40 paris.
- **Absences (diagnostic, mis en évidence)** : matchs couverts de 2425 (1 752 ; 2223 : 0 %, 2324 : 78 %), surcouche ajustée sur 2324, relevé tardif
  (cotes de clôture, décision par jour). Log loss 1X2 : sans abs_ 0,9635, **avec abs_ 0,9710 (pire)**, Pinnacle ouv. 0,9635 / clô. 0,9606.
  Paris Bet365 clôture : 16 sans / 14 avec (ROI +33 % / +43 %, CLV +1,5 % / +0,7 %) : échantillon minuscule, aucune conclusion ; abs_ reste exclu.
- **Tests multiples** : `count_trials()` = 110 lignes au total (dont 87 essais de sélection de modèle) ; Holm sur 42 variantes v2 (3 périodes × 2 modèles
  × 3 sources × combinés oui/non + 6 absences) : 0 significative. Les sous-périodes de 2526 sont descriptives.
- Tests : `tests/test_backtest_v2_compare.py` (5 : mêmes match_id v1/v2, étiquette GRILLÉE, règles, Holm v2 seulement, résumé/HTML) ;
  `tests/test_backtest*.py` : 43 passés. Limites : pas de xG, pas de compos, absences sans date de publication, 2526 grillée, cotes FR simulées, API-Football suspendu.
