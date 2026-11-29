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
