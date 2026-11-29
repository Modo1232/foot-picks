# Rapport AUDITEUR — phase 1 (données, features, marchés, modèles)

Périmètre : `src/footpicks/{data,features,markets.py,models}` + tests. `backtest/` non audité (phase 2).
Tout a été vérifié en exécutant du code (scripts dans le scratchpad, tests encodés dans `tests/audit/test_audit_phase1.py`,
6 réussis + 1 xfail strict, 23 s). Aucun code d'un autre agent n'a été modifié.

## Expériences faites où je n'ai PAS trouvé de fuite
- **Brouillage à partir d'une date D** (`2024-02-10`, en plein 2324) : buts, stats, xG et toutes les clôtures (`psc_/b365c_/avgc_/pc_`) aléatoires
  pour date ≥ D, toutes les cotes d'ouverture aléatoires pour date > D, puis `predict_walk_forward(m, ["2324"])` (5 championnats, params.yaml) :
  1 048 matchs avant D et 22 matchs du jour D **strictement identiques** (écart max 0,0) ; après D écart max 0,78 (test sensible).
- Même brouillage sur `build_features` avec **tous** les groupes (pas seulement `mkt`, le seul retenu) pour D = 2020-06-01, 2023-08-12, 2024-02-10 :
  0 colonne différente avant D et le jour D, sauf `mktmove_*` (clôture) — attendu, et ce groupe est exclu par défaut (`include_late=False`, jamais appelé ailleurs).
- GBM : entraînement ≤ S-2, arrêt précoce sur la fin de cette tranche, calibration S-1, assertions de dates ; mélange : saisons < S. Lu et confirmé par l'expérience.
- Cache `data/models/` : `predict_walk_forward` ne le lit jamais (seul `tuning.py` le fait). Mes prédictions recalculées de zéro = `res_final.pkl` à 0,0 près.
- 2526 : aucune lecture dans `data/models`, `tuning.py` (filtre + assertions ; `load_dev_matches` max date < 2025-07-01). Pas trouvé d'usage pour le réglage.
- Ouverture ≠ clôture : `ps_* == psc_*` sur < 0,5 % des matchs chaque saison ; LL clôture < LL ouverture chaque saison (écart stable ≈ 2,5·10⁻³) → `ps_*` est bien antérieure.
- Données : 0 `match_id` dupliqué, 0 équipe jouant deux fois le même jour, `ftr` cohérent partout, dates de chaque saison dans [juil. N, août N+1], 2627 jamais mélangée
  (et coupée par `predict_walk_forward` si saison ≤ max demandée). Noms : aucun quasi-doublon suspect (Ajaccio/Ajaccio GFCO = deux clubs). Pas de nettoyage conditionnel au résultat.
- Bugs : probas 1X2 / O/U / BTTS somment à 1 (écart ≤ 4·10⁻¹⁶) ; fréquences observées validation H/D/A 0,436/0,252/0,312 vs moyennes mélange 0,440/0,251/0,310 ; plus 2,5 : 0,535 vs 0,532 ;
  BTTS 0,548 vs 0,547 (pas d'inversion) ; corr(blend_p_h, Pinnacle p_h) = 0,9987 ; `mkt_p_h` = devig des cotes du match lui-même sur 20 matchs tirés au hasard. Devig et double chance corrects.
- **Log loss de `modele.md` recalculées indépendamment** (mon propre codage des issues, 5 330 matchs) : DC 0,9852/0,6768/0,6867, GBM 0,9687/0,6701/0,6822,
  mélange 0,9646/0,6681/0,6821, Pinnacle ouv. 0,9655 / O/U 0,6691, clôture 0,9628 / 0,6668 : **identiques** au rapport (à 10⁻⁴ près).

## Objections

1. **MAJEUR — Biais de sélection : le résultat « mélange ≥ Pinnacle ouverture » est lu sur la validation qui a servi à choisir.**
   Preuve : `tuning.py` choisit la variante (4 essayées) et les groupes de features (ablation : 1 complet + 7 retraits) sur 2223-2425, puis `final` rapporte les
   métriques sur ces mêmes saisons. Sur les saisons de réglage où le mélange est déjà hors échantillon (même chaîne, `res_final.pkl`), il est **pire** que Pinnacle ouverture
   chaque saison : écart 1X2 ×1000 = +1,96 ±2,15 (1819), +4,01 ±1,60 (1920), +1,28 ±1,22 (2021), +1,09 ±0,81 (2122), +0,87 ±0,77 (2223) ; il ne passe devant qu'en 2324 (−1,66 ±0,60)
   et 2425 (−1,96 ±1,02). L'écart entre les 4 variantes (Δ3 de 2,3158 à 2,3203, soit 4,5·10⁻³) est 5× l'« avantage » annoncé (0,9·10⁻³).
   Correction : présenter l'avantage sur la validation comme optimiste ; le seul chiffre principal du backtest doit être 2526 (paramètres figés) ; dans le backtest de validation,
   comparer à un « pari sur Pinnacle ouverture » et ne conclure à aucun avantage du modèle. Pour la suite : sélectionner sur 2223 seule et rapporter 2324-2425 comme pseudo-test.
2. **MAJEUR — Saison gardée de côté 2526 : Pinnacle absente de mi-janvier à mai (854/1 752 matchs) et le mélange n'a PAS de repli marché en 1X2.**
   Preuve : `build_dataset` → `market_probs(..., ou_fallback_avg=True)` : repli `avg_*` pour O/U seulement ; sans `pin_`, le mélange utilise le sous-modèle DC+GBM.
   Expérience (simuler 2526 sur 2425) : `ps_*`/`p_o25`/`p_u25` mis à NaN à partir du 2025-01-15, `predict_walk_forward(["2425"])`, 861 matchs : LL 1X2 mélange 0,9625 → **0,9700**
   (+7,5·10⁻³), pire que la simple moyenne de marché d'ouverture (0,9634) ; GBM inchangé (0,9718 → 0,9705) ; O/U quasi inchangé (0,6726 → 0,6732).
   Encodé : `test_blend_market_input_has_1x2_fallback` (xfail strict). Conséquence : sur la moitié de 2526, le modèle s'écartera artificiellement du marché → faux « edges ».
   Correction : repli `avg_h/d/a` sans marge pour `pin_` 1X2 (comme les features `mkt_`), décidé AVANT d'ouvrir 2526 ; et le backtest 2526 doit rapporter séparément
   août-déc. 2025 (Pinnacle présente) et janv.-mai 2026, avec des cotes simulées fondées sur une source disponible (moyenne/Bet365) déclarée à l'avance.
3. **MINEUR — Nombre réel de configurations essayées non traçable.** 16 réglages DC (5 xi + 11 l2×décalage, sur réglage : correct), 4 variantes + 8 ablations sur validation ;
   hyperparamètres GBM « fixes » (`config: {}`) mais aucun historique (pas de git) ne prouve qu'ils n'ont pas été retouchés au vu de la validation. Correction : journaliser chaque essai (`data/models/essais.jsonl`).
4. **MINEUR — Règle d'ablation à 1 erreur type** : seul `mkt` gardé (gain mélange 1,05 ±0,69, < 2 e.t.) ; tous les autres dans le bruit. Pas de fuite, mais aucune feature maison
   n'est démontrée utile : le GBM ≈ cotes d'ouverture + DC. À dire tel quel dans le portfolio.
5. **MINEUR — `kickoff` = date + 15:00 pour toutes les saisons 1516-1819** (pas de colonne Time) et ~8 % des matchs récents : sans effet sur les modèles (date seule),
   mais le backtest ne doit pas s'en servir pour ordonner les matchs d'une même journée ni pour le plafond quotidien.
6. **MINEUR — `load_matches()` sans filtre renvoie 2526 et 2627** (seul `tuning` filtre). Correction : paramètre `exclude_holdout=True` par défaut côté BACKTEST hors run final.
7. **MINEUR — Tests existants du pipeline sur données synthétiques et fausses features** (`tests/test_models.py`) ; le test sur vraie base + vraies features + params.yaml
   manquait : ajouté dans `tests/audit/` (`test_pipeline_no_leak_real_db`).

Phase 2 à faire : source des cotes « françaises » simulées (ouverture vs clôture), CLV, appariement prédictions/cotes, traitement des matchs sans Pinnacle en 2526.

## Phase 2 — backtest et holdout 2526 (vérifications : `tests/audit/test_audit_phase2.py`, 9 tests, 2 s, sur les résultats figés)
Vérifié sans objection : **règlement de chaque pari refait à la main depuis la base** (variantes mélange FR simulée / Bet365 / repli moyenne,
GBM Bet365 : 812 paris dont 10 Bet365 tirés au hasard affichés) → cote, issue H/D/A/1X/X2/12/O/U, gain, proba, CLV : 0 écart ;
cotes Bet365 = colonnes d'OUVERTURE `b365_*` (égales à la clôture sur 3 % des matchs seulement) ; ROI = gains / mises pour les 18 variantes ;
combinés (6) et double chance (1) réglés correctement ; `propose_day` : liste blanche de 9 colonnes, aucune de résultat/clôture ; bankroll de décision
= bankroll de la veille (identité vérifiée dans les 9 journaux « règles ») ; plafonds 2 € / combiné 1 € / 4 € par jour / 2 propositions, cote ≥ 1,50,
aucun pari après le STOP (DC : 49,06 € et 49,52 €, puis 57 et 144 jours STOP) ; journal : un seul LANCEMENT, sha256 actuels = journal sauf `run.py`
(conforme à la NOTE) ; correctif MODÈLE (18:58) antérieur au lancement (19:20), probas de validation réécrites à 19:20.

8. **MAJEUR — Le ROI +14,3 % de la variante principale n'est pas un résultat : c'est 2,64 € de gain sur 18,50 € misés, et la CLV le contredit.**
   Preuve : pour la FR simulée, CLV = −log(1,065) + mouvement ouverture→clôture ; CLV mesurée −6,49 % ⇒ mouvement moyen −0,19 % (test
   `test_clv_fr_sim_is_margin_plus_market_move`) : les sélections ne battent pas le marché, espérance ≈ −6 %. IC95 [−13,7 ; +37,6], p = 0,14 (journée)
   ou 0,16 (semaine : 20 blocs) ; 52 des 60 paris en août-déc. Correction : en tête du rapport, donner la CLV et l'espérance déduite (≈ −6 %)
   comme estimateur principal, le ROI comme anecdotique ; afficher aussi la part « mouvement de marché » de la CLV, hors marge.
9. **MINEUR — « Clôture pire que l'ouverture » et « le mélange bat la clôture » en 2526 : bruit, pas un bug.** Alignement vérifié (898 matchs, mêmes
   matchs pour toutes les sources ; `ps==psc` 1,2 % ; corr p_h ouverture/clôture 0,990 ; marge 3,5 % → 3,0 % ; la moyenne du marché montre la même
   anomalie, clôture − ouverture +0,42). Écarts ×1000 (± e.t. bootstrap par journée) : clôture − ouverture +1,23 ± 1,80 (les 10 saisons
   précédentes : −1,6 à −4,5) ; mélange − ouverture −2,9 ± 1,7 ; mélange − clôture −4,1 ± 2,2 (< 2 e.t., et sur 1819-2425 le mélange perd
   contre la clôture chaque saison). Correction : écrire ces écarts avec leur erreur type, et ne jamais dire « bat la clôture ».
10. **MINEUR — Bet365 réelle + règles +6,9 % (243 paris, 124,60 € misés) : chiffres justes, p = 0,22, CLV −3,0 %** ; c'est l'une des 6 variantes
    positives sur 18 (Holm 1,00). Rien ne permet d'y lire un avantage.
11. **MINEUR — Horloge de l'information.** Les cotes d'ouverture datent du vendredi/mardi, mais les features (dates strictement antérieures) et
    la bankroll d'un match du dimanche intègrent les résultats du vendredi/samedi ; les blocs DC commencent le samedi en EPL/SA (fin du bloc
    précédent = vendredi soir inclus). Petit avantage d'information face à la cote prise. Correction : regrouper les décisions par « fenêtre de relevé »
    (ven.→jeu.) et n'utiliser que les matchs antérieurs au relevé.
12. **MINEUR — Bootstrap et Holm.** Unité = date civile ; au niveau semaine, l'IC bouge à peine (ci-dessus) : acceptable. Holm sur 18 (holdout) /
    12 (validation) variantes : bon compte. La « p-valeur » = part des ROI bootstrap ≤ 0 (percentile, pas un test sous H0) : approximatif, à dire.
13. **Avis sur les trois lectures de règles.** (a) Kelly plafonné puis ÷ 2 (combiné ≤ 1 €) : lecture la plus prudente, d'accord.
    (b) Simple + combiné sur deux issues du même match autorisés : à interdire (même match = même risque, l'hypothèse d'indépendance est déjà
    fausse) ; 0 cas dans la variante principale, 11 jours dans GBM + Bet365. (c) FR simulée non pariable sans Pinnacle : juste (pas de référence),
    mais la variante principale n'a alors que 8 paris en janv-mai : le holdout principal = 4,5 mois ; la variante « repli moyenne » doit être citée à côté.
14. **MINEUR — Échec ponctuel du test anti-fuite synthétique : pas une fuite, cause non reproduite.** Structurellement, pour 1819, GBM (≤ 1617,
    calibré 1718) et mélange (< 1819) ne voient aucune donnée perturbée ; seul DC le pourrait, et il est strict. Expériences : 6 exécutions
    simultanées (charge ≈ 27 sur 4 cœurs) → probas **bit à bit identiques** (même sha256) ; LightGBM `force_col_wise` vs `force_row_wise` :
    écart 0,0 ; DC (fork) relancé après LightGBM : identique, sans blocage. Holdout réel brouillé à partir du 2025-11-01 : 467 matchs ≤ D identiques
    (écart 0,0) ; `probs_holdout.pkl` et `probs_validation.pkl` reproduits à 0,0 par le code actuel. Correction : figer `force_col_wise=True`
    (LightGBM choisit sinon le mode selon une mesure de temps), et faire afficher par le test l'assertion et l'écart max en cas d'échec.
