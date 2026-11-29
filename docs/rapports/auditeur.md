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
