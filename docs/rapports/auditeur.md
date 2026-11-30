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

## Phase 3 (v2) — horloge, modèle sans marché, filtre CLV, combinés, API, mode live
Vérifications : `tests/audit/test_audit_v2.py` (22 tests rapides, ~45 s : 17 réussis, 3 xfail stricts = objections 18, 20, 22 ;
2 tests `slow`, `FOOTPICKS_SLOW=1`). Scripts d'expérience dans le scratchpad. Aucun code d'un autre agent modifié ; seul ajout hors
`tests/audit/test_audit_v2.py` : `tests/audit/conftest.py` (déclare le marqueur `slow`).

### Vérifié sans objection
- **Horloge `info_cutoff` (piste 1).** Brouillage de tout match non terminé au relevé C (buts, stats, xG, clôtures) et des cotes d'ouverture des
  matchs relevés après C, puis chaîne complète v2 (`predict_walk_forward(version="v2")`, DC + GBM + `nomkt_` + `blend_`) sur 2324, C = ven. 09/02/2024 12:00 :
  **1 092 matchs identiques à 0,0**, dont les 48 de la fenêtre (4 vendredi soir, 22 samedi, 19 dimanche, 3 lundi) ; matchs après C : écart 0,76.
  Features (tous les groupes, `abs_` et `lineup_` compris, hors `mktmove_`) et DC : 0,0 aussi pour un mardi (30/01/2024 : mar./mer./jeu.), un vendredi
  avant 1920 sans heure (08/02/2019, résultat = lendemain 00:00), le mardi de Noël 2018 et un vendredi 2021. Aucun coup d'envoi mardi/vendredi avant 12:30
  (1920-2425), 0 coup d'envoi à une autre date que `date`. Cas limites synthétiques (ven. soir, sam.→dim., lun.→mar., < 1920) : conformes au contrat.
- **Sans marché (piste 4).** `nomkt` = DC + GBM sur les seules entrées DC (`feature_groups: []`, `pin_` absent, assertion dans `run_models`, `w_xg = 0`) ;
  DC n'utilise que les buts. Test `slow` : toutes les colonnes de cotes brouillées -> `dc_`, `gbm_`, `nomkt_` identiques, `blend_` change.
- **Absences (piste 2).** `abs` est dans `LATE_FEATURE_GROUPS`, jamais dans le modèle du vendredi (v1 : `mkt` seul ; v2 : aucun groupe) ni dans le live.
  Contrôle « suspension Red Card » refait : rouge dans le match lui-même 9,4 % (30/318 dom., 33/336 ext.) contre 9,4 % / 8,5 % de base ;
  rouge au match précédent 66 % : pas de contamination post-match visible (sans preuve de date).
- **v1/v2 (piste 5).** Mêmes `match_id` pour les 3 modèles × 3 sources dans chaque période ; Holm = 42 (3 périodes × 2 modèles v2 × 3 sources × combinés
  oui/non + 6 absences) ; `count_trials()` = 110 lignes = 87 essais de sélection (52 DC, 24 ablations, 8 variantes, 3 ablations couvertes) + 23 lectures /
  diagnostics. +89 % (sans marché, validation, p brute 0,046, Holm 1,0) et +76 % (2526 grillée) sont bien donnés comme bruit.
- **2526 (piste 8).** Aucune ligne de sélection ne la contient ; `log_trial` refuse 2526 hors `holdout` ; les 2 lectures v2 de 2526 (11:08-11:10 le 30/11)
  sont postérieures à la dernière sélection v2 (29/11 22:17) ; `tuning_v2` (`assert_no_holdout`) et `combos` (assertion) la refusent.
- **Clés (pistes 7, d).** Clé The Odds API (32 caractères, `be3…`) cherchée octet par octet dans `data/` (dont `data/raw/odds_api`, 3 relevés, et
  `data/live/state.sqlite`), `docs/`, `src/`, `tests/` : **0 fichier**. Cache = corps JSON de la réponse seulement ; l'URL n'est jamais écrite ;
  API-Football passe la clé en en-tête ; `_SUSPENDED.json` = {fetched_at, error}. Branche `footpicks-state` : `state.sqlite`, `_SUSPENDED.json`,
  rapports HTML, ni `.env` ni clé (tables relues). Aucune fonction ne peut placer un pari (aucun POST, aucun domaine de bookmaker, aucun identifiant).
- **Live (b).** `live_candidates` exclut le bookmaker proposé du consensus (`consensus_fair_probs(exclude=best)`) ; seul bookmaker relevé -> sa propre
  référence -> le filtre ne passe jamais (prudent). Réutilise `evaluate_day_options` (mêmes règles de choix, Kelly, cote ≥ 1,50, filtre CLV).

### Objections
15. **MAJEUR — La CLV positive du « filtre seul » et des variantes v2 est un artefact de la méthode proportionnelle appliquée à la clôture.**
    Le filtre ne laisse passer que des cotes longues (moyenne 8,8), où la méthode proportionnelle surestime la proba de l'outsider, donc sous-estime la cote
    équitable de clôture et gonfle la CLV. Preuve (Bet365, cote ≥ 1,50, 1617-2425, 1 638 sélections du filtre seul) : CLV proportionnelle **+0,75 %**,
    CLV « power » **−4,45 %** ; au-delà de la cote 12 : +3,8 % contre −7,9 %. Calibration des cotes Bet365 > 6 (4 932) : fréquence observée 9,63 %,
    proportionnelle 10,62 %, power 9,97 %. Variantes v2 recalculées en « power » : pseudo-test mélange v2 −1,0 % -> **−6,0 %**, sans marché +0,5 % -> **−5,7 %**,
    mélange v1 +0,2 % -> −4,8 % ; validation sans marché +2,2 % -> −2,4 %. Le verdict « ARGENT RÉEL : NON » tient, mais la phrase « le filtre seul donne
    +0,4 % » et toute CLV positive sur cotes longues sont fausses, et le critère go/no-go (« CLV > +1 % », référence Pinnacle proportionnelle dans
    `picks/settle`) favorise exactement ces cotes : une stratégie à −4 % peut afficher +1 %. Le critère ROI (borne basse IC > 0) limite le risque, sans l'annuler.
    Le consensus d'ouverture contient bien Bet365 (et Pinnacle en repli), mais cela rend le filtre plus dur, pas plus facile ; la régression vers la
    moyenne ne crée pas la CLV ici : c'est la méthode de dévigoration.
    Correction : CLV et filtre avec « power » (ou Shin) ; rapporter la CLV par tranche de cote ; plafonner la cote (≤ 4) ou exiger une CLV positive
    en « power » au go/no-go ; refaire le tableau « filtre seul ».
16. **MAJEUR — « Sans marché v2 · FR simulée » affiche une CLV +9,6 % [+4,0 ; +17,1] (seul IC hors de 0 du rapport) avec 0 pari gagné sur 18 (cote 15,1).**
    Preuve : la cote FR simulée recopie la cote Pinnacle d'ouverture ; le filtre ne garde que les cas où Pinnacle ouverture ≫ moyenne (lignes aberrantes)
    et la clôture proportionnelle fait le reste : CLV power = +0,07 % (validation) ; pseudo-test +1,9 % -> **−11,7 %**, 0 gagné sur 36 (attendu ≈ 3).
    Aucun bookmaker français n'offrirait ces cotes. Correction : marquer ces lignes « artefact de simulation » dans le HTML, exclure la FR simulée des
    variantes à cotes > 6, ou la retirer du Holm.
17. **MAJEUR — Le live n'applique pas les règles du backtest v2.** Backtest : une décision par relevé (ven./mar. 12:00), 2 propositions et 4 € par
    relevé (≤ 4 propositions / 8 € par semaine), bankroll = paris réglés avant le relevé, cotes d'ouverture, référence de marché = moyenne football-data.
    Live (`today.run_today`) : 2 propositions et 4 € **par jour civil** (`decision_date == day`), soit jusqu'à 14 / 28 € par semaine, bankroll
    min(réelle, fictive), cotes du matin du match, consensus The Odds API (6 à 10 bookmakers). Le backtest ne mesure donc ni le risque ni la cadence du live.
    Correction : regrouper le live par `info_cutoff` (ou refaire le backtest par jour), et le dire dans le rapport.
18. **MAJEUR — Appariement des noms : la règle « inclusion de mots » produit d'autres faux appariements, acceptés sans vérification.**
    Preuve (candidats L1 2627 réels) : `resolve_names(["Paris Saint-Germain", "Paris FC"])` -> **les deux sur Paris FC** (« paris » ⊂ {paris, saint, germain}),
    l'alias est écrit `verified=0` et utilisé aussitôt ; « Paris Saint Germain » (sans tiret) n'est sauvé que par l'alias API-Football. Même mécanisme :
    Inter Milan -> Milan (difflib, corrigé à la main), Sheffield Wednesday -> Sheffield United (difflib sur tout l'historique). Aucun contrôle d'injectivité :
    deux équipes d'un même relevé peuvent devenir la même. État actuel : 67 alias api_football/odds_api, tous vers une équipe connue du championnat,
    0 doublon dans les 45 événements de `odds_snapshots` (aucune équipe deux fois le même jour). Règle sûre proposée : (1) un alias non vérifié ne sert
    JAMAIS à une proposition (le match est ignoré et signalé) ; (2) inclusion de mots seulement si le mot commun n'est pas un toponyme partagé par deux
    candidats (Paris, Milan, Madrid, Manchester, Sheffield…) et sans mot restant non expliqué ; (3) injectivité par relevé ; (4) contrôle croisé du
    calendrier (le couple domicile/extérieur doit exister à cette date dans fixtures.csv / API-Football).
19. **MINEUR — `joint_ratio = 0,775` n'est pas celui du modèle utilisé.** Calcul juste (obs/attendu par grappes de dates, 2 000 tirages, 2223-2425, jamais 2526),
    mais : moyenne de 6 couples modèle × cotes à poids égal (33 333 paires pour DC et GBM, 7 796 + 416 pour le mélange) : DC 0,67-0,70 et GBM 0,83-0,85
    dominent ; le mélange + Bet365 donne 1,05 [0,91 ; 1,19] (non rejeté) ; probas v1 d'avant l'horloge v1.1 (`probs_validation.pkl`) ; paires « même date »
    et non « même relevé ». Sans effet aujourd'hui (combinés désactivés, 0 combiné proposé). Correction : ratio par modèle (v2), par relevé, ou mieux
    une correction par jambe (calibration des p d'edge > 0), et la ré-estimer avant toute activation.
20. **MINEUR — La clé The Odds API peut apparaître en clair dans un journal.** `python -m footpicks.data.odds_api --verbose` met la racine en DEBUG :
    urllib3 journalise l'URL complète `…?apiKey=<clé>` (prouvé avec un serveur local et une fausse clé : xfail strict). Rien sur disque aujourd'hui
    (CLI live en INFO, .bat en INFO). `mask()` écrit aussi 4 caractères de la clé dans les journaux GitHub (non masqués par GitHub car partiels).
    Correction : `logging.getLogger("urllib3").setLevel(logging.INFO)` dans les deux `main`, ou passer la clé hors URL si l'API le permet ; masque sans préfixe.
21. **MINEUR — Quotas : deux compteurs et des trous.** La CLI données compte dans `footpicks.sqlite`, le live dans `state.sqlite` ; `seed_usage` recopie
    main -> état avec `max` par jour (pas la somme : deux usages le même jour sont sous-comptés) et rien de état -> main (test : la CLI voit 2 crédits quand
    442 sont consommés, jusqu'au prochain en-tête `x-requests-used`). Windows et GitHub Actions ont chacun leur `state.sqlite`. Vérification puis appel sans
    verrou (deux processus passent ensemble) ; exception réseau -> aucun crédit enregistré. `budget --check` ne contrôle pas API-Football
    (`af_status` affiché seulement). Dépassement borné à quelques crédits sous les 500 réels (budget 450). Correction : un seul compteur (state.sqlite
    partout), `BEGIN IMMEDIATE` autour de check + record, enregistrer le coût prévu avant l'appel.
22. **MINEUR — Reproductibilité : Dixon-Coles dépend des lignes futures présentes dans les données.** `df.sort_values("_d")` (tri non stable) change
    l'ordre des matchs d'une même date selon la longueur du tableau : mêmes lignes, sommes dans un autre ordre. 2223 : 6,6·10⁻⁶ (DC) selon que 2425
    est chargée ou non ; `probs_v2_dev.pkl` vs recalcul de 2324 seul : DC 2,3·10⁻⁶, mélange 1,5·10⁻⁴. Pas une fuite (brouiller le futur donne 0,0),
    mais « identique bit à bit » dépend du jeu de saisons. Correction : `sort_values(["_d", "match_id"], kind="stable")`.
23. **MINEUR — Absences : décision prise sur le pseudo-test.** 2223 a 0 % de couverture : `abs_` a été jugé sur 2324 -> 2425 (`ablation_couverte`),
    c'est-à-dire sur le pseudo-test (« rien n'y est réglé »). Conservateur ici (groupe rejeté), mais à dire. Le diagnostic « relevé tardif » (cotes de
    clôture) reste exposé à une liste compilée après la clôture : il ne doit jamais justifier l'ajout du groupe.
24. **MINEUR — Holm sur 42 compte 18 doublons.** Les variantes « combinés activés » ont donné 0 combiné : elles sont identiques aux simples ; le Holm
    est donc plus sévère que nécessaire (≈ 24 tests distincts). Sans effet sur le verdict (p brute minimale 0,046).
25. **MINEUR — Garde-fous.** `scripts/check_secrets.py` ne voit que `NOM_MAJUSCULE=valeur` (une URL `?apiKey=…` passe ; test) et plante hors dépôt git.
    Workflow : `${{ inputs.command }}` interpolé dans le shell (liste fermée, risque faible) ; quota vérifié avant `settle` + `today` mais pas pour les
    requêtes API-Football de `settle`.

**Conclusion phase 3** : pas de fuite d'horloge ni de cote dans le modèle sans marché (expériences à 0,0) ; 2526 n'a servi à aucun réglage. Mais
les CLV positives du rapport v2 (filtre seul, variantes, FR simulée) sont des artefacts de dévigoration sur cotes longues (15, 16) ; le live ne suit
pas la cadence du backtest (17) ; l'appariement des noms peut encore produire un faux match (18).
