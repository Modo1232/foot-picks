# Rapport PROPOSITIONS — étape 6, mode live (30/11/2026)

L'outil ne place **jamais** de pari, ne se connecte à aucun compte de bookmaker et n'automatise aucune mise.
Code : `src/footpicks/picks/` (today, lineups, confirm, settle, report, budget, model, odds, fixtures, state, core),
`src/footpicks/cli.py`, `scripts/windows/`, `scripts/pending_check.py`, `.github/workflows/footpicks.yml`.

## Commandes (`python -m footpicks …`)
- `today [--date] [--prudent] [--model v1|v2] [--max-calls N] [--offline]` : fixtures.csv (football-data, gratuit) dit quels
  championnats jouent ; relevé The Odds API de ces seuls championnats (coût calculé avant chaque appel, refus si dépassement,
  réserve de 2 crédits/jour restant pour `lineups`, relevé de moins de 3 h réutilisé) ; probas du modèle figé ; règles v2
  via `evaluate_day_options` (combinés désactivés, filtre CLV, cote ≥ 1,50, Kelly 1/4, 2 €/4 €, STOP à 50 €).
  Candidat = meilleure cote Winamax/Betclic ; `p_market` = `consensus_fair_probs` des AUTRES bookmakers relevés.
  Affiche tous les champs demandés, « Aucun pari aujourd'hui, mieux vaut ne pas miser », le bandeau go/no-go et, avec
  `--prudent` (seuil `picks.prudent.min_prob` = 0,75), une section INFORMATIVE avec EV et « taux de réussite élevé ≠ gain ».
- `lineups [--all]` : propositions dont le coup d'envoi est dans 40-105 min et pas encore relues (sinon sortie immédiate, 0 appel) ;
  relit 1 marché par championnat, compos via API-Football si disponible, met à jour ou ANNULE (edge ≤ 0, cote < 1,50,
  filtre CLV KO, cote disparue), marque « avant compo » / « après compo ». Le modèle n'utilise pas les compos (groupe non validé).
- `confirm` : interactif, ou `--id --odds --bookmaker --bet|--no-bet [--stake]` ; recalcule l'edge à la cote saisie et
  ANNULE si edge ≤ 0 ou cote < 1,50 ; une décision par proposition (clé primaire, refus code 4 en cas de doublon).
- `settle` : résultats football-data (puis API-Football si disponible) ; bankroll fictive (toutes propositions non annulées) et
  suivie (paris réels) ; CLV = log(cote prise / cote équitable du dernier relevé avant le coup d'envoi, Pinnacle sinon consensus).
- `report [--month]` : `docs/rapports_mensuels/AAAA-MM.html` (ROI + IC95 `bootstrap_roi`, CLV, calibration, mois rentables,
  bankrolls, drawdown, n/150, go/no-go = ≥ 150 ET CLV > +1 % ET borne basse IC95 > 0). `budget [--check cmd]` : code 3 si refus.

## Modèle live (`picks/model.py`, cache `data/models/live/`)
Reproduit `predict_walk_forward(…, ["2627"])` en gardant les objets : GBM entraîné ≤ 2425 et calibré 2526, mélange ajusté sur
toutes les saisons < 2627, Dixon-Coles ré-ajusté à chaque appel au cutoff du relevé (min(info_cutoff, maintenant)). Entrée marché :
Pinnacle relevé, sinon moyenne des cotes relevées (comme Avg football-data). v2 par défaut, v1 en option. Construction : 13 s (v2) /
20 s (v1) avec **1 fil LightGBM** : à 4 fils pendant le calcul de l'agent BACKTEST, un seul GBM prenait > 4 min (attente OpenMP).
Facteurs affichés = les 3 entrées réelles du mélange (Dixon-Coles + buts attendus, GBM, marché sans marge + écart au consensus).

## État et quotas
Base `data/live/state.sqlite` (picks, decisions, runs, odds_snapshots, api_usage ; la base principale est attachée en lecture des
noms ; compteurs du mois recopiés depuis elle). Pire cas The Odds API : (5 + 2) × 31 = **217 crédits/mois** (h2h seul ; 372 avec
totals) ≤ 450 ; API-Football ≤ 5 req/jour ≤ 90. Windows : `.bat` qui lancent `budget --check` puis la commande, journaux dans `logs\`,
guide `scripts/windows/INSTALL_WINDOWS.md`. GitHub : cron today 07:41 UTC (settle puis today), lineups :17 de 09 à 20 UTC (test
stdlib d'attente AVANT toute installation), settle 22:43, report le 1er ; secrets `ODDS_API_KEY` / `API_FOOTBALL_KEY` en env.
seulement ; état commité sur la branche orpheline `footpicks-state` (durable et daté, contrairement à un artefact qui expire ou un
cache évinçable ; base football-data et modèle en cache, reconstructibles à 0 crédit). Dépôt privé conseillé.

## Essai réel (30/11/2026, lundi, 11:15 UTC)
fixtures.csv : SA 2 matchs, LIGA 1 → **2 appels**, 2 crédits chacun (h2h + totals à ce moment), 4 crédits, 10 bookmakers reçus.
Résultat : 3 matchs examinés, aucune sélection d'edge > 0 → « Aucun pari aujourd'hui, mieux vaut ne pas miser ».
Crédits : en-tête The Odds API **495 restants / 500** (5 utilisés ce mois) ; budget config 450 → 445 restants.

## Points à signaler
- **Winamax et Betclic n'ont aucune cote plus/moins 2,5 sur The Odds API** (0/45 matchs) : `picks.live.markets` = [h2h], ce qui
  divise le coût par 2. Pas de double chance non plus (marché absent de l'API) : seuls 1, N, 2 sont proposables en direct.
- **Alias erroné créé par `odds_api.resolve_names`** (étape « fuzzy ») : `Inter Milan` → `Milan`. Corrigé à la main dans
  `team_aliases.csv` (→ `Inter`, verified=1) et dans les relevés stockés. Le mot commun « Milan » suffit à l'appariement : à revoir
  par l'agent DONNÉES (risque sur d'autres clubs à nom de ville partagé). 16 autres alias créés (verified=0), relus : corrects.
- API-Football suspendu : verrou respecté ; affichage « compo : inconnue (API-Football indisponible) », tout reste « avant compo ».
- Quota The Odds API approximé au mois civil UTC (le vrai cycle suit la date d'abonnement ; l'en-tête `x-requests-used` fait foi).
- `lineups` horaire : fenêtre 40-105 min (une relecture par proposition), pas exactement 60-75 min.
- Mes fichiers en cours ont été inclus dans le commit 6b712eb d'un autre agent ; je n'ai fait ni commit ni push.
- Tests : `tests/test_picks.py` (26) + `tests/test_picks_tasks.py` (3) = 29 passés, sans réseau.
