# Rapport PROPOSITIONS — étape 6, mode live (30/11/2026)

L'outil ne place **jamais** de pari, ne se connecte à aucun compte de bookmaker et n'automatise aucune mise.
Code : `src/footpicks/picks/` (today, lineups, confirm, settle, report, budget, model, odds, fixtures, state, core),
`src/footpicks/cli.py`, `scripts/windows/`, `scripts/pending_check.py`, `.github/workflows/footpicks.yml`.

## Commandes (`python -m footpicks …`)
- `today [--date] [--prudent] [--model v1|v2] [--max-calls N] [--offline]` : fixtures.csv (football-data, gratuit) dit quels
  championnats jouent ; relevé The Odds API de ces seuls championnats (coût calculé avant chaque appel, refus si dépassement,
  réserve de 2 crédits/jour restant pour `lineups`, relevé de moins de 3 h réutilisé) ; probas du modèle figé ; règles v2
  via `evaluate_day_options` (combinés désactivés, filtre CLV, cote ≥ 1,50, Kelly 1/4, 2 € par proposition,
  2 propositions / 4 € **par relevé** depuis l'audit, STOP à 50 €).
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

## Corrections après audit (phase 3, objections 17, 18, 20, 21, 25 — 30/11/2026)
Tests : `tests/test_picks_audit.py` (19, sans réseau), `tests/test_no_secrets.py` (+6) ; commande demandée : 118 passés, 3 ignorés.
Dévigoration : le live utilise `metrics.devig_method` (« power ») de l'agent BACKTEST via `consensus_fair_probs(method=…)`
pour le filtre CLV (consensus SANS le bookmaker proposé), `lineups` et la CLV de `settle` (référence Pinnacle ou consensus).

- **17 — cadence du backtest.** `today` décide par RELEVÉ `info_cutoff` (vendredi 12:00 : matchs ven.→lun. ; mardi 12:00 :
  mar.→jeu. ; heure de Londres, celle des `match_id`) : il examine tous les matchs encore à venir de la fenêtre, et les plafonds
  2 propositions / 4 € comptent toutes les propositions déjà émises pour ce relevé, jours précédents compris (annulées comprises :
  choix prudent, le backtest décide une seule fois). Plafonds atteints -> aucun relevé de cotes (0 crédit). Bankroll de décision =
  bankroll fictive au DÉBUT du relevé (propositions réglées dont coup d'envoi + 2 h < relevé), comme `simulate_rules` ;
  STOP si elle ou la bankroll suivie ≤ 50 €. `profit_fictive` n'est plus arrondi (même bankroll que le backtest). `lineups`
  recalcule la mise avec la bankroll du relevé. Cœur commun `picks.today.propose`. Test d'équivalence : 3 tirages × 21 jours
  × 3 matchs, live lancé CHAQUE matin (settle puis décision) = paris de `simulate_rules(group_by="cutoff")` (mêmes matchs,
  sélections, mises, cotes ; même bankroll finale). Contrôle : avec un plafond par jour civil, le live ferait 34 propositions au
  lieu de 12.
- **18 — appariement sûr.** (1) Une proposition n'utilise qu'un nom identique au nom canonique ou un alias `verified=1`
  (odds_api ou api_football) ; sinon le match est écarté avec un AVERTISSEMENT et l'alias listé par
  `python -m footpicks aliases --review` (`--verify LIGUE "NOM" [--to CANONIQUE]`, `--reject`, `--clean-snapshots`).
  (2) `best_match_safe` : un toponyme partagé (Paris, Milan, Manchester, Sheffield, Madrid… + tout mot présent dans deux
  candidats) ne suffit jamais ; un mot restant appartenant à un autre candidat bloque l'inclusion de mots. (3) Injectivité par
  relevé (deux noms -> une équipe : seul un nom sûr est gardé, sinon aucun ; une équipe deux fois le même jour : écartée).
  (4) Calendrier : le couple domicile/extérieur doit exister à cette date dans fixtures.csv ou `af_fixtures` ; sans calendrier,
  aucune proposition. `team_aliases.csv` : AUCUN faux alias PSG -> Paris FC ou Sheffield Wednesday -> Sheffield United n'y figurait
  (Inter Milan -> Inter déjà corrigé) ; un test interdit ces pièges et toute contradiction avec l'appariement sûr.
  `revalidate_snapshots` (relevés déjà stockés) : 0 événement mal apparié dans `state.sqlite` (1 442 cotes) et `footpicks.sqlite`.
- **20 — journaux.** `install_log_redaction()` (import des clients, `main` des CLI données, CLI live) : urllib3/requests bridés à
  WARNING + filtre qui remplace toute valeur `apiKey=`/`api_key=`/`key=`/`token=` par `***`. `mask()` n'affiche plus aucun
  caractère de la clé (seulement sa longueur).
- **21 — quotas.** Un seul compteur par API : `api_usage` de `state.sqlite` (`usage.counter_path()`), aussi pour la CLI données
  et API-Football. `usage.reserve` : vérification + coût PRÉVU enregistrés dans une transaction `BEGIN IMMEDIATE` avant l'appel
  (une erreur réseau laisse le coût compté), puis `usage.adjust` avec l'en-tête `x-requests-last`. `seed_usage` (recopie par max)
  supprimé ; l'ancien compteur de `footpicks.sqlite` est absorbé une fois (max par jour, jamais la somme) puis vidé : fait sur les
  bases réelles (3 lignes, 5/450 crédits The Odds API ce mois). Test : 16 fils pour un budget de 10 -> exactement 10 passent.
- **25 — `scripts/check_secrets.py`.** Détecte aussi `apiKey=`/`api_key=`/`key=` suivis de ≥ 16 caractères alphanumériques ;
  hors dépôt git (ou sans git) : parcours des fichiers en respectant `.gitignore` ; valeur jamais affichée ; pragma
  `check-secrets: ignore` pour les valeurs factices des tests (`fake0fake1fake2fake3`, jamais une vraie clé). Dépôt : propre.
- **Tests d'audit.** Les xfail des objections 18 et 20 ont été retirés (passages en XPASS après mes corrections ; marqueurs retirés
  dans le même temps par l'agent BACKTEST) ; `test_check_secrets_misses_url_query_key` (objection 25) est inversé en
  `test_check_secrets_detects_url_query_key` (valeur factice). `test_two_usage_counters_do_not_see_each_other` passe toujours
  (il compare deux fichiers SQLite distincts) ; le compteur unique est couvert par `test_data_cli_and_live_share_one_counter`.

### À faire par l'utilisateur
- **16 alias The Odds API sont encore `verified=0`** (Alavés, Athletic Bilbao, Atlético Madrid, CA Osasuna, Celta Vigo, Deportivo
  La Coruña, Elche CF, Espanyol, Málaga, Rayo Vallecano, Real Betis, Real Racing Club de Santander, Real Sociedad, AC Milan,
  AS Roma, Atalanta BC). Je les juge corrects mais ne les ai PAS validés moi-même : la validation doit rester humaine. Tant qu'ils ne
  le sont pas, les matchs concernés sont écartés (sauf si le même nom est vérifié côté API-Football : Celta, Espanyol, Rayo,
  Betis, Sociedad, AC Milan, AS Roma passent). Relire : `python -m footpicks aliases --review`, puis `--verify LIGA "Alavés"` etc.
- Hors périmètre ici : `budget --check settle` ne contrôle toujours pas le quota API-Football (objection 25, 3e point).

## Notifications Telegram et automatisation (01/12/2026)
L'outil ENVOIE les propositions sur Telegram ; il ne place jamais de pari. Guide utilisateur : `docs/TELEGRAM.md`.
- `src/footpicks/notify/telegram.py` : client `requests` (sendMessage HTML échappé, découpe > 4 096 caractères sans couper
  une balise, réessais avec temporisation, `retry_after` sur 429, repli texte brut si le HTML est refusé). Jeton jamais
  divulgué : filtre `bot<chiffres>:<...>` -> `bot***` (aussi dans `secrets.redact`), exceptions `requests` réécrites sans
  l'URL et sans chaînage, aucune réponse mise en cache. Activation : `notify.telegram.enabled` ou `--telegram/--no-telegram`.
- `notify/messages.py` : today (une proposition par message, consigne « Vérifie la cote… /pris <cote> 12 ou /passe 12 »,
  ou « Aucun pari aujourd'hui »), lineups (✅ / ❌ ANNULÉ), settle, report, STOP, mode prudent informatif ; pied
  « ARGENT RÉEL : NON (n/150 suivies, CLV moyenne x %) » + rappel ANJ.
- `notify/replies.py` + `python -m footpicks telegram poll|test|whoami` : `/pris <cote> [id] [mise]` (logique de
  `confirm`, avec `cancel_on_clv=True` : filtre CLV KO = ANNULÉ), `/passe`, `/statut`, `/aide` ; seul `TELEGRAM_CHAT_ID`
  est écouté ; offset `getUpdates` et messages traités dans `state.sqlite` (`telegram_state`, `telegram_updates`) ;
  409 (webhook) : message clair, le webhook n'est jamais supprimé.
- Workflow : cron doublés en UTC + `scripts/schedule_guard.py` (zoneinfo Europe/Paris, stdlib) : today mardi/vendredi
  13:05 à Paris (= 12:05 à Londres, après le relevé `info_cutoff` ; 12:05 à Paris serait AVANT), poll + lineups à :17 de
  11 h à 23 h (sortie immédiate sans proposition en attente ni message), settle ≈ 23:35, report le 1er (HTML en artefact).
  Coût : ≤ 63 crédits The Odds API/mois ; ≈ 830 min Actions/mois (public : gratuit ; privé : 2 000 min incluses).
