# foot-picks

Outil Python **d'aide à la décision** pour les paris football (Premier League, Ligue 1, Liga, Bundesliga, Serie A).
Il propose chaque jour **0, 1 ou 2 paris**. **Il ne place jamais de pari** et ne se connecte à aucun compte bookmaker :
l'utilisateur décide et mise lui-même, sur un site agréé ANJ.

Projet portfolio quant. Le but est la **rigueur** : walk-forward strict, audit indépendant, correction pour tests multiples, résultats publiés même quand ils sont négatifs.

> ## Verdict : la stratégie ne bat pas le marché. **ARGENT RÉEL : NON.**
> - **Log loss** : le meilleur modèle est au niveau de Pinnacle à l'ouverture, parce qu'il prend ses cotes en entrée. Il est moins bon que Pinnacle à la clôture sur toutes les saisons testées.
> - **Sans aucune cote en entrée**, le modèle perd environ 0,02 de log loss face à Pinnacle sur chaque saison.
> - **CLV** (devig « power », cotes Bet365 réelles) : le mélange v2 est à −4,3 % en pseudo-test (2023-24 et 2024-25) et à −8,0 % sur 2025-26. Les seules CLV positives (+5 à +8 % sur la validation 2022-23) reposent sur 3 à 6 paris, avec un intervalle de confiance qui contient 0. Sur toutes les sélections Bet365 à cote ≥ 1,50, la CLV vaut environ −6 %.
> - **Correction pour tests multiples** : aucune variante n'est significative après Holm, en v1 (0/18) comme en v2 (0/14 variantes distinctes).
> - **Marge des bookmakers français** : sur 55 matchs relevés, la marge 1X2 est d'environ 11 % chez Betclic et 14 % chez Winamax, au-delà des 6,5 % supposés dans la simulation.
>
> Le passage à « argent réel : oui » exige **au moins 150 propositions suivies en direct**, **une CLV moyenne > +1 %** (devig power) **et une borne basse de l'IC95 du ROI > 0**. Le backtest seul ne suffit jamais.

Rapports : [`docs/backtest_v1.html`](docs/backtest_v1.html), [`docs/backtest_v2.html`](docs/backtest_v2.html),
notebook [`notebooks/peut_on_battre_winamax_betclic.ipynb`](notebooks/peut_on_battre_winamax_betclic.ipynb),
rapports d'agents dans [`docs/rapports/`](docs/rapports/) (dont [l'audit](docs/rapports/auditeur.md)).

## Méthode

| Étape | Contenu |
|---|---|
| Données | football-data.co.uk, 1516 → 2627 : 20 311 matchs avec résultats, tirs et cotes d'ouverture et de clôture (Pinnacle, Bet365, moyenne, max, O/U 2,5). Base SQLite, table de correspondance des noms, tests de qualité. |
| Horloge anti-fuite | Pour chaque match, `info_cutoff` = heure du relevé des cotes d'ouverture (vendredi 12:00 pour les matchs du week-end, mardi 12:00 en semaine). Le match n'utilise que des matchs **terminés** avant cet instant : un match du dimanche ne connaît pas les résultats du samedi. Vérifié par des tests de brouillage. |
| Modèles | Dixon-Coles (correction rho, décroissance temporelle) → LightGBM calibré (isotonique), déterministe → mélange logistique avec la proba Pinnacle sans marge, ou la moyenne du marché si Pinnacle manque. Variante « sans marché » sans aucune cote en entrée. |
| Découpage | Réglage 1617-2122, sélection sur 2223 seule, pseudo-test 2324-2425. **2526 a été ouverte une fois en v1 : elle est désormais « grillée »** (présentée, mais ce n'est plus un test indépendant). Tous les essais sont tracés dans [`docs/essais/configurations.jsonl`](docs/essais/configurations.jsonl) (87 essais de sélection). |
| Backtest | Walk-forward, décisions et bankroll par relevé, règles identiques à l'outil quotidien. Cotes FR simulées (Pinnacle sans marge × 1,065), cotes Bet365 réelles, repli sur la moyenne du marché. Mesures : log loss et Brier contre Pinnacle, calibration, ROI avec IC95 par bootstrap par relevé, CLV (power, proportionnelle en sensibilité), Holm. |
| Audit | Agent indépendant chargé de prouver que le backtest est faux. 25 objections, toutes corrigées ou documentées (voir [`auditeur.md`](docs/rapports/auditeur.md)). Exemple : une CLV positive était un artefact de la devig proportionnelle sur les cotes longues. |

### Facteurs retenus et rejetés (ablation hors échantillon)
- **Retenu :** le marché (cotes d'ouverture sans marge). C'est le seul groupe qui améliore la log loss.
- **Rejetés**, car leur apport est nul ou négatif hors échantillon : avantage domicile/extérieur par équipe (rétréci), forme sur 5 et 10 matchs avec décroissance, repos et distance, contexte (classement, enjeu, derby), prior des promus, profil du championnat.
- **Absences (blessures et suspensions, API-Football)** : rejetées. Elles dégradent la log loss sur les matchs couverts. De plus, leur date de publication est inconnue, donc elles ne sont utilisables qu'au relevé tardif.
- **Non testés, faute de données gratuites :** xG (Understat en maintenance), compos historiques, fatigue de coupe d'Europe, changements d'entraîneur. Rien n'a été inventé.

## Règles des propositions (`config.yaml`)
- **Cote** : au moins 1,50. **Nombre** : 0 à 2 propositions par relevé.
- **Mise** : Kelly 1/4, plafonnée à 2 € par pari et 4 € par relevé, sur une bankroll de 100 €.
- **STOP** : à 50 €, l'outil ne propose plus rien.
- **Combinés désactivés par défaut.** Ils sont réactivables, avec une correction de la probabilité jointe tirée d'un test d'indépendance.
- **Filtre CLV** : la cote Winamax ou Betclic doit dépasser d'au moins 2 % la cote équitable du consensus du marché (devig power, bookmaker proposé exclu), **et** l'edge du modèle doit être positif.
- **Rien ne passe** : l'outil affiche « Aucun pari aujourd'hui, mieux vaut ne pas miser ». Il ne force jamais une proposition.
- **Mode prudent** (`--prudent`) : il affiche à titre informatif les sélections très probables avec leur espérance réelle. Taux de réussite élevé ne veut pas dire gain.

## Utilisation
```bash
pip install -e .                 # Python ≥ 3.11
git config core.hooksPath .githooks   # active le hook anti-clés
python -m footpicks.data.build   # construit la base (football-data)
python -m footpicks today        # relevé des cotes + 0 à 2 propositions
python -m footpicks lineups      # 40-105 min avant le match : relit les cotes/compos, met à jour ou annule
python -m footpicks observe      # mode Observation : prédictions du jour, NE PAS MISER ; bilan ✅/❌ et cumul dans settle (docs/TELEGRAM.md §12)
python -m footpicks confirm      # saisir la cote réellement affichée et ta décision (annule si edge < 0 ou cote < 1,50)
python -m footpicks settle       # résultats, bankroll, CLV
python -m footpicks report       # rapport HTML mensuel + go/no-go
python -m footpicks budget       # crédits/quota restants
python -m footpicks telegram test   # message de test sur Telegram (poll : lit /pris, /passe, /statut, /aide)
```
**Telegram** : les propositions (match, pari en clair, cote mini, MISE en €) arrivent sur ton téléphone, et tu réponds
`/pris 2,10 12` ou `/passe 12`. Pas à pas pour un débutant qui a déjà un bot : [`docs/TELEGRAM.md`](docs/TELEGRAM.md).
L'outil n'envoie que des propositions : il ne mise jamais à ta place.
**Automatisation** : voir [`scripts/windows/INSTALL_WINDOWS.md`](scripts/windows/INSTALL_WINDOWS.md) pour le Planificateur de tâches Windows, ou [`.github/workflows/footpicks.yml`](.github/workflows/footpicks.yml) pour GitHub Actions (today mardi et vendredi 13:05, relecture et réponses Telegram toutes les heures, settle vers
23:35, rapport le 1er du mois ; ≤ 63 crédits The Odds API par mois), avec les clés dans les Secrets du dépôt
(`ODDS_API_KEY`, `API_FOOTBALL_KEY`, `SPORTMONKS_API_TOKEN`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`). Les deux refusent tout dépassement de quota.

### Clés d'API (fichier `.env`, jamais commité)
Créer un fichier `.env` à la racine du projet, à côté de `config.yaml`, en partant du modèle `.env.example` :
```
API_FOOTBALL_KEY=<votre clé API-Football>
ODDS_API_KEY=<votre clé The Odds API>
TELEGRAM_BOT_TOKEN=<jeton de ton bot, facultatif>
TELEGRAM_CHAT_ID=<ton chat_id, facultatif>
```
- **API-Football** (offre gratuite, 100 requêtes par jour, budget 90) : compos, blessures, matchs du jour.
- **The Odds API** (offre gratuite, 500 crédits par mois, budget 450) : cotes Winamax, Betclic et Pinnacle, relevés horodatés.
- **Sportmonks** (offre Football FREE, 180 appels/heure, budget 150/h) : compos officielles et titulaires habituels absents, **affichés seulement** (ils ne changent pas les probas). Couverture actuelle : **Premier League et Bundesliga**, ligues *tournantes* relues chaque jour par `/leagues`. Crée le secret GitHub `SPORTMONKS_API_TOKEN`, puis lance la commande manuelle `sportmonks-test` (voir [`docs/TELEGRAM.md`](docs/TELEGRAM.md#11-compos-officielles-avec-sportmonks)). Sans jeton : repli sur API-Football, puis « compo : inconnue ».
- `scripts/check_secrets.py` (test pytest et hook pre-commit) refuse tout commit qui contient une clé.

### Tests
```bash
PYTHONPATH=src python -m pytest tests -q        # FOOTPICKS_SLOW=1 pour les tests d'audit lents
```
Ils couvrent l'anti-fuite (perturbation, troncature, horloge), les règles de mise, l'équivalence entre le live et le backtest, les quotas, la détection de clés et les tests d'audit.

## Limites connues
- **xG** : Understat est en maintenance, donc 0 % de couverture.
- **API-Football** : l'offre gratuite ne couvre que 2022-2024, et le compte utilisé a été suspendu pendant les essais. Compos historiques : 0 %. Blessures : environ 16 % des matchs.
- **Cotes historiques Winamax et Betclic** : elles n'existent pas, donc la simulation suppose 6,5 % de marge, ce qui est optimiste. En direct, The Odds API ne publie pas leur plus/moins 2,5.
- **Pinnacle** : il disparaît de football-data à la mi-janvier 2026. Le repli se fait alors sur la moyenne du marché.
- **Heure du relevé** : les cotes « d'ouverture » de football-data sont relevées à une heure approximative (vendredi ou mardi).
- **Données de football-data.co.uk** : la source autorise tous les robots, mais son robots.txt bloque nommément les robots d'IA. Les CSV ont été téléchargés une fois par le script du projet. Pour respecter strictement cette règle, télécharge-les toi-même dans `data/raw/football_data/`.

## ⚠️ Avertissement sur les jeux d'argent
Les paris sportifs comportent un risque réel de perte. Le marché est efficient, et cet outil ne démontre **aucun** avantage. Ne mise que ce que tu peux perdre, uniquement sur des **sites agréés par l'ANJ**, et jamais pour te refaire. Si le jeu devient un problème : **Joueurs Info Service, 09 74 75 13 13** (appel non surtaxé), joueurs-info-service.fr. Interdit aux mineurs.
