# Recevoir les propositions sur Telegram (pas à pas)

foot-picks est un outil d'**aide à la décision**. Il ne place **jamais** de pari et ne contacte
**aucun** bookmaker. Il t'**envoie** sur Telegram le match et la mise à faire ; c'est **toi** qui mises,
dans l'app Winamax ou Betclic, si tu le décides.

Ce guide suppose que tu as **déjà un bot Telegram** et que le projet est sur GitHub.
Tout tourne dans GitHub Actions : ton ordinateur peut rester éteint.

---

## 1. Récupérer le jeton (token) de ton bot

1. Dans Telegram, ouvre la conversation avec **@BotFather**.
2. Envoie `/mybots`, choisis **ton bot**, puis **API Token**.
3. BotFather affiche le jeton : une suite de chiffres, deux-points, puis une trentaine de lettres et
   chiffres (forme `123456789:AAH…`).

> 🔒 **Ce jeton donne le contrôle total de ton bot.** Ne le colle **jamais** dans un chat (ni Telegram, ni
> un assistant IA, ni un forum), ni dans un fichier suivi par git (`config.yaml`, README, code…). Il va
> **uniquement** dans les secrets GitHub (étape 3) ou, pour un usage local, dans le fichier `.env` (ignoré
> par git). Le projet refuse tout commit qui contient un jeton (`scripts/check_secrets.py`).
> S'il a fuité : @BotFather → `/mybots` → ton bot → **API Token** → **Revoke current token**.

## 2. Trouver ton chat_id (l'identifiant de TA conversation avec le bot)

Le bot n'acceptera des commandes **que** depuis cette conversation : tout autre message est ignoré.

**Méthode conseillée (sans jamais afficher le jeton) :**
1. Ajoute d'abord le secret `TELEGRAM_BOT_TOKEN` (étape 3, il suffit pour cette méthode).
2. Dans Telegram, ouvre la conversation avec ton bot et envoie-lui « bonjour ».
3. Sur GitHub : onglet **Actions** → workflow **foot-picks** → **Run workflow** → commande
   **`telegram-whoami`** → **Run workflow**.
4. Ouvre l'exécution, étape « Lancer la commande » : elle affiche **uniquement** `chat.id = 123456789`
   (jamais le jeton). Ce nombre (avec le signe `-` s'il y en a un) est ton `TELEGRAM_CHAT_ID`.
   Dépôt public : les journaux sont visibles de tous ; supprime ensuite cette exécution (menu `…` →
   **Delete workflow run**). Le chat_id seul ne permet rien sans le jeton, mais autant ne pas le publier.

**Autre méthode (navigateur), avec prudence :** ouvre
`https://api.telegram.org/bot<TON_JETON>/getUpdates` après avoir envoyé « bonjour » au bot, et lis
`"chat":{"id": …}`. ⚠️ Le jeton se retrouve alors dans l'historique du navigateur : fais-le en navigation
privée, sur ton propre appareil, et ne partage jamais cette adresse ni une capture d'écran. Si le bot a un
webhook actif, cette page renvoie une erreur 409 (voir la section 8).

## 3. Ajouter les secrets dans GitHub

Dépôt → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**, une fois par ligne :

| Nom (exactement) | Valeur |
|---|---|
| `TELEGRAM_BOT_TOKEN` | le jeton de l'étape 1 |
| `TELEGRAM_CHAT_ID` | le nombre de l'étape 2 |
| `ODDS_API_KEY` | ta clé The Odds API (https://the-odds-api.com) |
| `API_FOOTBALL_KEY` | ta clé API-Football (facultative : sans elle, « compo : pas encore connue ») |
| `SPORTMONKS_API_TOKEN` | ton jeton Sportmonks (facultatif, compos officielles : voir la section 11) |

Les secrets ne sont jamais affichés dans les journaux (GitHub les masque, et le code remplace en plus
`bot<jeton>` par `bot***` dans tout journal ou message d'erreur).

## 4. Fusionner dans `main`

Les tâches planifiées (`schedule`) de GitHub **ne tournent que sur la branche par défaut** (`main`).
Fusionne la branche de travail dans `main` (pull request → **Merge**). Ensuite, l'onglet **Actions** doit
montrer le workflow **foot-picks**. S'il est désactivé, clique **Enable workflow**.

## 5. Tester : workflow manuel `telegram-test`

**Actions** → **foot-picks** → **Run workflow** → commande **`telegram-test`** → **Run workflow**.
En moins d'une minute, tu reçois : « ✅ Test foot-picks : le bot fonctionne… ». Sinon, ouvre l'exécution :
le message d'erreur dit ce qui manque (secret absent, jeton révoqué, chat_id faux…).

En local (facultatif) : ajoute `TELEGRAM_BOT_TOKEN=` et `TELEGRAM_CHAT_ID=` suivis de tes valeurs dans
`.env`, puis `python -m footpicks telegram test`. Les commandes `today`, `lineups`, `settle` et `report`
acceptent `--telegram` / `--no-telegram` ; par défaut elles suivent `notify.telegram.enabled` de
`config.yaml` (désactivé en local ; le workflow GitHub passe `--telegram`).

## 6. Une journée type

Horaires en heure de Paris ; GitHub gère seul l'heure d'été et d'hiver (voir la section 9).
GitHub peut retarder une tâche planifiée de quelques minutes (parfois davantage en cas de forte charge).

**Vendredi 13:05** (et mardi 13:05) — juste après le relevé des cotes du modèle (12:00 à Londres) :

```
🎯 Proposition #12
⚽ Lens – Lyon (Ligue 1)
📅 sam. 05/12 à 17:00 (heure de Paris)
👉 Pari : Victoire Lens
🏦 Winamax · cote relevée 2,40 · cote mini 2,27
💶 MISE : 2,00 €
📊 Proba 50,0 % · edge +20,0 %
👥 Compo : pas encore connue

Vérifie la cote dans l'app. Si elle est ≥ 2,27, mise 2,00 €, puis réponds /pris <cote> 12 ou /passe 12

ARGENT RÉEL : NON (0/150 suivies, CLV moyenne n/d)
⚠️ Jeu d'argent : risque réel de perte. Mise uniquement ce que tu peux perdre, sur un site agréé ANJ, …
```

Ou, le plus souvent : « 🙅 **Aucun pari aujourd'hui, mieux vaut ne pas miser.** »

**Ce que tu fais :** ouvre l'app, regarde la cote. Si elle est **≥ la cote mini**, mise **le montant indiqué**,
puis réponds `/pris 2,35 12` (la cote que tu as eue, puis l'identifiant). Si tu ne mises pas : `/passe 12`.

**Réponse du bot :** les réponses sont lues **à chaque passage horaire** (vers hh:17 de 11 h à 23 h) : ce
n'est pas un chat en direct, la réponse peut prendre jusqu'à une heure. Le bot recalcule l'edge avec ta cote :
« ✅ #12 enregistré… » ou « ❌ #12 ANNULÉ, ne mise pas (…) » si l'edge est ≤ 0, la cote < 1,50 ou si elle ne
bat plus le marché (filtre CLV). La règle « cote ≥ cote mini » suffit pour décider tout de suite.

**Samedi à 15:17** (passage horaire 40 à 105 min avant le coup d'envoi de 17:00) : relecture des cotes et des compos.
« ✅ #12 Lens – Lyon (Victoire Lens) : toujours valable (cote 2,35 Winamax, mini 2,27, mise 2,00 €) » ou
« ❌ #12 … : ANNULÉ, ne mise pas (edge −3,0 % ≤ 0 à la cote 1,90) ».

**Vers 23:35** : « 🏁 Résultats » — résultat de chaque pari, gain ou perte, bankroll suivie (tes vrais paris)
et fictive (toutes les propositions), CLV.

**Le 1er du mois** : « 📈 Bilan du mois » + go/no-go ; le rapport HTML complet est en **artefact** de
l'exécution (onglet Actions → l'exécution → **Artifacts**).

**Si la bankroll tombe à 50 €** : message dédié « 🛑 STOP » ; plus aucune proposition n'est envoyée.

### Commandes que tu peux envoyer au bot
| Commande | Effet |
|---|---|
| `/pris <cote> [id] [mise]` | tu as vu cette cote (ex. `/pris 2,10 12` ou `/pris 2,10 12 1,5`) ; sans id : la seule proposition en attente |
| `/passe [id]` | tu ne mises pas |
| `/statut` | propositions en cours, bankroll, crédits d'API restants |
| `/aide` | la liste des commandes |
| `/observation` | cumul du mode Observation (section 12) : favori du modèle juste X/Y, log loss modèle contre marché |

Une seule décision par proposition (pas de doublon) ; un message n'est jamais traité deux fois (offset
`getUpdates` gardé dans `state.sqlite`, sur la branche `footpicks-state`). Les messages venant d'une autre
conversation que la tienne sont ignorés (et journalisés sans leur contenu).

## 7. Ce que ça coûte

- **The Odds API** (budget 450 crédits/mois) : `today` ≤ 5 crédits par lancement (1 par championnat qui
  joue) × 9 lancements au plus par mois (mardis + vendredis) = 45 ; `lineups` ≤ 2 crédits par relevé × 9 = 18 ;
  `settle`, `report` et Telegram : 0. **Total ≤ 63 crédits/mois** (+ lancements manuels). Tout dépassement
  est refusé avant l'appel (`python -m footpicks budget --check`).
- **Minutes GitHub Actions** (chaque job est arrondi à la minute supérieure) :
  ≈ 430 passages horaires × 1 min (la plupart s'arrêtent en ~20 s : ni installation ni API) + ≈ 60 passages
  `settle` × 1 min + travail réel (today ≈ 9 × 6 min, lineups/réponses ≈ 70 × 3 min, settle ≈ 20 × 3 min,
  report ≈ 5 min) ≈ **830 min/mois**.
  - Dépôt **public** : **gratuit**, sans limite, pour les runners standard (documentation GitHub
    « GitHub Actions billing », vérifiée le 01/12/2026). Mais l'historique de paris (branche
    `footpicks-state`) et les journaux sont alors publics.
  - Dépôt **privé** (GitHub Free) : **2 000 min/mois** incluses → ≈ 42 % du quota. Le compteur est visible
    dans Settings → Billing.
  - Dépôt public : GitHub peut désactiver les tâches planifiées après 60 jours sans activité ; réactive-les
    alors dans l'onglet Actions.

## 8. Si ton bot sert déjà à autre chose

Envoyer des messages (`sendMessage`) marche toujours, même si le bot sert ailleurs. Le problème vient de la
**lecture des réponses** (`getUpdates`) :

- **Le bot a un webhook** (il est branché sur un autre service, ex. n8n, Make, un serveur) : Telegram refuse
  `getUpdates` (erreur 409). foot-picks affiche alors : « ce bot est déjà utilisé par un autre service
  (webhook) : crée un bot dédié avec @BotFather ou désactive les réponses (notify.telegram.read_replies:
  false) ». Il ne supprime **jamais** le webhook lui-même (cela casserait ton autre service).
- **Un autre programme lit déjà `getUpdates`** sur ce bot : les deux se « volent » les messages.

Deux solutions :
1. **Conseillé : un bot dédié.** @BotFather → `/newbot` → un nom (ex. « Mes picks ») → récupère le nouveau
   jeton → remplace le secret `TELEGRAM_BOT_TOKEN` → envoie « bonjour » au nouveau bot → `telegram-whoami`
   (le chat_id ne change pas en général) → `telegram-test`.
2. **Garder le bot sans réponses :** dans `config.yaml`, mets `read_replies: false` sous `notify:` →
   `telegram:`. Tu reçois toujours les propositions ; tu enregistres tes décisions à la main avec
   `python -m footpicks confirm` (ou pas du tout : la bankroll fictive reste suivie).

## 9. Horaires, heure d'été et d'hiver

GitHub ne connaît que l'heure UTC. Chaque tâche est donc programmée aux **deux** heures UTC possibles
(Paris = UTC+1 en hiver, UTC+2 en été) et `scripts/schedule_guard.py` (fuseau `Europe/Paris`) ne laisse
passer que la bonne, une seule fois :

| Tâche | Heure de Paris | cron (UTC) |
|---|---|---|
| today (+ réponses, settle) | mardi et vendredi 13:05 | `5 11,12 * * 2,5` |
| réponses + lineups | chaque heure à :17, de 11:17 à 23:17 | `17 9-22 * * *` |
| settle | ≈ 23:35 | `35 21,22 * * *` |
| report | le 1er du mois, 08:07 (hiver) / 09:07 (été) | `7 7 1 * *` |
| observe (mode Observation) | chaque jour 12:15, sauf mardi/vendredi (lancé avec today à 13:05) | `15 10,11 * * *` |

Pourquoi 13:05 et pas 12:05 : le modèle relève ses cotes « d'ouverture » à **12:00 heure de Londres**,
soit **13:00 à Paris** toute l'année ; 12:05 à Paris tomberait **avant** ce relevé.
`concurrency` empêche deux exécutions simultanées (une seule écrit l'état à la fois).

## 10. Dépannage rapide

| Symptôme | Cause probable |
|---|---|
| `telegram-test` : « TELEGRAM_BOT_TOKEN … manquant » | secret absent ou mal nommé |
| « HTTP 401 … Unauthorized » | jeton faux ou révoqué |
| « HTTP 400 … chat not found » | chat_id faux, ou tu n'as jamais écrit au bot |
| avertissement « webhook » | voir la section 8 |
| aucune tâche planifiée ne tourne | workflow pas encore dans `main`, ou désactivé (onglet Actions) |
| « Quota : … refusé » | budget de crédits atteint : la commande est sautée, rien n'est dépensé |

## 11. Compos officielles avec Sportmonks

Facultatif. Sportmonks (offre **Football FREE**) publie les compos officielles ~1 h avant le coup d'envoi.
Couverture actuelle : **Premier League et Bundesliga** (« top leagues tournantes » : elles changent, l'outil relit
`/leagues` au plus une fois par 24 h), plus la Superliga danoise et la Premiership écossaise (hors de nos 5
championnats). Quota : 180 appels/heure ; l'outil s'arrête à **150** (fenêtre glissante de 60 min) et à 1 200 par
jour, compteur commun dans `state.sqlite`. Usage réel : 1 appel `/leagues` par jour + 1 à 2 appels par passage
`lineups` qui a une proposition en attente.

1. Sur [my.sportmonks.com](https://my.sportmonks.com/) → **API** → **Tokens** → crée un jeton (il n'est affiché
   qu'une fois). 🔒 Comme le jeton Telegram : jamais dans un chat, un fichier suivi par git ou une capture.
2. GitHub → **Settings** → **Secrets and variables** → **Actions** → **New repository secret** :
   nom **`SPORTMONKS_API_TOKEN`**, valeur = le jeton.
3. **Actions** → **foot-picks** → **Run workflow** → commande **`sportmonks-test`**. Elle fait 1 à 2 appels et
   affiche **uniquement** : statut HTTP, ligues accessibles, nombre de matchs du jour, compos publiées ou non
   (et le quota restant). Jamais le jeton (il passe dans l'en-tête `Authorization`, jamais dans une URL). Si
   Telegram est configuré, le même résumé t'est envoyé.
   - `HTTP 401` : jeton faux ou supprimé → recrée-le et remplace le secret.
   - `Couverture foot-picks : aucun des 5 championnats` : la rotation de l'offre ne couvre plus EPL/Bundesliga.
   - Sans secret : « SPORTMONKS_API_TOKEN absent », code 0 : tout continue en mode dégradé, sans erreur.

**Ordre des sources** pour la compo d'un match proposé : Sportmonks si la ligue est couverte ce jour-là ; sinon
API-Football s'il n'est pas suspendu ; sinon « compo : inconnue ». Le message indique la source :

```
✅ #12 Arsenal – Man City (Victoire Arsenal) : toujours valable (…) · compo connue (Sportmonks) · titulaires habituels absents : Arsenal : Martin Ødegaard (remplaçant)
   ⚠️ titulaire(s) clé(s) absent(s) : vérifie avant de miser
```

- **Titulaire habituel** = titulaire dans **au moins 60 % des 5 derniers matchs** dont la compo est en cache
  (3 sur 5). Moins de 3 compos passées en cache : le message dit seulement « compo officielle publiée ». L'historique
  se remplit tout seul à chaque passage ; `python -m footpicks.data.sportmonks --backfill 21` l'amorce
  (≈ 1 appel par jour remonté).
- **Règle honnête :** la compo **ne change pas** les probabilités du modèle (les absences n'ont pas amélioré le
  modèle en backtest). Elle sert à t'informer. Elle n'annule pas la proposition, sauf si tu mets
  `cancel_if_key_absent: true` sous `lineups:` dans `config.yaml`.
- Un nom d'équipe Sportmonks différent du nôtre n'est utilisé qu'après relecture :
  `python -m footpicks aliases --review`, puis `--verify LIGUE "NOM" --source sportmonks`. En attendant, la compo
  vient d'API-Football ou reste « inconnue ».

## 12. Mode Observation (ne pas miser)

Tu ne veux pas miser, juste voir chaque jour ce que prédit le modèle, puis savoir le soir s'il avait raison.
C'est le **mode Observation** : `python -m footpicks observe [--date AAAA-MM-JJ] [--telegram] [--offline]`.
Ce ne sont **pas** des propositions : aucune mise, aucun montant, rien à faire dans l'app.

**Vers 12:15 chaque jour** (mardi et vendredi : juste après les propositions de 13:05) :

```
👀 OBSERVATION — ne pas miser
📅 sam. 05/12 · modèle v2 figé · marché = consensus sans marge (power)
• Lens – Lyon 21:00 · modèle 1 48 % / N 27 % / 2 25 % · marché 45/28/27 · favori : Lens (écart +3 pts)
• Nice – Brest 17:00 · modèle 1 45 % / N 30 % / 2 25 % · marché 27/28/45 · favori : Nice (écart +18 pts) (proposition #12 envoyée séparément)
Cotes du marché : The Odds API
```

- **modèle** : probas 1/N/2 du modèle live figé (v2) ; **favori** = l'issue la plus probable pour le modèle.
- **marché** : probas équitables du consensus des bookmakers relevés (Winamax et Betclic compris s'ils sont
  relevés), sans marge (dévigoration « power ») ; à défaut, la moyenne des cotes de `fixtures.csv`
  (football-data, gratuite). **écart** = modèle − marché sur le favori du modèle, en points.
- S'il n'y a aucun match : « Pas de match aujourd'hui dans les 5 championnats ».
- Chaque match est enregistré **une seule fois par jour** (table `observations`, clé unique jour + match).

**Vers 23:35**, avec le bilan des propositions :

```
📋 BILAN OBSERVATION (aucune mise)
✅ Lens 2-1 Lyon · favori du modèle : Lens
❌ Nice 0-1 Brest · favori du modèle : Nice
⏳ Milan – Parma : résultat pas encore publié (en attente)

Cumul depuis le début : favori du modèle juste 31/58 (53 %) — favori du marché juste 33/58
Log loss moyenne sur 58 match(s) : modèle 0,998 · marché 0,981 (plus bas = mieux ; avantage marché)
Échantillon trop petit pour conclure (58 match(s) < 100).
```

Résultats : CSV football-data de la saison (gratuit), API-Football en secours s'il est disponible. Un résultat
pas encore publié reste **en attente** et est réglé le lendemain (au bout de 4 jours sans résultat, match
reporté : retiré du cumul). Sportmonks ne fournit pas encore les scores à l'outil (compos seulement).
Envoie `/observation` au bot pour recevoir le cumul à tout moment.

**Crédits The Odds API** : `observe` réutilise les relevés du jour déjà en base (mardi/vendredi : celui de
`today`, 0 crédit). Il ne refait un relevé (h2h, 1 crédit par championnat) que si aucun relevé n'a moins de 6 h,
et seulement pour les championnats qui jouent ce jour-là, dans la limite du budget (réserve `lineups`
gardée). Sinon il prend les cotes gratuites de `fixtures.csv`. Au pire 5 crédits × 22 jours = 110 par mois ;
avec `today` et `lineups` (63) : **≤ 173 crédits/mois** pour un budget de 450 (`python -m footpicks budget`).
Un taux de « favori juste » élevé ne veut pas dire qu'on gagnerait de l'argent : le marché fait déjà ce pari,
avec une marge.

⚠️ Les paris sportifs comportent un risque réel de perte ; cet outil ne démontre **aucun** avantage
(**ARGENT RÉEL : NON** tant que les critères go/no-go ne sont pas remplis). Mise uniquement sur un site agréé
ANJ, jamais pour te refaire. Aide : **Joueurs Info Service, 09 74 75 13 13** (appel non surtaxé). Interdit aux mineurs.
