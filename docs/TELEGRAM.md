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

## 3. Ajouter les 4 secrets dans GitHub

Dépôt → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**, quatre fois :

| Nom (exactement) | Valeur |
|---|---|
| `TELEGRAM_BOT_TOKEN` | le jeton de l'étape 1 |
| `TELEGRAM_CHAT_ID` | le nombre de l'étape 2 |
| `ODDS_API_KEY` | ta clé The Odds API (https://the-odds-api.com) |
| `API_FOOTBALL_KEY` | ta clé API-Football (facultative : sans elle, « compo : pas encore connue ») |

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

⚠️ Les paris sportifs comportent un risque réel de perte ; cet outil ne démontre **aucun** avantage
(**ARGENT RÉEL : NON** tant que les critères go/no-go ne sont pas remplis). Mise uniquement sur un site agréé
ANJ, jamais pour te refaire. Aide : **Joueurs Info Service, 09 74 75 13 13** (appel non surtaxé). Interdit aux mineurs.
