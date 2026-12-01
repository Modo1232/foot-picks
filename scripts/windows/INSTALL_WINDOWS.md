# Installer foot-picks sur Windows (pas à pas)

foot-picks est un outil d'**aide à la décision**. Il ne place **jamais** de pari, ne se connecte à
**aucun** compte Winamax ou Betclic et n'automatise aucune mise. Il propose 0 à 2 paris par jour ;
c'est vous qui décidez et qui misez vous-même.

## 1. Installer Python
1. Allez sur https://www.python.org/downloads/ et téléchargez Python 3.12 (ou plus récent).
2. Lancez l'installateur et **cochez « Add python.exe to PATH »** en bas de la première fenêtre, puis « Install Now ».
3. Ouvrez l'**Invite de commandes** (touche Windows, tapez `cmd`, Entrée) et vérifiez : `python --version`.

## 2. Récupérer le projet
1. Installez Git : https://git-scm.com/download/win (options par défaut).
2. Dans l'invite de commandes :
   ```
   cd %USERPROFILE%
   git clone https://github.com/<votre-compte>/foot-picks.git
   cd foot-picks
   ```
   Le dossier du projet est alors `C:\Users\<vous>\foot-picks` (la « racine »).

## 3. Créer le fichier `.env` (vos clés d'API)
1. Dans la racine du projet (le dossier qui contient `config.yaml`), créez un fichier nommé exactement `.env`
   (Bloc-notes : Fichier > Enregistrer sous, « Type : Tous les fichiers », nom `.env`).
2. Écrivez-y deux lignes, sans espaces ni guillemets :
   ```
   ODDS_API_KEY=<votre clé The Odds API>
   API_FOOTBALL_KEY=<votre clé API-Football>
   ```
   Clés gratuites : https://the-odds-api.com et https://dashboard.api-football.com. Sans clé API-Football,
   l'outil fonctionne quand même et affiche « compo : inconnue (API-Football indisponible) ».
3. **Ne commitez jamais `.env`** : il est déjà dans `.gitignore`. Ne l'envoyez à personne.

## 4. Installer les dépendances et le garde-fou anti-fuite de clés
```
python -m venv .venv
.venv\Scripts\python -m pip install -e .
git config core.hooksPath .githooks
```
La dernière ligne active un contrôle qui refuse tout commit contenant une clé.

## 5. Premier lancement (à la main)
```
.venv\Scripts\python -m footpicks.data.build --no-understat
.venv\Scripts\python -m footpicks train
scripts\windows\today.bat
```
`build` télécharge les résultats football-data (gratuit, ~4 min) ; `train` prépare le modèle (~30 s, une fois).

## 6. Créer les tâches planifiées
Les scripts écrivent leur sortie dans `logs\` (ex. `logs\today.log`). Copiez ces commandes dans
l'invite de commandes (remplacez `C:\Users\vous\foot-picks` par votre chemin) :
```
schtasks /Create /TN "foot-picks\today"   /SC WEEKLY /D TUE,FRI /ST 13:05 /TR "C:\Users\vous\foot-picks\scripts\windows\today.bat"
schtasks /Create /TN "foot-picks\lineups" /SC DAILY /ST 11:00 /RI 60 /DU 0013:00 /TR "C:\Users\vous\foot-picks\scripts\windows\lineups.bat"
schtasks /Create /TN "foot-picks\settle"  /SC DAILY /ST 23:30 /TR "C:\Users\vous\foot-picks\scripts\windows\settle.bat"
schtasks /Create /TN "foot-picks\report"  /SC MONTHLY /D 1 /ST 08:00 /TR "C:\Users\vous\foot-picks\scripts\windows\report.bat"
```
Avec l'interface : menu Démarrer > « Planificateur de tâches » > « Créer une tâche de base » > nom
`foot-picks today` > Hebdomadaire > mardi et vendredi > 13:05 > « Démarrer un programme » > choisir
`scripts\windows\today.bat`.
Pour `lineups` : déclencheur quotidien à 11:00, puis dans Propriétés > Déclencheurs > Modifier :
« Répéter la tâche toutes les 1 heure pendant 13 heures ». Cochez « Exécuter même si l'utilisateur n'est
pas connecté » si le PC reste allumé sans session ouverte.

Horaires conseillés : `today` les mardis et vendredis à 13 h 05 (juste après le relevé du modèle, 12 h à
Londres = 13 h à Paris), `lineups` toutes les heures de 11 h à 23 h (il lit aussi vos réponses Telegram ; il
n'appelle aucune API de cotes s'il n'y a pas de proposition dont le coup d'envoi est dans 40 à 105 minutes),
`settle` 23 h 30, `report` le 1er du mois. Le Planificateur de tâches suit l'heure de Windows : le passage à
l'heure d'été ou d'hiver est automatique.
Quand vous avez parié (ou décidé de ne pas parier), répondez sur Telegram (`/pris 2,10 12`, `/passe 12`) ou
lancez à la main `.venv\Scripts\python -m footpicks confirm` (il demande la cote affichée chez Winamax/Betclic).

### Telegram (optionnel)
Ajoutez dans `.env` les lignes `TELEGRAM_BOT_TOKEN=` et `TELEGRAM_CHAT_ID=` suivies de vos valeurs (guide :
[`docs/TELEGRAM.md`](../../docs/TELEGRAM.md)), puis testez : `.venv\Scripts\python -m footpicks telegram test`.
Les scripts `.bat` passent `--telegram` par défaut (variable `TG`) ; sans jeton, ils affichent un message clair.
Pour ne rien envoyer : `set TG=--no-telegram` en tête du script.

## 7. Coût en crédits (calcul explicite)
The Odds API (offre gratuite 500 crédits/mois ; budget configuré : 450). Coût d'un appel = marchés × régions.
Nous demandons 1 marché (1N2 ; Winamax et Betclic ne publient pas le plus/moins 2,5 sur The Odds API) et
10 bookmakers nommés au plus (= 1 région) : **1 crédit par championnat relevé**.
- `today` : seulement les championnats qui jouent pendant le relevé, au plus 5 × 1 = **5 crédits par lancement**
  (2 lancements par semaine : mardi et vendredi, soit 9 au plus par mois = 45 crédits).
- `lineups` : 1 crédit par championnat d'une proposition, au plus 2 propositions = **2 crédits/jour**.
- `settle` et `report` : **0 crédit** (résultats football-data).
- Pire cas (si `today` tournait tous les jours) : (5 + 2) × 31 jours = **217 crédits/mois** ≤ 450 ; avec la
  cadence mardi + vendredi : 9 × (5 + 2) = **63 crédits/mois**. Si vous réactivez le marché plus/moins 2,5
  (`picks.live.markets` dans `config.yaml`) : (10 + 2) × 31 = 372 crédits/mois, toujours ≤ 450.
  `today` garde en plus une réserve de 2 crédits par jour restant du mois pour `lineups`.
API-Football (100 requêtes/jour, budget 90) : « matchs du jour » (2 au plus, cache de 3 h) + 1 par compo (≤ 2)
+ 1 pour les résultats = **≤ 5 requêtes/jour**.
Chaque script lance d'abord `python -m footpicks budget --check <commande>` : si le quota serait dépassé,
il refuse (code 3) sans appeler l'API. `python -m footpicks budget` affiche ce calcul et la consommation du mois.

## 8. Variante GitHub Actions (sans PC allumé)
Le fichier `.github/workflows/footpicks.yml` lance les mêmes commandes. Ajoutez les clés dans GitHub :
dépôt > **Settings** > **Secrets and variables** > **Actions** > **New repository secret** :
nom `ODDS_API_KEY`, valeur = votre clé ; recommencez avec `API_FOOTBALL_KEY`, `TELEGRAM_BOT_TOKEN` et
`TELEGRAM_CHAT_ID` (voir [`docs/TELEGRAM.md`](../../docs/TELEGRAM.md)). Les secrets ne sont jamais
affichés. L'état (propositions, bankroll, compteur de crédits) est enregistré sur la branche `footpicks-state`.
Utilisez **un dépôt privé**. N'activez pas les deux variantes en même temps : elles compteraient les crédits
chacune de leur côté et pourraient proposer deux fois.
