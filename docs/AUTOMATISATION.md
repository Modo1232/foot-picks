# Lancer foot-picks automatiquement (pas à pas)

Une fois ces étapes faites, tu n'as plus rien à lancer. Chaque matin vers 8 h 17 (heure de Paris), GitHub :
1. télécharge les résultats et les matchs à venir avec leurs cotes ;
2. calcule les probabilités de **chaque match** pour **chaque pari** (1N2, double chance, +/-1,5, 2,5 et 3,5 buts, les deux équipes marquent, handicap) ;
3. donne **une proposition par match** et le **combiné le plus probable** ;
4. ne met une **mise en euros** que si le modèle voit de la valeur, dans les limites de risque ;
5. note tout dans le suivi papier, puis règle les paris passés avec les vrais résultats ;
6. publie le rapport dans `reports/daily/latest.md` et te l'envoie sur Telegram si tu l'as configuré.

L'outil ne mise jamais à ta place.

## Étape 1 : mettre le code sur `main`
Les tâches planifiées de GitHub ne tournent que sur la branche principale.
Sur GitHub, ouvre une Pull Request de `claude/happy-dirac-vw160v` vers `main`, puis fusionne-la (« Merge »).

## Étape 2 : autoriser GitHub Actions à écrire
Va dans le dépôt, puis **Settings → Actions → General → Workflow permissions**, coche **Read and write permissions**, puis **Save**.

## Étape 3 (facultatif) : Telegram sur ton téléphone
1. Dans Telegram, parle à **@BotFather**, envoie `/newbot` et note le **jeton** (token).
2. Envoie un message à ton nouveau bot, puis ouvre `https://api.telegram.org/bot<TON_JETON>/getUpdates` dans un navigateur. Le nombre après `"chat":{"id":` est ton **chat_id**.
3. Dans le dépôt, va dans **Settings → Secrets and variables → Actions → New repository secret** et crée :
   - `TELEGRAM_BOT_TOKEN` = le jeton
   - `TELEGRAM_CHAT_ID` = le chat_id

Ne mets jamais le jeton dans un fichier du dépôt.

## Étape 4 : premier lancement
Va dans l'onglet **Actions → daily-analysis → Run workflow**. Après 3 à 10 minutes, le rapport apparaît dans `reports/daily/`.

## Sur ton PC (sans GitHub)
```bash
pip install -r requirements.txt && pip install -e .
python -m footpicks auto              # télécharge, analyse, écrit reports/daily/latest.md
python -m footpicks auto --demo       # essai sur la ligue synthétique, sans réseau
```
Sous Windows, tu peux le lancer chaque matin avec le Planificateur de tâches (action : `python -m footpicks auto`, dossier de départ : le dossier du projet).

## Lire le rapport
- **VALUE** : le modèle voit une espérance positive. Une mise est proposée dans les tickets.
- **INFO** : c'est la meilleure option du match, mais sans valeur. Mise : 0 €.
- **NO ODDS** : pas de cote disponible. Seule la probabilité du modèle est donnée.
- **Suivi papier** : pour chaque type de pari, compare le taux promis au taux réel, et regarde la CLV moyenne. Tant qu'il n'y a pas **150 tickets avec une CLV moyenne au-dessus de +1 % et un ROI positif**, reste en simulation.

⚠️ Aucun pari n'est sûr. Ne mise que ce que tu peux perdre. 18+. Joueurs Info Service : 09 74 75 13 13.
