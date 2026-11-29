# Rapport DONNÉES (29/11/2026)
## Sources et construction
- **football-data.co.uk** : `mmz4281/{saison}/{E0,F1,SP1,D1,I1}.csv`, saisons 1516 → 2526 + 2627 (en cours,
  arrêtée au 23/11/2026). 60 fichiers en cache dans `data/raw/football_data/{saison}/` ; seule la saison en
  cours est re-téléchargée. robots.txt : `User-agent: *` autorisé (seuls des robots d'IA nommés sont bloqués) ;
  UA `foot-picks/0.1`, 3 s entre requêtes.
- **Understat** : **indisponible**. Toutes les URL (`/league/EPL/2015`, `/getLeagueData/EPL/2015` avec
  `X-Requested-With`, `/robots.txt`) renvoient la même page statique « We will come back soon » (HTTP 200,
  nginx, `Last-Modified: 03/11/2026`). Le module gère les deux formats (endpoint JSON, ancien `datesData`),
  détecte la page de maintenance et s'arrête dès la 1re réponse (1 seule requête de données consommée).
  → **`home_xg`, `away_xg`, `understat_id` sont NULL partout** pour l'instant.
- Base : `python -m footpicks.data.build` (idempotent, `--offline` = cache seul) ; contrôles : `footpicks.data.quality -v`.

## Matchs (20 311 lignes, dont 19 763 saisons 1516-2526)
| saisons | EPL | L1 | LIGA | BUN | SA |
|---|---|---|---|---|---|
| 1516-1819, 2021-2223 | 380 | 380 | 380 | 306 | 380 |
| 1920 | 380 | **279** (arrêt COVID) | 380 | 306 | 380 |
| 2324-2526 | 380 | **306** (18 clubs) | 380 | 306 | 380 |
| 2627 (en cours) | 110 | 99 | 129 | 90 | 120 |

Saisons complètes : effectif attendu, toutes les affiches présentes, 0 doublon. SA 1920 finit le 02/08/2020.

## Couverture des cotes (part des matchs non NULL)
| colonnes | 1516-1819 | 1920-2425 | 2526 | 2627 |
|---|---|---|---|---|
| `ps_*` Pinnacle ouverture | ≥ 99,7 % | ≥ 99,8 % | **51,5 %** | **0 %** |
| `psc_*` Pinnacle clôture | ≥ 99,9 % | 100 % | **51,3 %** | **0 %** |
| `b365_*` | ≥ 99,9 % | ≥ 99,8 % | 100 % | 100 % |
| `b365c_*`, `avgc_*` (clôtures) | **0 %** | ≥ 99,9 % | 100 % | 100 % |
| `avg_*`, `max_*` (BbAv/BbMx avant 1920) | 100 % | ≥ 99,9 % | 100 % | 100 % |
| `p_o25/p_u25` Pinnacle O/U | **0 %** | 98,7-99,8 % | 50,9 % | 0 % |
| `pc_o25/pc_u25` | **0 %** | 98,9-100 % | 50,9 % | 0 % |
| `b365_o25`, `b365c_o25`, `avgc_o25` | **0 %** | ≥ 99,6 % | 100 % | 100 % |
| `avg_o25` (BbAv>2.5 avant 1920) | 100 % | ≥ 99,9 % | 100 % | 100 % |

- **Pinnacle disparaît de football-data à la mi-janvier 2026** (dernières cotes : 04/01 L1, 08/01 EPL,
  12/01 LIGA, 14-15/01 BUN/SA) : la saison gardée de côté 2526 n'a de cotes Pinnacle que sur 898 / 1 752 matchs,
  2627 aucune. Impact direct sur la cote « française » simulée et la CLV : à arbitrer (repli Bet365/Avg ?).
- Avant 1920 : pas de clôture hors Pinnacle 1X2, ni O/U Pinnacle. Pinnacle clôture manquante 1516-2425 : 2 matchs.

## Appariement xG
0 % (Understat indisponible). Le mécanisme est prêt et testé : alias figés `src/footpicks/data/team_aliases.csv`
(42 noms Understat ≠ football-data, saisis d'après les intitulés connus d'Understat, `verified=0` tant qu'ils
n'ont pas été confrontés aux vraies données), puis normalisation, difflib restreint au championnat/saison, et
vote sur les rencontres (date ±1 j, même score). Sur un jeu simulé avec ces noms, 100 % des noms et des matchs
sont appariés. Tout nouveau nom est ajouté au CSV avec `verified=0` ; un nom non résolu fait échouer le build.
Relancer le build quand le site revient (≤ 55 requêtes/exécution, 3 s d'écart). Colonnes hors contrat
`fd_hxg/fd_axg` : xG publiés par football-data en 2627 seulement (source non documentée), non mélangés à `home_xg`.

## Anomalies et traitement
- Cotes < 1,01 (13 : des `0` = manquant, un `AvgC>2.5 = 0.42`) → NULL au parsing.
- Après nettoyage : 0 cote hors [1,01 ; 100], 0 marge Pinnacle 1X2 hors [1,00 ; 1,10], 0 résultat incohérent.
- Marges anormales conservées (contrôle `other_overround`) : 13 `avg_o25/u25` avant 1920 (≤ 1,34), 1 `avgc`, 1 `avg`, 1 `b365`.
- `kickoff` = heure de Londres ; avant 1920 (pas de colonne Time) : date + 15:00.

## Limites
- Pas de cotes BTTS historiques ; pas de matchs de coupe (nationale/européenne) : fatigue non observable.
- Cotes « d'ouverture » relevées vendredi/mardi, pas à la vraie ouverture. Pas de xG tant qu'Understat est en maintenance.
