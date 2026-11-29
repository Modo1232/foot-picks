# Contrat d'interface entre agents (fixé par le chef de projet)

Tout agent code contre ce contrat. Toute modification passe par le chef de projet.

## Emplacements
- Package : `src/footpicks/` (import `footpicks`, lancé avec `PYTHONPATH=src`).
- Données brutes / cache : `data/raw/` (gitignoré). Base : `data/footpicks.sqlite` (gitignorée).
- Configuration : `config.yaml` à la racine. Clés d'API : `.env` (jamais commité).
- Journalisation : module `logging`, logger `footpicks.<module>`. Pas de `print` hors CLI.

## Championnats (code → football-data / Understat)
| code | football-data | Understat |
|------|---------------|-----------|
| EPL  | E0 | EPL |
| L1   | F1 | Ligue_1 |
| LIGA | SP1 | La_liga |
| BUN  | D1 | Bundesliga |
| SA   | I1 | Serie_A |

Saisons codées `"1516"` … `"2526"` (+ `"2627"` en cours, exclue du backtest).

## Découpage temporel (FIGÉ)
- `1516` : échauffement uniquement (historique des modèles, aucune évaluation).
- Réglage : `1617` → `2122`
- Validation : `2223`, `2324`, `2425`
- Gardée de côté : `2526` — ouverte UNE fois en v1 : désormais « grillée », elle ne sert plus à aucun réglage.
- v1.1 : sélection (variantes, ablation) sur `2223` seule ; `2324`-`2425` = pseudo-test.

## Table SQLite `matches` (une ligne par match, noms canoniques)
Colonnes obligatoires :
`match_id TEXT PK` (= `f"{league}_{date}_{home}_{away}"`, espaces → `_`), `league`, `season`,
`date TEXT` (ISO `YYYY-MM-DD`), `kickoff TEXT` (ISO datetime heure de Londres si dispo, sinon date + `15:00`),
`home_team`, `away_team`, `fthg INT`, `ftag INT`, `ftr` (H/D/A), `hthg`, `htag`,
`hs`, `as_`, `hst`, `ast`, `hc`, `ac`, `hy`, `ay`, `hr`, `ar`,
cotes 1X2 (REAL, NULL si absentes) :
`ps_h ps_d ps_a` (Pinnacle « ouverture »), `psc_h psc_d psc_a` (Pinnacle clôture),
`b365_h b365_d b365_a`, `b365c_h b365c_d b365c_a`, `avg_h avg_d avg_a`, `avgc_h avgc_d avgc_a`, `max_h max_d max_a`,
plus/moins 2,5 : `p_o25 p_u25 pc_o25 pc_u25 b365_o25 b365_u25 b365c_o25 b365c_u25 avg_o25 avg_u25 avgc_o25 avgc_u25`,
xG (Understat, NULL si non trouvé) : `home_xg REAL`, `away_xg REAL`, `understat_id TEXT`.

Note : dans football-data, les cotes « d'ouverture » sont relevées en général le vendredi après-midi
(matchs du week-end) / mardi (milieu de semaine) ; les cotes « de clôture » juste avant le coup d'envoi.

## Table `team_names`
`source TEXT, source_name TEXT, canonical TEXT, PRIMARY KEY(source, source_name)`.
Le nom canonique = nom football-data.

## API Python
- `footpicks.data.load_matches(db_path=None, leagues=None, seasons=None) -> pd.DataFrame`
  trié par `kickoff`, colonnes ci-dessus, `kickoff` en `datetime64`.
- `footpicks.features.build_features(matches: pd.DataFrame) -> pd.DataFrame`
  indexé par `match_id`, uniquement des colonnes numériques de features.
  RÈGLE ANTI-FUITE (v1.1, horloge `footpicks.clock`) : chaque match a un `info_cutoff` = heure du relevé
  de ses cotes d'ouverture (match ven.→lun. : vendredi 12:00 précédent ; mar.→jeu. : mardi 12:00 précédent).
  Sa ligne n'utilise que des matchs TERMINÉS avant ce cutoff (`result_time` = coup d'envoi + 2 h depuis 1920,
  lendemain 00:00 avant), plus les informations pré-match du match lui-même (équipes, championnat, date,
  cotes d'ouverture). Jamais : buts, tirs, xG, cotes de clôture du match lui-même ni d'un match non terminé au
  cutoff. Un match du dimanche ne connaît donc pas les résultats du samedi. `mode="date"` reproduit la v1.
- `footpicks.models.*` : `fit(train_df)` / `predict_proba(df) -> DataFrame[p_h, p_d, p_a, p_o25, p_u25, p_btts_y, p_btts_n]`.
- `footpicks.markets.devig(odds_list) -> probs` (méthode proportionnelle par défaut, « power » en option).

## Marchés et cotes en backtest
- 1X2, double chance (1X, X2, 12 — cotes dérivées, voir rapport BACKTEST), plus/moins 2,5.
- Les deux équipes marquent : pas de cotes historiques gratuites → probas évaluées (log loss), mais aucun pari simulé.
- Cote « française » simulée = 1 / (p_pinnacle_sans_marge × (1 + marge)), marge = `config.backtest.fr_margin` (0,065).
- Test complémentaire avec les cotes Bet365 réelles.
