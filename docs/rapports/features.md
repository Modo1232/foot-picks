# Rapport FEATURES

**v1.1 — horloge de l'information** : `build_features(..., mode="snapshot")` (défaut) : chaque match n'utilise que les
résultats des matchs terminés avant son `info_cutoff` (relevé des cotes d'ouverture, `footpicks/clock.py` : vendredi /
mardi 12:00 ; coup d'envoi + 2 h dès 1920, date seule avant). Groupes concernés : `ha_`, `form_`, `ctx_`, `promo_`, `lg_`
(et les a priori de `ha_`/`promo_`) ; `rest_` lit le calendrier par date (aucun résultat) ; `mkt_` = cotes du match lui-même.
`mode="date"` reproduit la v1 bit à bit. Tests : `tests/test_info_clock.py` (dimanche aveugle au samedi).

API : `footpicks.features.build_features(matches, groups=None, include_late=False)` -> DataFrame indexé
par `match_id`, float uniquement. `FEATURE_GROUPS` (7 groupes, 111 colonnes) pour l'ablation ;
`LATE_FEATURE_GROUPS` = `mktmove` (jamais inclus par défaut). Devig : `footpicks.markets`
(`devig` proportionnel / `power` / `shin`, `implied_margin`, `double_chance_probs|odds`, `fair_odds`).

## Groupes (préfixe = groupe ; `home`/`away` = équipe à domicile / à l'extérieur)
| groupe | col. | contenu |
|---|---|---|
| `ha_` | 18 | att/déf buts et xG sur les 19 derniers matchs au même lieu (dom. pour l'équipe à dom., ext. pour l'autre), rétrécis vers la moyenne du championnat ; avantage du terrain propre (écart DB dom − ext) ; `lambda_*` = att × déf adverse / moyenne ; `n` |
| `form_` | 30 | buts, xG pour/contre et points : moyennes 5 et 10 derniers matchs + moyenne exponentielle temporelle |
| `rest_` | 6 | jours de repos (plafond 30), différence, « 3e match en 8 jours », distance entre stades (km) |
| `ctx_` | 30 | points, pts/match, rang, DB, écarts au 1er / 4e / 5e / 1re place de relégation, matchs restants, courses titre / Europe (5e) / maintien, « rien à jouer », différences de rang/points, derby, avancement de saison |
| `promo_` | 13 | promu (0/1, NaN 1re saison), forces saison en cours rétrécies vers la moyenne historique des promus |
| `lg_` | 7 | buts/match, taux de nuls, % victoires dom., avantage dom. (buts), % +2,5, % BTTS, xG/match, sur 365 j passés |
| `mkt_` | 7 | probas sans marge Pinnacle OUVERTURE 1X2 et +2,5, marges ; repli moyenne marché (`mkt_fallback_avg`) |
| `mktmove_` | 4 | proba clôture − ouverture. **Uniquement pour un scénario de relevé tardif** (`include_late=True`) |

## Paramètres
- Rétrécissement `(somme + k·prior)/(n + k)`, poids n/(n+k) : k = 12 (buts), 5 (xG), 40 (avantage du
  terrain propre, très bruité ; n effectif = moyenne harmonique dom/ext). k ≈ variance intra-équipe
  par match / variance inter-équipes (Poisson λ≈1,4 vs σ inter ≈ 0,35).
- Forme : demi-vie 60 jours (paramètre `form_half_life_days`), fenêtres 5 et 10 matchs.
- Championnat : fenêtre 365 j, minimum 20 matchs. Enjeu : actif à ≤ 10 matchs restants, « en course »
  si écart à la frontière ≤ 1 pt × matchs restants. Nombre de clubs : table statique (BUN 18, L1 18 dès 2324).
- Promus : prior = moyenne/match des promus du même championnat sur les saisons antérieures (repli
  tous championnats, puis moyenne du championnat). Disponible à partir de 1718.

## Non construit (et pourquoi)
- Coupes d'Europe / nationales : absentes des données -> repos et « 3 en 8 » ne voient que le championnat
  (fatigue des clubs européens sous-estimée).
- Changement d'entraîneur : aucune source gratuite fiable dans ces données -> non inventé.
- Blessures, suspensions, compositions probables : v2.
- Stades : coordonnées à l'échelle de la ville (`features/stadiums.csv`, 167 clubs, tous ceux de la base).
  Derbys : liste statique `context.DERBIES` (59 paires, toutes présentes dans la base).

## Anti-fuite (tests/test_features_no_leak.py, 41 tests verts avec test_markets.py)
Toutes les stats passent par un état agrégé à la dernière DATE strictement antérieure (`merge_asof`
sans égalité) ; cumuls exclusifs par décalage (pas « cumul − courant », qui laissait fuiter un arrondi
flottant : bug détecté par le test de perturbation puis corrigé).
- Perturbation (5 dates D, début/milieu/fin de saison) : buts, MT, tirs, corners, cartons, xG, toutes
  les cotes de clôture tirés au hasard à partir de D -> features des matchs ≤ D (jour D inclus)
  **strictement identiques** (égalité binaire) ; et elles changent bien après D (contrôle de sensibilité).
- Résultats inconnus à partir de D (NaN) : identique. Cotes d'ouverture des autres matchs > D : identique.
- Isolation intra-journée : résultats des autres matchs du jour D modifiés -> identique.
- Troncature : `build_features(m[date < D])` == `build_features(m)` (5 dates), égalité binaire.
- Mêmes tests de perturbation/troncature sur la vraie base (2 dates) : verts.
- Unitaires à la main : repos / 3-en-8, distance, classement et départages, courses d'enjeu,
  rétrécissement, fenêtres et moyenne exponentielle, fenêtre championnat, promus, devig.

## Vraie base (data/footpicks.sqlite, 20 311 matchs 1516-2627)
- Temps `build_features` : **1,7 à 2,4 s** (objectif < 2 min).
- Taux de NaN par groupe (hors 1516) : ha 44 %, form 40 %, promo 31 %, lg 14 % — **entièrement dus aux
  xG encore absents de la base** (0 % / 0,2 % / 0 % / 0 % sur les colonnes hors xG) ; rest 0,2 %
  (1er match de chaque club), ctx 0,4 % (écarts au 5e / à la relégation tant que tous les clubs n'ont pas
  joué), mkt 0 % (7 % via repli moyenne marché : Pinnacle ouverture absent pour ~50 % de 2526 et 2627),
  mktmove 15 %. À relancer quand l'agent DONNÉES aura fusionné Understat.
