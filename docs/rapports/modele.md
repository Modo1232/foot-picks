# Rapport MODÈLE — foot-picks (outil d'aide à la décision, ne place aucun pari)

Données : 1516-2425 (18 011 matchs) ; **2526 jamais chargée** (filtrée + assertion dans `tuning.load_dev_matches`).
Réglage 1617-2122, validation 2223-2425 (5 330 matchs). Réglage : `python -m footpicks.models.tuning all` ; figé : `params.yaml`.

## Modèles
- **Dixon-Coles** (`dixon_coles.py`) : un modèle par championnat (avantage domicile propre au championnat), attaque/défense,
  rho, poids exp(-xi·Δt), L2 vers 0 (promus : vers −0,15/+0,15), L-BFGS-B à gradient analytique (~20 ms/ajustement).
  Walk-forward : ré-ajusté tous les 7 jours sur les seuls matchs de date strictement antérieure (fenêtre 1 100 j, ≥ 150 matchs).
- **GBM** (`gbm.py`) : LightGBM multiclasse 1X2 + binaires O/U 2,5 et BTTS ; entrées = features + probas/λ DC walk-forward.
  Saison S : entraîné sur ≤ S-2 (arrêt précoce sur les 15 % finaux), calibré (Platt) sur S-1, prédit S.
  1re saison prédite 1718 (entraînée sur 1516, calibrée sur 1617). Hyperparamètres fixes modestes (15 feuilles, lr 0,03).
- **Mélange** (`blend.py`) : régression logistique (multinomiale 1X2, binaire O/U et BTTS) sur les logits DC, GBM et Pinnacle
  ouverture sans marge ; ajustée sur toutes les saisons < S (dès 1819). Entrée marché 1X2 et O/U : Pinnacle, sinon moyenne
  du marché sans marge, match par match (O/U Pinnacle absent avant 1920 ; Pinnacle absent de 2526 dès mi-janvier). Même
  règle que les features `mkt_` du GBM (qui portent déjà l'indicateur `mkt_fallback_avg`) ; pas d'indicateur dans le mélange
  (jamais observé en 1X2 à l'entraînement). Test auditeur (2425, Pinnacle retiré après le 15/01) : mélange 1X2 0,9615
  (0,9634 sur les 851 matchs touchés) contre moyenne du marché 0,9640 (0,9643) ; avant correctif 0,9700. BTTS : DC + GBM.
- Point d'entrée BACKTEST : `footpicks.models.predict_walk_forward(matches, seasons, config)` → colonnes `dc_/gbm_/blend_` ×
  `p_h p_d p_a p_o25 p_u25 p_btts_y p_btts_n`, indexé par `match_id` (~17 s pour 3 saisons).

## Paramètres retenus (grille sur réglage, log loss 1X2 DC, 10 855 matchs)
| Étape | Grille | Retenu |
|---|---|---|
| 1 | xi ∈ {0,001 ; 0,0015 ; 0,002 ; 0,003 ; 0,004}/jour | xi = 0,002 (0,9808 ; extrêmes 0,9820-0,9821) |
| 2 | l2 ∈ {0,3 ; 1 ; 3 ; 10} × décalage promus ∈ {0 ; 0,15 ; 0,3} | l2 = 3, décalage 0,15 → **0,9796** |
| — | w_xg ∈ {0 ; 0,25 ; 0,5 ; 0,75 ; 1} | **non testé** : xG absents de la base (Understat hors service) → w_xg = 0 |

l2 = 10 meilleur en O/U et BTTS (0,6791/0,6866) mais pas en 1X2 (critère). Les features xG sont toutes NaN : ce n'est **pas** la preuve que l'xG n'apporte rien, seulement qu'il n'a pas pu être testé.
## Commun vs par championnat (validation, log loss)
| Variante | GBM 1X2 / O/U / BTTS | Mélange 1X2 / O/U / BTTS |
|---|---|---|
| GBM commun + mélange commun (**retenu**) | 0,9685 / 0,6696 / 0,6830 | **0,9647 / 0,6683 / 0,6829** |
| GBM par championnat + mélange commun | 0,9839 / 0,6781 / 0,6858 | 0,9649 / 0,6680 / 0,6832 |
| GBM commun + mélange par championnat | 0,9685 / 0,6696 / 0,6830 | 0,9662 / 0,6696 / 0,6845 |
Commun (avec code championnat) nettement meilleur pour le GBM ; mélange : quasi égalité → commun.

## Validation 2223-2425 (configuration finale, même échantillon pour tous)
| Modèle | 1X2 LL | 1X2 Brier | O/U LL | O/U Brier | BTTS LL | BTTS Brier |
|---|---|---|---|---|---|---|
| Dixon-Coles | 0,9852 | 0,5873 | 0,6768 | 0,4837 | 0,6867 | 0,4935 |
| GBM | 0,9687 | 0,5758 | 0,6701 | 0,4773 | 0,6822 | 0,4891 |
| Mélange | **0,9646** | 0,5735 | 0,6681 | 0,4754 | 0,6821 | 0,4891 |
| Pinnacle ouverture | 0,9655 | 0,5740 | 0,6691 | 0,4764 | – | – |
| Pinnacle clôture | **0,9628** | 0,5723 | **0,6667** | 0,4741 | – | – |

Écarts par rapport à Pinnacle ouverture (×1000, ± erreur type bootstrap par journée) — 1X2 : mélange −0,9 ± 0,5,
GBM +3,2 ± 1,4, DC +19,7 ± 2,1 ; O/U : mélange −0,1 ± 0,3. Par rapport à la clôture : mélange +1,8 ± 1,1 (1X2), +2,3 ± 0,9 (O/U).
**Honnêtement : DC seul et GBM seul sont moins bons que Pinnacle ouverture. Le mélange n'égale Pinnacle ouverture
que parce qu'il l'utilise en entrée ; son avantage (≈ 0,001 en 1X2, < 2 erreurs types, nul en O/U) n'est pas robuste.
Pinnacle clôture reste meilleur que tous nos modèles.** Aucune valeur durable attendue contre Pinnacle ;
seul intérêt possible : face à des bookmakers plus marginés (BACKTEST).
## Par championnat (validation, log loss 1X2 / O/U)
| Champ. | DC | GBM | Mélange | Pin. ouv. | Pin. clô. |
|---|---|---|---|---|---|
| EPL | 0,9692 / 0,6748 | 0,9523 / 0,6658 | 0,9482 / 0,6649 | 0,9484 / 0,6668 | 0,9427 / 0,6654 |
| L1 | 0,9985 / 0,6834 | 0,9864 / 0,6806 | 0,9801 / 0,6767 | 0,9801 / 0,6769 | 0,9787 / 0,6749 |
| LIGA | 0,9780 / 0,6747 | 0,9632 / 0,6680 | 0,9598 / 0,6638 | 0,9603 / 0,6653 | 0,9577 / 0,6627 |
| BUN | 1,0003 / 0,6591 | 0,9807 / 0,6536 | 0,9763 / 0,6528 | 0,9770 / 0,6536 | 0,9762 / 0,6498 |
| SA | 0,9848 / 0,6894 | 0,9655 / 0,6805 | 0,9628 / 0,6806 | 0,9657 / 0,6804 | 0,9635 / 0,6777 |

## Ablation (retrait un par un ; gain = LL sans − LL avec, ×1000, ± e.t. bootstrap par journée)
Δ3 = somme des log loss 1X2 + O/U + BTTS. Règle : groupe gardé si gain mélange Δ3 > 1 erreur type.
| Groupe | GBM Δ1X2 | GBM Δ3 | Mélange Δ1X2 | Mélange Δ3 | Gardé |
|---|---|---|---|---|---|
| ha (domicile/extérieur) | +0,22 (±0,50) | +0,30 (±1,05) | +0,05 (±0,12) | −0,06 (±0,34) | non |
| form (forme) | +0,45 (±0,49) | +0,33 (±1,06) | −0,17 (±0,18) | −0,55 (±0,36) | non |
| rest (repos, déplacement) | +0,43 (±0,52) | +0,49 (±0,91) | +0,04 (±0,13) | −0,14 (±0,30) | non |
| ctx (classement, enjeux) | −0,25 (±0,61) | −1,34 (±1,06) | −0,06 (±0,12) | −0,28 (±0,32) | non |
| promo (promus) | +0,16 (±0,49) | −0,35 (±0,96) | −0,13 (±0,12) | −0,35 (±0,28) | non |
| lg (moyennes championnat) | −0,00 (±0,51) | −0,76 (±1,02) | −0,01 (±0,13) | −0,05 (±0,40) | non |
| mkt (cotes d'ouverture) | +17,79 (±2,06) | +26,99 (±2,92) | +0,08 (±0,35) | +1,05 (±0,69) | **oui** |

**Retenus** : groupe `mkt` + probas/λ Dixon-Coles en entrée du GBM. **Rejetés** (gain dans le bruit, voire négatif) :
ha, form, rest, ctx, promo, lg — l'information qu'ils portent est déjà dans DC et dans les cotes. xG : non testé.
## Tests (tests/test_models.py)
DC retrouve des paramètres connus ; probas sommant à 1 ; modifier les matchs de date ≥ d ne change aucune prédiction du jour d
(DC seul et chaîne complète) ; calibration sur une saison strictement entre entraînement et prédiction, refus de prédire
des matchs de calibration ; repli sur la moyenne quand Pinnacle manque ; filtre 2526.
