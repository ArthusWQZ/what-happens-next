# Résultats — expérience 2×2 (attention × tête de pooling)

Plan factoriel 2×2, fine-tuning VideoMAE ViT-B (track Closed World), backbone v1
(pré-entraîné en attention plate, masque 0,75, 400 époques, clips d'entraînement
seuls). Recette G1 (bf16), 3 graines par cellule.

| Cellule | Attention | Tête | Config |
|---|---|---|---|
| A | plain | mean pool | `exp2x2_A` |
| B | divided space-time (DST) | mean pool | `exp2x2_B` |
| C | plain | Perceiver (8 requêtes) | `exp2x2_C` |
| D | DST | Perceiver (8 requêtes) | `exp2x2_D` |

Tous les runs s'entraînent sur `train` et se valident sur le dossier officiel
`val`, jamais vu par le backbone v1 pendant le pré-entraînement : mesure propre
de ce point de vue. Biais restant : le checkpoint retenu (modèle SWA) est
sélectionné sur ce même `val`, donc « Best validation accuracy » est
légèrement optimiste — biais identique pour les 12 runs, sans effet sur les
comparaisons entre cellules. `dataset.seed` fixe la graine globale
(initialisation des couches neuves, ordre des données, augmentations).

**Point important pour l'interprétation** : le backbone v1 a été pré-entraîné
en attention **plate**. Au fine-tuning, les cellules B et D (DST) partent donc
avec des couches d'attention temporelle entièrement neuves, alors que A et C
réutilisent des poids pré-entraînés pour l'attention. L'effet « attention »
mesuré ici n'est donc pas un effet pur du mécanisme DST, mais l'effet combiné
« DST + poids d'attention non pré-entraînés » face à « plain + poids
pré-entraînés ». La conclusion ne se généralise pas à un backbone qui serait
pré-entraîné en DST.

## 1. Les 12 runs

Précision top-1 sur `val`, en proportion (0–1). « Époque 100 » = dernière
époque avant SWA. « Best ckpt » = meilleure époque isolée avant moyennage SWA.
« SWA » = modèle final retenu (= single-view sans TTA, recalculé par
`ensemble.py --no-tta`, légère différence d'arrondi avec le chiffre affiché en
fin d'entraînement). « TTA » = 10 vues (5-crop × flip horizontal).

| Run | Époque 100 | Best ckpt (pré-SWA) | SWA (val, sans TTA) | TTA (10 vues) |
|---|---|---|---|---|
| A_s1 | 0,4009 | 0,4391 | 0,4589 | 0,4707 |
| A_s2 | 0,4096 | 0,4427 | 0,4654 | 0,4734 |
| A_s3 | 0,4086 | 0,4436 | 0,4661 | 0,4731 |
| B_s1 | 0,3754 | 0,4067 | 0,4212 | 0,4271 |
| B_s2 | 0,3726 | 0,4144 | 0,4297 | 0,4353 |
| B_s3 | 0,3702 | 0,4096 | 0,4252 | 0,4320 |
| C_s1 | 0,4018 | 0,4466 | 0,4712 | 0,4772 |
| C_s2 | 0,3979 | 0,4519 | 0,4704 | 0,4790 |
| C_s3 | 0,4144 | 0,4511 | 0,4793 | 0,4827 |
| D_s1 | 0,3656 | 0,4098 | 0,4251 | 0,4323 |
| D_s2 | 0,3647 | 0,4010 | 0,4258 | 0,4301 |
| D_s3 | 0,3647 | 0,4086 | 0,4218 | 0,4314 |

Aucun run n'a divergé (pas de NaN sur les 12 journaux), accuracy train en fin
d'entraînement 0,96-0,97 pour toutes les cellules (pas de signe de sous- ou
sur-apprentissage anormal d'une cellule à l'autre).

## 2. Moyenne et étendue par cellule (val, sans TTA / avec TTA)

| Cellule | Moyenne sans TTA | Étendue sans TTA | Moyenne TTA | Étendue TTA |
|---|---|---|---|---|
| A (plain, mean) | 0,4635 | 0,4589–0,4661 (0,0072) | 0,4724 | 0,4707–0,4734 (0,0027) |
| B (DST, mean) | 0,4254 | 0,4212–0,4297 (0,0085) | 0,4315 | 0,4271–0,4353 (0,0082) |
| C (plain, Perceiver) | 0,4736 | 0,4704–0,4793 (0,0089) | 0,4796 | 0,4772–0,4827 (0,0055) |
| D (DST, Perceiver) | 0,4242 | 0,4218–0,4258 (0,0040) | 0,4313 | 0,4301–0,4323 (0,0022) |

La TTA apporte systématiquement +0,6 à +1,3 point, sans changer le classement
entre cellules.

## 3. Effets principaux et interaction (sur les moyennes TTA)

- **Effet attention** (DST − plain, moyenné sur les deux têtes) :
  (B+D)/2 − (A+C)/2 = 0,4314 − 0,4760 = **−0,0446** (−4,5 points). DST fait
  nettement moins bien que plain, et dans les deux sens (mean pool et
  Perceiver). C'est le seul effet dont l'ampleur dépasse largement le bruit
  entre graines (étendue max intra-cellule : 0,0082).
- **Effet tête** (Perceiver − mean pool, moyenné sur les deux attentions) :
  (C+D)/2 − (A+B)/2 = 0,4556 − 0,4520 = **+0,0035** (+0,35 point). Dans le
  bruit entre graines (étendues de 0,0022 à 0,0082) : pas d'effet net
  détectable avec 3 graines.
- **Interaction** (D−C) − (B−A) = (0,4313−0,4796) − (0,4315−0,4724)
  = −0,0483 − (−0,0409) = **−0,0074** (−0,74 point). Du même ordre que le bruit
  entre graines (étendue B : 0,0082) : pas d'interaction claire.

Avec les moyennes sans TTA, les mêmes conclusions tiennent (effet attention
−4,1 points, effet tête +0,08 point, interaction −0,07 point).

## 4. Benchmark débit/mémoire (plain vs DST, `bench_attention.py`, 1 RTX 3090)

| Attention | Frames | Tokens | Batch | Mode | Débit (clips/s) | Mémoire crête (Go) |
|---|---|---|---|---|---|---|
| plain | 4 | 392 | 32 | train | 121,02 | 5,60 |
| plain | 4 | 392 | 32 | inference | 362,31 | 0,89 |
| DST | 4 | 392 | 32 | train | 88,97 | 7,46 |
| DST | 4 | 392 | 32 | inference | 273,91 | 0,89 |
| plain | 16 | 1 568 | 8 | train | 26,60 | 5,64 |
| plain | 16 | 1 568 | 8 | inference | 80,28 | 0,89 |
| DST | 16 | 1 568 | 8 | train | 27,89 | 5,71 |
| DST | 16 | 1 568 | 8 | inference | 82,52 | 0,89 |

À 392 tokens (4 images), DST est nettement plus lente à l'entraînement (−26 %
de débit) et plus gourmande en mémoire (+33 %) que plain. À 1 568 tokens
(16 images), l'écart disparaît (débits quasi identiques, mémoire quasi
identique) : l'avantage théorique de DST (complexité sous-quadratique en
nombre de tokens face à l'attention plate quadratique) ne se manifeste qu'à
grande longueur de séquence, pas à 4 images. Nos 12 runs du 2×2 utilisent
4 images (392 tokens) : à cette taille, DST n'a ni avantage de vitesse ni
avantage de mémoire, et en plus une moins bonne précision val sur ce backbone.

## 5. Conclusion

Sur ce backbone (pré-entraîné en attention plate) et à cette longueur de
séquence (4 images) :

- **Le type d'attention compte, la tête de pooling non.** Passer de plain à
  DST coûte ~4,5 points de précision val, un écart net devant le bruit entre
  graines (max 0,8 point). Passer de mean pool à Perceiver ne change rien de
  façon détectable (+0,35 point, dans le bruit). Il n'y a pas d'interaction
  claire entre les deux facteurs.
- **Honnêteté sur la portée** : cet effet attention n'isole pas le mécanisme
  DST en lui-même — il mesure surtout le coût de repartir sans poids
  d'attention temporelle pré-entraînés (cf. encadré en tête de document). Un
  backbone pré-entraîné en DST pourrait inverser ce résultat.
- **Le Perceiver n'apporte rien ici mais ne coûte rien non plus** côté
  précision ; le benchmark ne teste pas le coût mémoire/débit de la tête
  (non mesuré séparément de l'attention dans `bench_attention.py`).
- Comparé aux runs de mai (même recette G1, convention de ce projet) : les
  précisions val obtenues ici (0,42–0,48 TTA) sont cohérentes avec cette
  échelle, sans régression.

## Hors 2×2 : run C_v3_s1 (backbone v3, leaderboard Kaggle)

`C_v3_s1` : cellule C (plain + Perceiver), recette G1 identique, graine 1, mais
backbone **v3** (800 époques, masquage 75 %, images train+val+test). **Non
inclus** dans les moyennes, effets principaux ni interaction ci-dessus — v3 a
vu les vidéos de `val` et de `test` sans étiquettes pendant le
pré-entraînement, donc sa précision `val` n'est pas comparable à celle des
runs v1 (avantage déloyal). Seul le score Kaggle (idéalement privé) est
comparable à titre informatif.

- Précision val (indicative, biaisée par la fuite de pré-entraînement v3) :
  SWA sans TTA 0,4962, dernière époque 0,4302, meilleur checkpoint isolé avant
  SWA 0,4755.
- Pour comparaison, le meilleur run v1 de la cellule C est **C_s3**
  (SWA 0,4793 sans TTA, 0,4827 avec TTA — meilleur score sans TTA parmi
  C_s1/C_s2/C_s3).

Soumissions Kaggle (TTA 10 vues, générées avec `create_submission.py`, copiées
sur gaia dans `closed_world/submissions/`, ignorées par git) :

- `closed_world/submissions/exp2x2_C_v3_s1_tta.csv` (backbone v3)
- `closed_world/submissions/exp2x2_C_s3_tta.csv` (meilleur run v1 de la
  cellule C)

À déposer sur le leaderboard Kaggle par le développeur (accès personnel).

## Journaux

Journaux d'entraînement des 12 runs + C_v3_s1, journaux d'évaluation finale
(`final_eval_AB.log`, `final_eval_CD.log`, `final_bench.log`,
`final_submit.log`) et `bench_attention.csv` copiés dans
`closed_world/logs/exp2x2/` (non suivi par git, cf. `.gitignore`).
