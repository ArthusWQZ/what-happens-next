# ETAT — expérience 2×2 : type d'attention × tête de pooling

Ce fichier est le point d'entrée de toute session (humaine ou agent) sur l'expérience.
Le développeur (Arthus) est absent jusqu'au ~4 décembre 2026 au soir : l'expérience
tourne en autonomie. Heures ci-dessous en heure de Paris (gaia est en UTC).

## Objectif

Isoler l'effet du type d'attention et de la tête de pooling dans le fine-tuning VideoMAE
ViT-B (track Closed World), par un plan factoriel 2×2 :

| Cellule | Attention | Tête | Config |
|---|---|---|---|
| A | plain | mean pool | `exp2x2_A` |
| B | divided space-time (DST) | mean pool | `exp2x2_B` |
| C | plain | Perceiver (8 requêtes) | `exp2x2_C` |
| D | DST | Perceiver (8 requêtes) | `exp2x2_D` |

- **Backbone :** v1 re-pré-entraîné (masque 0,75, 400 époques, clips d'entraînement seuls,
  config `vit_b_pretrain`). L'original était perdu.
- **Recette G1** (celle de `video_mae_b_finetune_v2`) : AdamW lr 5e-4, wd 0,05, batch 64,
  100 époques, warm-up 10, cosine, clip 1,0, LLRD 0,75, DropPath 0,1, attention dropout 0,1,
  label smoothing 0,1, CE pondérée (027 à 0), RRC 0,7–1,0 + colour jitter + flip label-aware,
  pas de perte auxiliaire, aucun bloc gelé, SWA sur les derniers 25 % à lr 1e-4.
  Seul écart : **bf16** au lieu de fp16 (`training.amp_dtype: bfloat16`), car l'ancien run G1
  avait fini en NaN.
- **3 graines par cellule** (`dataset.seed` = 1, 2, 3) → 12 runs. Rapporter moyenne et étendue
  par cellule, effets principaux et interaction (D−C)−(B−A).
- **Mesure secondaire :** débit et mémoire plain vs DST à 392 et 1 568 tokens
  (`closed_world/src/bench_attention.py`).

## Décisions (et pourquoi)

- Pré-entraînement sur **un seul GPU** : le DDP multi-machines n'accélérait rien (réseau 1 Gb/s,
  la synchronisation des gradients domine ; logs de mai : 4 machines ViT-S ≈ 1 machine ViT-B).
- **Uniquement les RTX 3090** (machines à noms de poissons), demande du développeur.
- **6 machines au maximum en même temps** (demande du développeur pour la journée) : deux passes
  de 6 runs. File globale dans l'ordre de `jobs.tsv` (colonne hôte = machine préférée).
- **Pool de machines** (`closed_world/scripts/exp2x2/hosts.txt`) : les 6 principales (anchois,
  brochet, carrelet, mulet, piranha, truite), puis des machines de rab (lieu, raie, barbeau,
  silure, gardon), toutes avec venv + données dans `/Data/arthus.wauquiez`. Un job part sur sa
  machine préférée si elle est libre, sinon sur la première machine libre du pool (libre =
  venv + données présents, aucun job à nous, GPU à ≤ 20 % et < 2 Go). La machine réelle d'un job
  est dans `~/.local/state/exp2x2/host_<job>`.
- **Plages horaires autorisées (règle du labo, impérative)** : en semaine de 18h à 8h (heure de
  Paris), le week-end toute la journée. L'orchestrateur arrête tous nos jobs à partir de 7h45 en
  semaine (statut `suspended`, fichier `resume_<job>`) et les reprend à 18h sur la même machine avec
  `training.resume=true`. Aucun nouveau job après 7h en semaine. Les administrateurs tuent les jobs
  hors plage : un arrêt dans ces heures-là n'est pas un incident. Ne **jamais** lancer ni relancer
  quoi que ce soit à la main en semaine entre 7h35 et 18h.
- Arrêts silencieux observés aussi en pleine nuit (0h38 et 6h40 le 3 déc.) : cause inconnue,
  reprise automatique ; `MAX_RESTARTS` = 12.
- Si un job attend une machine depuis 40 min alors que moins de 6 runs tournent : agent
  (incident `nohost_*`) chargé de trouver d'autres 3090 libres.
- Checkpoints finaux sur NFS (`closed_world/checkpoints/`, quota 30 Go, ~18 Go déjà pris par
  l'ancien projet) ; états de reprise (gros) sur le disque local `/Data/arthus.wauquiez/resume`.
- Les GPU du labo ont une limite de puissance qui varie (130 W vu à 18h le 2/12 juste après un
  redémarrage, 200 W ensuite). À 200 W : 2,3 min/époque de pré-entraînement, comme en mai.

## Planning prévu

| Étape | Machines | Début | Fin prévue |
|---|---|---|---|
| Pré-entraînement v1 | anchois | 2/12 ~18h25 | 3/12 ~10h–12h |
| Passe 1 : A_s1 B_s1 C_s1 D_s1 C_s2 D_s2 | 6 | dès la fin du pré-entraînement | +8 à 12 h |
| Passe 2 : A_s2 B_s2 A_s3 B_s3 C_s3 D_s3 | 6 (mêmes machines) | au fil de l'eau | 4/12 ~matin |
| Analyse finale + benchmark + rapport | 1 | à la fin | +1 h |

## Infrastructure

**Labo** (SSH `arthus.wauquiez@<machine>.polytechnique.fr`, clé de gaia déjà en place) :
- Dépôt sur NFS : `~/Documents/Modal/what-happens-next` (partagé par toutes les machines).
  L'ancien projet `~/Documents/Modal/Challenge/CSC_43M04_EP_Challenge` : **ne rien y supprimer**.
- Par machine, sur `/Data/arthus.wauquiez/` : `data/` (train/val/test, 3 Go), `venv/` (Python 3.12,
  torch 2.11 cu128 ; Python 3.14 casse Hydra), `resume/`.
  Machines préparées : anchois, brochet, carrelet, mulet, piranha, truite (+ gardon).
  Préparer une autre machine : depuis une machine préparée,
  `rsync -a /Data/arthus.wauquiez/data /Data/arthus.wauquiez/venv <machine>.polytechnique.fr:/Data/arthus.wauquiez/`.
- Un job = une session tmux du nom du job, lancée via
  `closed_world/scripts/exp2x2/run_job.sh NOM SCRIPT overrides...`.
  Journal : `closed_world/logs/exp2x2/NOM.log` ; code de sortie : `NOM.exit` (écrit à la fin).
- Les machines redémarrent souvent (mises à jour du noyau, presque chaque jour vers 18h) :
  un run coupé se reprend avec `training.resume=true` (fait automatiquement par l'orchestrateur).
- Le code du labo est une copie : après une modification sur gaia, la pousser avec
  `rsync -a closed_world/src/ arthus.wauquiez@anchois.polytechnique.fr:Documents/Modal/what-happens-next/closed_world/src/`
  (idem `scripts/`). Ne pas modifier un fichier utilisé par un run en cours sans raison.

**gaia** (ce serveur, toujours allumé) :
- `closed_world/scripts/exp2x2/orchestrate.sh` toutes les 10 min (timer systemd utilisateur
  `exp2x2.timer`) : lance les jobs, relance après redémarrage, détecte les pannes, notifie.
  Ne consomme aucun jeton. Pause : `touch ~/.local/state/exp2x2/paused`.
- `jobs.tsv` : la table des jobs (nom, passe, machine, commande). Pour déplacer un job sur une
  autre machine, changer sa colonne machine.
- État : `~/.local/state/exp2x2/` — `status_<job>` (pending/running/done/failed),
  `restarts_<job>`, `escalated_<clé>` (une alerte n'est envoyée qu'une fois par clé),
  `summary.txt` (dernière ligne de chaque journal), `orchestrate.log`, `incidents.txt`, `agent.log`.
- `claude_agent.sh incident|check|final` : lance une session Claude neuve (sans contexte) qui lit
  ce fichier. `check` toutes les 4 h (timer `exp2x2-check.timer`).
- Notifications téléphone : `closed_world/scripts/exp2x2/notify.sh "message"` (ntfy.sh).

## Run supplémentaire : C sur backbone v3 (demandé le 2026-12-05)

- `C_v3_s1` : cellule C (attention plate + Perceiver 8 q), recette G1 identique, graine 1, mais backbone
  **v3** de mai (800 époques, masquage 75 %, images train+val+test). Config `exp2x2_C_v3.yaml` ;
  le checkpoint v3 est un lien symbolique vers `~/Documents/Modal/Challenge/CSC_43M04_EP_Challenge/checkpoints/`
  (ne pas supprimer ce fichier). Tourne sur baudroie, ajoutée au pool ; `MAX_PARALLEL` porté à 7.
- **Hors du 2×2** : ne pas l'inclure dans les moyennes, effets principaux ni interaction.
- But : score sur le **leaderboard Kaggle** (le développeur y a encore accès). v3 a vu les vidéos de
  `val` et de `test` sans étiquettes : sa précision sur `val` n'est pas comparable proprement à celle
  des runs v1 ; seul le score Kaggle (privé de préférence) l'est.

## Règles pour l'agent

1. Uniquement des RTX 3090 (noms de poissons), jamais plus de 6 runs à la fois (`MAX_PARALLEL`). Ne pas toucher
   aux processus des autres utilisateurs ; éviter une machine dont le GPU est déjà occupé.
2. Ne pas changer la recette ou le protocole. Si une correction est indispensable (OOM, NaN,
   bug), la plus petite possible, appliquée à toutes les cellules concernées, et notée ici.
3. Notifier le développeur seulement pour ce qui compte : problème non résolu, décision
   nécessaire, fin d'étape. Messages courts, en français.
4. Git : travailler sur la branche `exp2x2` ; commits en français, sans mention de Claude
   (pas de ligne Co-Authored-By). Ne jamais pousser sur `main`.
5. Ne rien supprimer hors des fichiers de l'expérience. Surveiller le quota NFS (`quota -s`).
6. Toujours consigner ce qui a été fait dans le journal ci-dessous (une ligne datée).

7. Tout lancement, relance, déplacement ou arrêt de job fait à la main par un agent doit être
   signalé au développeur en priorité basse, comme le fait l'orchestrateur :
   `closed_world/scripts/exp2x2/notify.sh --low "🔄 D_s1 relancé sur carrelet (époque 26), barbeau en panne GPU"`
   (émojis : 🚀 démarrage, 🔄 reprise, ⏸️ arrêt, ⚠️ arrêt imprévu, ✅ fin, ❌ plantage).

## Ce que chaque mode attend

- **incident** : diagnostiquer le problème indiqué (journal du job, `nvidia-smi`, `uptime`,
  état dans `~/.local/state/exp2x2/`), le corriger (relancer, reprendre, déplacer le job), puis
  remettre l'état cohérent (`status_<job>` à `running` si relancé ; supprimer le fichier
  `escalated_<clé>` une fois résolu pour réarmer l'alerte). Notifier le résultat en une ligne.
  - `nohost_*` (pas assez de machines libres) : sonder les machines à noms de poissons (RTX 3090
    seulement, vérifier `nvidia-smi`) pour trouver des GPU inoccupés avec ≥ 15 Go libres sur
    `/Data`. Y copier venv et données depuis une machine installée :
    `rsync -a arthus.wauquiez@brochet.polytechnique.fr:/Data/arthus.wauquiez/{venv,data} /Data/arthus.wauquiez/`
    (lancé sur la machine cible ; le chemin du venv doit rester identique). Vérifier
    `venv/bin/python -c "import torch, hydra"`, puis ajouter la machine à la fin de `hosts.txt` :
    l'orchestrateur lancera lui-même les jobs en attente. Ne pas lancer les jobs à la main. Si
    aucune machine n'est libre, ne rien faire de plus que noter dans le journal (l'orchestrateur
    réessaie, une alerte au plus toutes les 4 h).
  - Un état de reprise de fine-tune est local à sa machine (`/Data/arthus.wauquiez/resume`, ~1,5 Go ;
    pas de place sur le NFS : quota). Un job suspendu dont la machine est occupée à 18h reprend sur
    une autre machine libre : l'orchestrateur copie d'abord l'état de reprise de machine à machine
    (~15 s). Si l'ancienne machine est éteinte, le job attend (alerte `nohost` au bout de 40 min).
- **check** : vérifier `summary.txt` et la cohérence des courbes (val acc qui monte, pas de NaN,
  vitesse normale : ~2,3 min/époque pré-entraînement, ~5–7 min/époque fine-tune), que le timer
  tourne (`systemctl --user list-timers`). Agir seulement si quelque chose cloche. Pas de
  notification si tout va bien ; une ligne dans le journal suffit.
- **final** :
  1. Pour chaque run : précision top-1 val single-view (dernière ligne `Done. Best validation
     accuracy`) et 10-view TTA (`python ensemble.py --tta --checkpoints ../checkpoints/exp2x2_X_sN.pt`
     sur une machine du labo, `SSV2_DATA_ROOT=/Data/arthus.wauquiez/data`).
  2. Benchmark : `python bench_attention.py --out ../logs/exp2x2/bench_attention.csv` sur une
     3090 inoccupée.
  3. `RESULTATS.md` (en français) à la racine : tableau des 12 runs, moyenne et étendue par
     cellule, effets principaux de l'attention et de la tête, interaction (D−C)−(B−A), avec et
     sans TTA, comparaison au bruit entre graines, benchmark, conclusion honnête (si les écarts
     sont dans le bruit, le dire). Copier les journaux utiles dans `closed_world/logs/exp2x2/`.
  3 bis. Préciser dans `RESULTATS.md` : les configs exp2x2 ont `use_external_val: true`. Les runs
     s'entraînent sur tout le dossier `train` et se valident sur le dossier officiel `val`, jamais vu
     par le backbone v1 (pré-entraîné sur `train` seulement) : mesure propre de ce point de vue.
     Biais restant : le checkpoint retenu est la meilleure époque sur ce même `val` (sélection), donc
     « Best validation accuracy » est légèrement optimiste ; le même biais touche toutes les cellules
     et les runs de mai. Si possible, donner aussi la précision de la dernière époque et du modèle SWA.
     `dataset.seed` fixe la graine globale (initialisation des couches neuves, ordre des données,
     augmentations). Conclusion valable pour un backbone pré-entraîné en attention plate (couches
     temporelles neuves au fine-tuning).
  3 ter. Soumissions Kaggle (sur une machine du labo, `SSV2_DATA_ROOT=/Data/arthus.wauquiez/data`,
     depuis `closed_world/src`) pour `C_v3_s1` et pour le meilleur run v1 de la cellule C :
     `python create_submission.py experiment=exp2x2_C_v3 training.checkpoint_path=../checkpoints/exp2x2_C_v3_s1.pt dataset.submission_output=../submissions/exp2x2_C_v3_s1_tta.csv`
     (TTA activée par la config). Copier les CSV sur gaia dans `~/workspace/what-happens-next/closed_world/submissions/`
     (ignoré par git), donner leur chemin dans `RESULTATS.md` et dans la notification finale, avec la
     précision `val` de `C_v3_s1` à titre indicatif (section séparée « Hors 2×2 »).
  4. Commit sur la branche `exp2x2`, push, PR vers `main` (le développeur la fusionnera).
  5. Publier le rapport comme artefact claude.ai (privé) si les outils artefacts sont disponibles.
  6. Notifier : résultat principal en une phrase + où lire le rapport (PR, artefact).
  7. `touch ~/.local/state/exp2x2/final_done` et désactiver les timers
     (`systemctl --user disable --now exp2x2.timer exp2x2-check.timer`).

## Journal

- 2026-12-02 ~18h : environnement et données installés sur 7 machines ; pré-entraînement lancé
  sur gardon puis déplacé sur anchois (GPU de gardon partagé avec un autre utilisateur).
  Corrections du dépôt : `configs/data/default.yaml` manquait (exclu par le `.gitignore`),
  option `training.amp_dtype`, option `training.resume_dir`, configs `exp2x2_*`, scripts d'orchestration.
- 2026-12-02 18h36 (check) : `exp2x2.timer` et `exp2x2-check.timer` étaient chargés mais **désactivés**
  (`systemctl --user list-timers` les omettait) — l'orchestrateur ne tournait pas en automatique
  depuis la mise en place. Activés (`enable --now`) ; lingering déjà actif (`loginctl` : `Linger=yes`),
  donc les timers survivent à la fin de cette session. Vérifié : `exp2x2.service` s'est exécuté
  immédiatement (exit 0), prochain passage du check à 21h17 UTC.
  Pré-entraînement sain : époque 4/400, loss 0,9954→0,5628 en décroissance, pas de NaN, GPU anchois
  à 199/200 W et 100 % d'utilisation — vitesse conforme (~2,5 min/époque).
  Repéré un trou de sécurité dans `orchestrate.sh` : `launch()` ne vérifiait jamais si le GPU de la
  machine cible était déjà occupé par un autre utilisateur avant de lancer un job, contrairement à
  la règle 1. Au moment du contrôle, brochet/carrelet/piranha/truite (assignées à B_s1/C_s1/C_s2/D_s2)
  étaient occupées par des jobs d'autres utilisateurs du labo (nicholas.dreesen-bonet, pablo.bertaud-velten,
  anas...) ; sans risque immédiat (pré-entraînement encore pour ~10-12 h) mais risque réel au moment
  du lancement de la passe 1. Correction minimale appliquée : `launch()` vérifie `nvidia-smi
  utilization.gpu` avant de lancer, reporte le job (reste `pending`, retenté au cycle suivant) si
  le GPU est occupé, et escalade après 40 min de blocage une fois le job prêt à démarrer. Pas de
  changement à la recette ni aux configs. Testé : script syntaxiquement valide, exécuté une fois
  manuellement sans erreur (exit 0), aucun effet sur `pretrain_v1` ni sur les jobs en attente.
  Relevé aussi un job de fumée résiduel d'Arthus sur brochet (`exp2x2_D`, 2 époques, checkpoint
  `/Data/arthus.wauquiez/smoke/`) : sans danger, hors `jobs.tsv`, se termine de lui-même en quelques
  minutes, bien avant que brochet ne soit nécessaire ; non touché.
  Quota NFS : 20,4/30,7 Go — marge confortable. Rien à notifier (pas de problème non résolu).
- 2026-12-02 18:23 UTC : pool de machines (hosts.txt, 6 principales + 5 de rab), file globale limitée à 6 runs, alerte nohost si moins de 6 machines libres.
- 2026-12-02 21:17 UTC (check) : pré-entraînement sain, époque 71/400, loss 0,2743 en décroissance
  régulière (pas de plateau anormal, pas de NaN), GPU anchois 100 % / 199,95 W. `exp2x2.timer`
  tourne toutes les ~11 min depuis 18h36, exit 0 à chaque passage (vérifié via `journalctl`).
  Quota NFS stable : 20,4/30 Go.
  Point d'attention (pas d'action pour l'instant, pré-entraînement a encore ~10-12 h) : sur les
  11 machines du pool, seule barbeau est libre ; les 5 principales restantes (brochet, carrelet,
  mulet à >80 % d'utilisation par d'autres utilisateurs du labo ; piranha 79 %, truite 74 %,
  au-dessus du seuil de 20 % malgré une mémoire faible) et 4 des 5 machines de rab (lieu, raie,
  silure, gardon) sont occupées. Si la situation persiste au lancement de la passe 1, l'alerte
  `nohost_*` de l'orchestrateur (après 40 min de blocage) déclenchera la procédure de sondage de
  nouvelles machines. Rien à notifier au développeur.
- 2026-12-03 01:17 UTC (check) : pré-entraînement sain, époque 143/400, loss 0,2538 en baisse
  régulière (pas de NaN), checkpoints réguliers. GPU anchois 99 % / 200 W (puissance pleine).
  `exp2x2.timer` tourne toutes les ~10 min, exit 0. Un redémarrage d'anchois a eu lieu vers 23h38
  UTC (job mort sans code de sortie) : l'orchestrateur l'a détecté et relancé automatiquement avec
  reprise depuis l'époque 112 (comportement attendu, cf. règles d'infra) ; `restarts_pretrain_v1 = 1`.
  Rythme sur les 4 dernières heures (71→143, 21h17→01h17) : ~3,3 min/époque en moyenne, un peu
  au-dessus du nominal 2,3 min/époque, probablement à cause du redémarrage (reprise + période
  à puissance réduite). À ce rythme, fin de pré-entraînement plutôt en fin d'après-midi (Paris) le
  3/12 que dans la fenêtre 10h-12h prévue — à surveiller, pas d'action pour l'instant (pas de
  panne, juste plus lent). Pool de machines : seule mulet est libre actuellement (0 %, 124 Mio) ;
  les 10 autres sont occupées par d'autres utilisateurs du labo (brochet mémoire occupée malgré
  util. faible, carrelet/piranha/lieu/silure à forte util., truite/raie/barbeau/gardon à util.
  moyenne-haute). Même situation qu'au check précédent, pas d'aggravation. Rien à notifier au
  développeur.
- 2026-12-03 06:18 UTC (check) : pré-entraînement sain, époque 218/400, loss 0,2424 en baisse
  régulière (pas de NaN), checkpoints réguliers, GPU anchois 96 % / 199,8 W. `exp2x2.timer` et
  `exp2x2-check.timer` tournent normalement. Pas de nouveau redémarrage depuis celui de 23h38 UTC
  (`restarts_pretrain_v1` toujours à 1). Rythme sur les 5 dernières heures (143→218, 01h17→06h18) :
  ~4,0 min/époque, un peu plus lent que le ~3,3 min/époque du check précédent — toujours au-dessus
  du nominal 2,3 min/époque, sans cause de panne identifiée (puissance pleine, util. quasi 100 %).
  À ce rythme, fin de pré-entraînement plus vraisemblable en soirée (Paris) le 3/12 qu'en fin
  d'après-midi — à surveiller, pas d'action (pas de panne, juste plus lent que prévu). Orchestrateur
  n'a pas encore tenté la passe 1 (aucune entrée jobs A/B/C/D dans `orchestrate.log`), cohérent avec
  la dépendance pass 0 → pass 1. Pool de machines : lieu, raie, silure libres (0 %, <1 Go) ; brochet
  et carrelet à 0 % d'utilisation mais mémoire occupée (~17,8 Go, probablement un autre utilisateur) ;
  mulet et piranha à 100 %, barbeau à 91 %, truite à 73 %, gardon à 75 % — tous au-dessus du seuil
  de 20 %. Seulement 3 machines libres sur 11, même tendance qu'aux checks précédents ; sans
  conséquence tant que le pré-entraînement n'est pas fini. Quota NFS stable (20,4/30,7 Go). Rien à
  notifier au développeur.
- 2026-12-03 06:04 UTC : deux arrêts silencieux du pré-entraînement à ~6 h d'intervalle (limite de durée des processus, probablement) ; reprises automatiques correctes (époques 112 et 223). MAX_RESTARTS 6 → 12.
- 2026-12-03 09:04 UTC : plage horaire du labo (semaine 18h–8h, week-end libre) ajoutée à l'orchestrateur ; le pré-entraînement avait été relancé 3 fois à tort après 8h, arrêté à 10h04 (époque 246), reprise à 18h.
- 2026-12-03 09:17 UTC (check) : pré-entraînement correctement **suspendu** (règle des plages
  horaires appliquée comme prévu, mardi 10h17 Paris, hors fenêtre 18h-8h) : aucune session tmux sur
  anchois, GPU à 0 %/126 MiB, `status_pretrain_v1 = suspended`, `resume_pretrain_v1` présent pour
  la reprise à 18h avec `training.resume=true`. Dernière époque atteinte : 247/400, loss 0,2388 en
  légère baisse continue (0,2380-0,2404 sur les 10 dernières époques, plateau normal en fin de
  cosine), aucun NaN dans le journal. `exp2x2.timer` et `exp2x2-check.timer` tournent normalement
  (dernier passage exit 0). Quota NFS stable (20,4/30,7 Go). Pas d'incident, pas d'escalade active
  (`incidents.txt` et `escalated_*` vides). Point mineur sans conséquence : `restarts_pretrain_v1`
  affiche 2 alors que le journal `orchestrate.log` montre 5 relances (#1 à #5) — écart sans effet
  car `resume_pretrain_v1` garantit la reprise correcte indépendamment de ce compteur ; à surveiller
  si le compteur devait un jour servir à autre chose. Rien à notifier au développeur.
- 2026-12-03 13:17 UTC (check) : pré-entraînement toujours **suspendu** comme attendu (jeudi 14h17
  Paris, en pleine fenêtre d'interdiction 7h45-18h) : GPU anchois à 0 %/140 MiB/24 W (idle), aucun
  job actif, `status_pretrain_v1 = suspended`, dernière époque 247/400 (inchangé depuis le check
  précédent, cohérent avec l'arrêt). Journal confirme reprise propre depuis l'époque 246, pas de
  NaN. `exp2x2.timer` et `exp2x2-check.timer` actifs et à l'heure (prochain passage de
  `exp2x2.timer` dans 2 min, lingering actif). Quota NFS stable (20,4/30,7 Go). Pas d'incident, pas
  d'escalade active. Rien à notifier au développeur.
- 2026-12-03 17:17 UTC (check) : pré-entraînement bien **repris** à 17h01 UTC (18h01 Paris, dans la
  fenêtre) depuis l'époque 246, comme prévu. Époque 247/400, loss 0,2349 — cohérent avec le plateau
  0,2380-0,2404 observé avant la pause, pas de NaN. GPU anchois à 100 % mais seulement 137,8 W
  (limite de puissance réduite juste après la reprise, comportement déjà documenté) : ~11 min pour
  cette époque, nettement plus lent que le nominal 2,3 min/époque. À surveiller : il reste 153
  époques et la fenêtre se referme vers 6h45 UTC demain (~13,5 h) — fin possible mais pas garantie
  cette nuit à ce rythme ; aucune action pour l'instant, juste plus lent. `exp2x2.timer` et
  `exp2x2-check.timer` tournent à l'heure. Pas d'incident, pas d'escalade active
  (`incidents.txt` et `escalated_*` vides). Pool de machines nettement plus dégagé qu'aux checks
  précédents : brochet, carrelet, mulet, piranha, lieu, raie, silure libres (0 % util., mémoire
  quasi nulle) ; seules truite (100 %) et gardon (93 %) occupées par d'autres utilisateurs, barbeau
  à 0 % util. mais mémoire occupée (19,6 Go, probablement un autre utilisateur) — bon signe pour le
  lancement de la passe 1 quand le pré-entraînement finira.
  Point relevé sans action : quota NFS à 9,7/30 Go, en forte baisse par rapport aux ~20,4 Go
  rapportés à chaque check depuis le 2/12. Vérifié : aucune suppression détectée dans l'ancien
  projet (`CSC_43M04_EP_Challenge`, 5,1 Go, aucun fichier modifié récemment hors `.git/config`) ;
  dossier `checkpoints/` intact (1,9 Go : checkpoints de pré-entraînement + `exp2x2_D.pt`, reliquat
  de fumée déjà signalé) ; `du` sur le home anchois confirme 9,8 Go au total, cohérent avec le
  chiffre de quota actuel. Les anciennes lectures à 20,4 Go étaient donc probablement erronées ou
  un artefact de cache côté serveur NFS ; aucune donnée de l'expérience n'est manquante. Pas
  d'impact, pas de risque de dépassement de quota — juste une incohérence avec le journal précédent
  à noter. Rien à notifier au développeur.
- 2026-12-03 21:17 UTC (check) : pré-entraînement sain, époque 324/400, loss 0,2307 en plateau fin de
  cosine (0,2299-0,2325 sur les 10 dernières époques, cohérent avec la fin d'entraînement), aucun
  NaN, checkpoints réguliers. GPU anchois 100 % / 199,6 W (puissance pleine, retour à la normale
  après le creux de 137,8 W observé juste après la reprise de 17h01 UTC). Rythme sur les 4 dernières
  heures (247→324, 17h17→21h17) : ~3,1 min/époque, proche du nominal 2,3 min/époque — nette
  amélioration par rapport à l'estimation pessimiste du check précédent. Il reste 76 époques ; à ce
  rythme, fin plausible vers 1h-2h UTC cette nuit (dans la fenêtre horaire autorisée). `exp2x2.timer`
  et `exp2x2-check.timer` tournent à l'heure (prochain passage de `exp2x2.timer` dans 5 min). Pas
  d'incident, pas d'escalade active (`incidents.txt` et `escalated_*` absents). Quota NFS stable
  (9,96/30,7 Go, cohérent avec le chiffre corrigé du check précédent). Pool de machines : brochet,
  piranha, lieu, silure libres (0 % util., <200 Mio) ; carrelet à 26 % (juste au-dessus du seuil de
  20 %) ; mulet (94 %), truite (88 %), raie (63 %), gardon (75 %) occupées par d'autres utilisateurs ;
  barbeau à 0 % util. mais 19,6 Go de mémoire occupée (probablement un autre utilisateur, inchangé
  depuis le check de 17h17). Seulement 4 machines clairement libres sur 10 (hors anchois) — à
  surveiller pour le lancement de la passe 1 à la fin du pré-entraînement, mais pas d'action pour
  l'instant (pretrain encore en cours). Rien à notifier au développeur.
- 2026-12-04 01:18 UTC (check) : pré-entraînement sain, époque 392/400, loss 0,2263 en plateau fin de
  cosine (0,2227-0,2263 sur les 20 dernières époques), aucun NaN, checkpoints réguliers. GPU anchois
  97 % / 199,5 W (puissance pleine). Rythme sur les ~4h depuis le check précédent (324→392,
  21h17→01h18) : ~3,5 min/époque, proche du nominal. Il reste seulement 8 époques : à ce rythme, fin
  attendue vers 01h45-02h00 UTC, donc très prochainement (prochains passages de `exp2x2.timer`
  suffiront à déclencher la passe 1 automatiquement). `exp2x2.timer` et `exp2x2-check.timer` tournent
  à l'heure, pas d'incident, pas d'escalade active. `restarts_pretrain_v1` = 3 (stable). Quota NFS
  stable (9,96/30,72 Go). Pool de machines au moment du check : seules raie, barbeau, silure libres
  (0 % util., mémoire quasi nulle) ; brochet, carrelet, mulet à 100 % d'util. par d'autres
  utilisateurs ; piranha (43 %), truite (91 %), gardon (82 %) également occupées ; lieu à 0 % util.
  mais 21 Go de mémoire occupée (probablement un autre utilisateur, même motif que brochet/barbeau
  aux checks précédents). Seulement 3 machines clairement libres sur 10 pile au moment où la passe 1
  va vouloir démarrer sur 6 machines (dont aucune des 5 principales hors anchois) — situation plus
  tendue que les checks précédents mais pas d'action pour l'instant : l'orchestrateur réessaiera job
  par job et l'alerte `nohost_*` se déclenchera après 40 min de blocage si la situation persiste,
  déclenchant la procédure de sondage de nouvelles machines. À surveiller au prochain check ou en cas
  d'alerte. Rien à notifier au développeur.
- 2026-12-04 05:17 UTC (check) : pré-entraînement **terminé** (époque 400/400, loss 0,2262) à
  01h48 UTC, passe 1 démarrée automatiquement comme prévu. Les 6 jobs A_s1/B_s1/C_s1/D_s1/C_s2/D_s2
  tournent (époques 6 à 21/100), aucun NaN dans les journaux, accuracy val en hausse pour tous
  (ex. C_s1 0,4377, A_s1 0,4295). GPU à 99-100 % d'util., 161-200 W selon la machine (carrelet et
  barbeau à puissance réduite ~162 W, sans incidence visible). Rythme ~8-11 min/époque, au-dessus
  du nominal 5-7 min/époque mais sans anomalie (6 jobs concurrents, pas de plateau ni de NaN) — à
  surveiller mais pas d'action. Incident `nohost_124746` (02h43 UTC, 5 jobs sur 6, aucune machine
  libre) **résolu seul** par l'orchestrateur : D_s2 a pu démarrer sur truite à 04h10 UTC dès qu'une
  machine du pool s'est libérée, sans qu'il ait été nécessaire d'en provisionner une nouvelle.
  Fichier `escalated_nohost_124746` supprimé pour réarmer l'alerte. Note : les hôtes réels diffèrent
  des préférences de `jobs.tsv` (A_s1→gardon, B_s1→piranha, C_s1→anchois, D_s1→barbeau, C_s2→silure,
  D_s2→truite) — comportement normal (bascule sur la première machine libre du pool). Quota NFS
  11,1/30 Go, confortable. `exp2x2.timer` et `exp2x2-check.timer` à l'heure. Point d'attention pour
  le prochain cycle : la fenêtre horaire se referme à 6h45 UTC aujourd'hui (vendredi, dans ~30 min) —
  suspension normale à prévoir très prochainement, reprise à 17h UTC ce soir, puis week-end libre
  toute la journée pour la suite de la passe 1 et la passe 2. Pas d'incident non résolu, rien à
  notifier au développeur.
- 2026-12-04 06:53 UTC : bug corrigé — les agents incident/final lancés par l'orchestrateur étaient tués par systemd à la fin du service (l'incident nohost de 02h43 n'a jamais tourné) ; lancement désormais via systemd-run. Arrêt avancé à 7h35 (le tick de 7h44 était passé juste avant 7h45, arrêt manuel à 7h52).
- 2026-12-04 09:17 UTC (check) : situation saine. Les 6 jobs de la passe 1 (A_s1, B_s1, C_s1,
  D_s1, C_s2, D_s2) sont **suspendus** depuis 06h52 UTC (règle des plages horaires, vendredi
  10h17 Paris, en pleine fenêtre d'interdiction 7h45-18h) ; dernières valeurs avant arrêt toutes
  en hausse et sans NaN (ex. A_s1 époque 32, train acc 0,9273/val acc 0,4357 ; D_s2 seulement
  époque 16, parti plus tard à cause de l'incident nohost résolu). A_s2, B_s2, A_s3, B_s3, C_s3,
  D_s3 toujours `pending` (passe 2, normal). `exp2x2.timer` et `exp2x2-check.timer` actifs à
  l'heure. Incident `nohost_124746` (02h43 UTC) confirmé résolu, aucun fichier `escalated_*`
  résiduel. Quota NFS stable (11,1/30,7 Go). Les 11 machines du pool toutes au repos (0 % util.,
  mémoire quasi nulle, 8-30 W) — cohérent avec la suspension générale, et bon signe pour la reprise
  ce soir : aucune machine occupée par un autre utilisateur du labo au moment du check. Reprise
  attendue à 17h UTC (18h Paris) sur les mêmes machines (`training.resume=true`), puis week-end
  libre toute la journée pour la suite de la passe 1 et le lancement de la passe 2. Pas d'incident,
  pas d'action nécessaire. Rien à notifier au développeur.
- 2026-12-04 13:17 UTC (check) : situation inchangée et saine. Les 6 jobs de la passe 1 toujours
  **suspendus** depuis 06h52 UTC (vendredi 14h17 Paris, en pleine fenêtre d'interdiction 7h45-18h),
  aucune nouvelle entrée dans `orchestrate.log` depuis les suspensions — cohérent, rien ne doit se
  lancer dans cette fenêtre. Dernières valeurs avant arrêt toujours en hausse, pas de NaN (ex. A_s1
  époque 32, val acc 0,4357 ; C_s1 époque 32, val acc 0,4129). Passe 2 (A_s2, B_s2, A_s3, B_s3, C_s3,
  D_s3) toujours `pending`, normal. `exp2x2.timer` et `exp2x2-check.timer` actifs à l'heure (dernier
  passage il y a 11 s, exit normal). Incident `nohost_124746` toujours résolu, aucun `escalated_*`.
  Quota NFS stable (11,3/30,7 Go, vérifié via `quota -s` sur anchois). Reprise attendue à 17h UTC
  (18h Paris), puis week-end libre pour la suite de la passe 1 et la passe 2. Pas d'incident, pas
  d'action nécessaire. Rien à notifier au développeur.
- 2026-12-04 17h17-18h20 UTC (check, puis incident `fail_D_s1`) : reprise de la passe 1 bien
  effectuée à 17h08 UTC comme prévu (6 jobs relancés avec `training.resume=true`). Dix minutes
  plus tard, D_s1 a planté sur barbeau avec `torch.AcceleratorError: CUDA error: an illegal memory
  access was encountered` pendant `cross_entropy` (exit 1), orchestrateur a marqué `failed` et
  escaladé `fail_D_s1` (ce statut n'est pas relancé automatiquement, à la différence d'un process
  mort sans code de sortie). Diagnostic sur barbeau : `dmesg` montre des Xid 13/43 (« Graphics SM
  Warp Exception, Out Of Range Address ») répétés sur ce GPU depuis plus de 2 jours, touchant
  plusieurs process d'autres utilisateurs (pids différents, dont un `llama-server`) avant notre
  job — signe d'un GPU ponctuellement capricieux plutôt que d'un bug dans notre code (les 5 autres
  jobs ont repris sans problème, et D_s1 avait déjà tourné 26 époques sans incident avant ce
  crash). Pas de NaN, pas de OOM : aucune correction à la recette. Action : état de reprise copié
  de barbeau vers carrelet (libre, venv/données en place), job relancé manuellement sur carrelet
  avec `training.resume=true` (repris à l'époque 26, best val acc 0,4089, comme attendu), `host_D_s1`
  et `status_D_s1` mis à jour, `restarts_D_s1=1`, `escalated_fail_D_s1` supprimé pour réarmer
  l'alerte. Vérifié après coup : GPU carrelet 100 %/199 W, pas de nouvelle erreur. Les 5 autres jobs
  de la passe 1 (A_s1 gardon, B_s1 piranha, C_s1 anchois, C_s2 silure, D_s2 truite) tournent sans
  NaN. Quota NFS 11,1/30,7 Go, stable. Incident résolu seul, rien à notifier au développeur (pas de
  décision à prendre, pas de problème non résolu).
- 2026-12-04 17:21 UTC (incident `fail_D_s1`, 2e déclenchement) : doublon de l'alerte déjà traitée
  par la session check de 17h17 (session mise en file pendant que celle-ci tournait). Vérifié :
  D_s1 tourne sur carrelet (tmux actif, GPU 98 %/199 W, reprise à l'époque 26, pas de `.exit`),
  `status_D_s1=running`, aucun `escalated_*`. Aucune action supplémentaire, rien à notifier.
- 2026-12-04 17:36 UTC : D_s1 planté sur barbeau (GPU défectueux, Xid), déplacé sur carrelet par l'agent, carrelet redémarré à 17h35 UTC, relancé par l'orchestrateur à 17h36. notify.sh --low ajouté pour les relances manuelles des agents (règle 7).
- 2026-12-04 21:17 UTC (check) : situation saine, les 6 jobs de la passe 1 tournent sans interruption
  depuis la reprise de 17h08 UTC (A_s1 gardon époque 61, B_s1 piranha époque 51, C_s1 anchois
  époque 62, D_s1 carrelet époque 46, C_s2 silure époque 61, D_s2 truite époque 41). Aucun NaN dans
  les 6 journaux (vérifié par grep), aucun `.exit` hors `pretrain_v1.exit`. Val acc en plateau bruité
  autour de 0,38-0,44 selon la cellule (ex. C_s1 0,42-0,44, B_s1 0,39-0,40, D_s1/D_s2 0,38-0,40),
  cohérent avec les checks précédents (pas de régression, juste du bruit d'époque en époque) ; train
  acc très haute (0,92-0,99) et val loss ~3,2-3,3 stable, pas de signe de divergence. Rythme D_s1/D_s2
  ~11 min/époque depuis leur reprise respective (26→46 et transition similaire), cohérent avec le
  ~8-11 min/époque déjà noté pour 6 jobs concurrents. `exp2x2.timer` et `exp2x2-check.timer` à l'heure,
  dernier passage d'`exp2x2.service` exit 0. Aucun `escalated_*` actif (`fail_D_s1` et `nohost_124746`
  restent résolus). Quota NFS 11,1/30 Go (checkpoints 3,2 Go), stable. Pool de machines : brochet libre
  (0 %, 140 Mio) — bon pour la passe 2 ; lieu et raie à 34-35 % d'util. par un autre utilisateur
  (sous le seuil de 20 % ? non, au-dessus, mais sans impact car aucun job n'y est assigné actuellement) ;
  barbeau à 0 % (retirée du pool, GPU défectueux) ; les 6 machines des jobs en cours (anchois, carrelet,
  gardon, piranha, silure, truite) à 95-100 % d'util., cohérent avec nos propres jobs. Pas d'incident,
  rien à notifier au développeur.
- 2026-12-05 01:17 UTC (check) : situation saine, les 6 jobs de la passe 1 tournent sans
  interruption depuis la reprise de 17h08 UTC la veille (A_s1 gardon époque 90/100, B_s1
  piranha époque 75/100, C_s1 anchois époque 89/100, D_s1 carrelet époque 73/100, C_s2 silure
  époque 90/100, D_s2 truite époque 65/100). Aucun NaN dans les 6 journaux (grep direct sur NFS
  via anchois), val acc en plateau bruité 0,38-0,42 selon la cellule, train acc très haute
  (0,95-0,99), cohérent avec les checks précédents, pas de régression. GPU à 93-100 % d'util.,
  puissance pleine 196-199,5 W sur les 6 machines. `exp2x2.timer` et `exp2x2-check.timer` à
  l'heure (derniers passages il y a <10 min). Aucun fichier `escalated_*` actif : `fail_D_s1` et
  `nohost_124746` restent résolus (confirmés dans le journal du 4/12, rien de nouveau depuis).
  `orchestrate.log` sans nouvelle entrée depuis 19h30 UTC la veille (dernier événement : reprise
  de D_s1 sur carrelet après un 4e arrêt silencieux, `restarts_D_s1=4`) — cohérent avec 6 jobs
  stables depuis, aucun événement à traiter. Quota NFS stable (11,3/30,7 Go). Pool pour la passe 2 :
  brochet, lieu occupés à 100 % (autres utilisateurs, mémoire occupée) ; mulet 69 %, raie 57 % —
  aucune machine libre dans l'immédiat, mais sans conséquence : la passe 2 est encore `pending` et
  n'a besoin de machines qu'à la fin de la passe 1 (A_s1 à 90/100, bientôt terminé). barbeau
  confirmée hors pool (commentée dans `hosts.txt` depuis le 4/12, GPU défectueux). Pas d'incident,
  rien à notifier au développeur.
- 2026-12-05 03:25 UTC (incident `fail_A_s3`) : A_s3, lancé sur lieu à 03h11 UTC, a planté pendant
  sa 1re époque par OOM CUDA : un autre utilisateur a lancé un processus de 13,6 Go sur le même GPU
  juste après notre lancement (lieu est une machine de rab partagée ; le test « machine libre » ne
  vaut qu'au moment du lancement). Pas de bug de notre côté, recette inchangée. Aucun état de
  reprise (plantage avant la fin de l'époque 1) : `status_A_s3` remis à `pending`, `host_A_s3` et
  `escalated_fail_A_s3` supprimés, orchestrateur lancé à la main : A_s3 est reparti de zéro sur
  silure (libre depuis la fin de C_s2) à 03h22 UTC, tmux actif. 6 runs en cours (A_s2 anchois,
  B_s1 piranha, B_s2 mulet, D_s1 carrelet, D_s2 truite, A_s3 silure). Notifié en priorité basse.
- 2026-12-05 05:17 UTC (check) : situation saine. Passe 1 : A_s1, C_s1, C_s2 **terminés** (val acc
  0,4589 / 0,4712 / 0,4704) ; B_s1 (piranha, époque 99/100), D_s1 (carrelet, époque 99/100), D_s2
  (truite, époque 88/100) toujours en cours, tous proches de la fin, pas de NaN (vérifié par grep
  sur les 6 journaux actifs). Passe 2 démarrée : A_s2 (anchois, époque 16), B_s2 (mulet, époque 13),
  A_s3 (silure, époque 13, reparti de zéro après l'incident `fail_A_s3` de 03h25 UTC) tournent sans
  NaN, val acc en hausse cohérente avec les débuts de passe 1 ; B_s3/C_s3/D_s3 `pending` (en attente
  de machine). Aucun fichier `escalated_*` actif : `nohost_124746`, `fail_D_s1`, `fail_A_s3` tous
  résolus. `exp2x2.timer` et `exp2x2-check.timer` à l'heure (derniers passages <10 min). Quota NFS
  stable (12,3/30,7 Go). Pool : brochet et gardon libres (0 %) — disponibles pour B_s3/C_s3/D_s3 dès
  qu'une des 6 machines actives se libère ; lieu (48 %) et raie (33 %) occupées par d'autres
  utilisateurs, au-dessus du seuil. Pas d'incident, rien à notifier au développeur.
- 2026-12-05 09:17 UTC (check) : situation saine, **passe 1 entièrement terminée** depuis 07h12 UTC
  (B_s1 et D_s1 finis à 05h22, D_s2 à 07h12 ; notification déjà envoyée par l'orchestrateur avec les
  6 accuracy val : A_s1 0,4589, B_s1 0,4212, C_s1 0,4712, D_s1 0,4251, C_s2 0,4704, D_s2 0,4258).
  **Passe 2 tourne maintenant sur ses 6 jobs** : A_s2 (anchois, époque 48/100), B_s2 (mulet, 39/100),
  A_s3 (silure, 45/100), B_s3 (brochet, 28/100, dernier best val acc 0,3994), C_s3 (piranha, 28/100),
  D_s3 (truite, 11/100, lancé à 07h23 UTC). Vérifié directement sur anchois (logs sur NFS) : aucun
  NaN dans les 6 journaux actifs, dernières lignes toutes cohérentes (train acc 0,56-0,97 selon
  l'ancienneté du job, val acc 0,35-0,42, pas de divergence). GPU des 6 machines à 100 % d'utilisation
  et pleine puissance (~198-199 W, vérifié directement via `nvidia-smi` sur chacune). `exp2x2.timer`
  et `exp2x2-check.timer` à l'heure (derniers passages <5 min). Aucun fichier `escalated_*` actif.
  Quota NFS stable (13,5/30,7 Go). Pas d'incident, rien à notifier au développeur.
- 2026-12-05 10:51 UTC : ajout du run C_v3_s1 (C sur backbone v3, pour Kaggle), baudroie ajoutée au pool, MAX_PARALLEL 7.
- 2026-12-05 11:19 UTC : C_v3_s1 parti à tort sur un vieux venv Python 3.14 de baudroie avant la fin de la copie ; venv réparé, relancé à 11h16 UTC (v3 chargé : 149 tenseurs). host_free vérifie désormais Python 3.12 et la fin de la copie.
- 2026-12-05 13:17 UTC (check) : situation saine. Passe 1 entièrement terminée (confirmé). Passe 2 :
  A_s2 (anchois, 76/100), B_s2 (mulet, 64/100), A_s3 (silure, 75/100), B_s3 (brochet, 47/100), C_s3
  (piranha, 58/100), D_s3 (truite, 36/100) tournent sans NaN (grep sur les 6 journaux, 0 occurrence).
  Rythme sur les 4h depuis le check précédent (09h17→13h17) : 8-12,6 min/époque selon le job,
  cohérent avec le ~8-11 min/époque déjà noté pour 6 jobs concurrents, pas d'anomalie. C_v3_s1 (hors
  2×2, baudroie) relancé proprement après la correction du venv de 11h16 UTC : époque 14/100, val
  acc 0,4556, aucun NaN, rythme ~8,6 min/époque cohérent. Incident `fail_C_v3_s1` (11h03 UTC, venv
  Python 3.14) confirmé résolu (déjà traité avant ce check, pas de fichier `escalated_*` résiduel) ;
  aucun autre `escalated_*` actif. `exp2x2.timer` et `exp2x2-check.timer` à l'heure. Quota NFS
  13,7/30,7 Go, stable. GPU des 7 machines actives (anchois, mulet, silure, brochet, piranha,
  truite, baudroie) toutes à 97-100 % d'utilisation et pleine puissance (~197-200 W). Pas
  d'incident, rien à notifier au développeur.
- 2026-12-05 17:17 UTC (check) : situation saine. Passe 2 bien avancée : A_s2 et A_s3 **terminés**
  (val acc 0,4654 et 0,4661) ; B_s2 (mulet, 89/100), B_s3 (brochet, 72/100), C_s3 (piranha, 89/100),
  D_s3 (truite, 61/100) tournent sans NaN (grep sur les 5 journaux actifs via anchois, 0 occurrence,
  y compris C_v3_s1). C_v3_s1 (hors 2×2, baudroie) à l'époque 47/100, val acc 0,4439, toujours sain
  depuis sa réparation du 11h16 UTC. GPU des 6 machines actives (anchois 96 %, piranha 100 %, mulet
  100 %, brochet 100 %, truite 99 %, baudroie 96 %) toutes à pleine puissance (~198-199 W).
  `exp2x2.timer` et `exp2x2-check.timer` à l'heure (dernier passage 7 s avant le check). Aucun
  fichier `escalated_*` actif : `nohost_124746`, `fail_D_s1`, `fail_A_s3`, `fail_C_v3_s1` tous
  résolus. Quota NFS 14,0/30,7 Go, stable. Fin de la passe 2 proche (B_s2/C_s3 à ~90 %, encore
  ~1-2h pour B_s3/D_s3 à ce rythme) : probablement la dernière fenêtre check avant le passage en
  mode final. Pas d'incident, rien à notifier au développeur.
- 2026-12-05 21:18 UTC (check) : situation saine, fin de la passe 2 très proche. B_s3 (brochet,
  96/100), D_s3 (truite, 85/100) : plus que ces deux jobs du 2×2 à finir. C_v3_s1 (hors 2×2,
  baudroie, 78/100, val acc ~0,45) toujours sain. Aucun NaN dans les 3 journaux actifs (grep sur
  anchois, 0 occurrence chacun). Quota NFS 14,0/30,7 Go, stable. `exp2x2.timer` et
  `exp2x2-check.timer` à l'heure (derniers passages <10 min). Aucun fichier `escalated_*` actif :
  `nohost_124746`, `fail_D_s1`, `fail_A_s3`, `fail_C_v3_s1` tous résolus. Prochain check ou fin de
  job devrait déclencher le passage en mode final (12 runs du 2×2 + C_v3_s1 tous terminés). Pas
  d'incident, rien à notifier au développeur.
- 2026-12-05 23:53 UTC → 2026-12-06 01:17 UTC (final, repris en check) : les 12 fine-tunes +
  C_v3_s1 sont tous `done` depuis 23:53 UTC (dernière valeur : D_s3 0,4218). L'orchestrateur a bien
  déclenché le mode final (`milestone_2`, agent `opus`), qui a lancé les évaluations TTA (A/B puis
  C/D), le benchmark et les deux soumissions Kaggle sur des machines du labo (`final_eval.sh`,
  créé par cette session-là, non commité) — mais la session s'est arrêtée après 2 min en disant
  seulement « je reprendrai dès qu'elles seront terminées », sans que rien ne la relance : le
  déclenchement de `run_agent final` dans `orchestrate.sh` est gardé par `milestone_2`, donc il ne
  se déclenche qu'une fois. Les évaluations avaient en fait déjà fini de tourner sur le NFS du labo
  (`final_eval_AB.log`, `final_eval_CD.log`, `final_bench.log`, `final_submit.log`, tous propres,
  horodatés jusqu'à 01h33 UTC) quand cette session de check les a trouvées : rien n'était perdu,
  juste le rapport final n'avait pas été écrit. Cette session de check a donc terminé le travail du
  mode final à la place : vérifié les 3 chiffres par run (dernière époque, meilleur checkpoint
  avant SWA, SWA = modèle retenu) dans les 12 journaux d'entraînement + C_v3_s1, copié les journaux
  utiles et `bench_attention.csv` dans `closed_world/logs/exp2x2/` (ignorés par git), copié les 2
  CSV Kaggle (`exp2x2_C_v3_s1_tta.csv`, `exp2x2_C_s3_tta.csv` — C_s3 confirmé meilleur run v1 de C,
  SWA sans TTA 0,4793) dans `closed_world/submissions/` (ignoré par git), et rédigé `RESULTATS.md` à
  la racine : tableau des 12 runs, moyennes/étendues par cellule, effet attention net (−4,5 points
  TTA, DST moins bon que plain, bien au-dessus du bruit entre graines ≤0,8 point), effet tête non
  détectable (+0,35 point, dans le bruit), pas d'interaction claire, benchmark (DST plus lente et
  plus gourmande à 392 tokens, écart qui disparaît à 1 568 tokens), avec la réserve méthodologique
  que le backbone v1 est pré-entraîné en attention plate (donc DST repart sans poids temporels
  pré-entraînés — l'effet attention mesuré n'isole pas le mécanisme en lui-même). Aucune escalade
  active, quota NFS non re-vérifié à ce check (dernière valeur connue 14/30,7 Go, sans action
  requise). Commit `d34e9df`, poussé sur `exp2x2`, PR #1 ouverte vers `main`
  (https://github.com/ArthusWQZ/what-happens-next/pull/1). Pas d'outil artefact claude.ai
  disponible dans cette session : étape 5 (conditionnelle) non faite, la PR reste le support du
  rapport. `~/.local/state/exp2x2/final_done` créé, `exp2x2.timer` et `exp2x2-check.timer`
  désactivés (`disable --now`) : l'expérience est terminée, plus de check automatique. Notification
  finale envoyée.
