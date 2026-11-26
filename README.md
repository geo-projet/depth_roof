# Estimation de l'épaisseur de neige sur toiture (caméra fixe + profondeur monoculaire)

Estime l'épaisseur de neige sur le toit filmé par la caméra `toit_hilton_pi1`
à partir d'une carte de profondeur produite par **Depth Anything V2 Small**
(ONNX, ~25 M paramètres, 27 Mo en INT8). Le modèle tourne sur CPU et convient au Raspberry Pi 5.

## Principe

1. **Image de référence** (`reference.image`, 15 nov. 2025 à midi) : on y voit le gravier du toit.
   - La disparité du modèle est relative (`1/Z = a·d + b`). Le décalage `beta` est
     choisi pour que le toit et le mur soient **plans** et **perpendiculaires**.
   - Le plan du toit est ajusté par RANSAC sur la zone `roof_plane`.
   - L'échelle métrique vient d'une **dimension connue** (`scale.height_m` : hauteur du haut
     de la thermopompe de droite au-dessus du gravier).
2. **Pour chaque image** :
   - recalage sur la référence (ORB + RANSAC, zone murale) : la caméra a bougé plusieurs
     fois durant l'hiver ;
   - disparité → alignement affine sur la référence à partir des zones **statiques**
     (mur, pilier, façades des thermopompes) ;
   - points 3D → hauteur au-dessus du plan du toit ;
   - masque de neige (pixels peu saturés, plus clairs que 0.8 × la luminosité du mur) ;
   - médiane de la hauteur des pixels « neige » dans chaque zone de mesure
     (`front`, `center`, `pump_base`).
3. **Contrôle qualité** : les images non recalables (caméra pointée ailleurs) ou dont
   l'alignement est aberrant sont marquées `status != ok` et leurs valeurs sont mises à `NaN`.

## Installation

```powershell
pip install -r requirements.txt
```

Sur Raspberry Pi 5 (Raspberry Pi OS 64 bits) :

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Le modèle est téléchargé automatiquement dans `models/` au premier lancement
(`onnx-community/depth-anything-v2-small`).

## Utilisation

```powershell
# 1. Une image par jour, la plus proche de midi -> data/noon/noon_index.csv
python -m src.select_images

# 2. Vérifier/ajuster les zones sur l'image de référence -> results/rois_preview.jpg
python -m src.roi_tool --preview
python -m src.roi_tool --set rois.measure.center      # redessiner une zone (fenêtre OpenCV)

# 3. Estimation -> results/snow_depth.csv, results/snow_depth.png, results/debug/*.jpg
python -m src.estimate_snow

# Une image précise (ex. sur le Pi, juste après la capture)
python -m src.estimate_snow --images photo_cap1_20260210120029.jpg --no-debug

# Choisir variante/taille selon la vitesse du Pi
python scripts/benchmark.py photo_cap1_20260210120029.jpg
```

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `results/snow_depth.csv` | par image : statut, recalage, alignement, et pour chaque zone `*_depth_cm` (estimation), `*_h_p25/med/p75_cm`, `*_snow_frac`, `*_valid_frac` |
| `results/snow_depth.png` | série temporelle |
| `results/debug/*.jpg` | image recalée + hauteur colorée (TURBO, 0–60 cm) et carte de profondeur |
| `results/calibration.json` | beta, échelle, hauteur de caméra estimée, inclinaison |

## Calibration à faire sur place

* **`scale.height_m`** (actuellement 1.10 m, **valeur provisoire**) : mesurer la hauteur entre
  le gravier et le haut du boîtier de la thermopompe de droite (bande rouge `scale` de
  `rois_preview.jpg`, poutres de bois comprises). Toutes les épaisseurs sont proportionnelles
  à cette valeur. Autre option : `scale.type: camera_height` avec la hauteur de la caméra
  au-dessus du toit. La calibration actuelle donne une caméra à ~1.05 m.
* **`camera.hfov_deg`** : champ de vision horizontal de la caméra (66° pour le Pi Camera Module 3 standard).
* **Validation** : créer `ground_truth.csv` (`date,snow_depth_cm`) avec des relevés à la règle.
  Le script calcule alors la MAE sur `measure.main_roi` et ajoute les points au graphique.
  Une règle graduée fixe dans le champ de la caméra serait idéale.

## Limites connues

* La profondeur monoculaire est **relative** et lissée par le modèle. Il faut s'attendre à une
  erreur de quelques cm à plus de 10 cm ; les **tendances** (accumulation, fonte) sont plus
  fiables que les valeurs absolues tant que la calibration n'a pas été validée.
* La vapeur des thermopompes, le soleil rasant et les surfaces de neige très uniformes
  dégradent la profondeur.
* La zone `front` sort en partie du champ depuis que la caméra a été relevée en janvier
  (`front_valid_frac` < 0.5) : préférer `center` et `pump_base`.
* Si la caméra est déplacée durablement, choisir une nouvelle image de référence sans neige
  et redessiner les zones.
