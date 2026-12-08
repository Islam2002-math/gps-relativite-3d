# Le GPS dans l'espace : constellation en orbite, trilatération et relativité

Une vraie scène 3D : 24 satellites en orbite autour de la Terre en rotation, un récepteur à Alger qui calcule sa position, et l'effet de la relativité sur les horloges.
Un projet Python (NumPy, Matplotlib) avec une vidéo 3D de 30 s. La Terre porte une carte des continents (repère terrestre : la carte reste fixe, ce sont les satellites qui tournent) ; la caméra zoome sur la Méditerranée et Alger pendant la trilatération.

## Ce que montre la vidéo

1. **Constellation 3D :** 24 satellites sur 6 plans orbitaux inclinés à 55°, à 20 189 km d'altitude, période 11 h 58 min, la Terre tourne dessous. Le nombre de satellites visibles depuis Alger est affiché en direct.
2. **Trilatération :** depuis Alger, les satellites visibles émettent des signaux ; chaque temps de vol donne une pseudodistance. Il y a 4 inconnues (x, y, z et le biais de l'horloge du récepteur). Gauss-Newton part du centre de la Terre (erreur 6 371 km) et converge en quelques itérations.
3. **Horloges :** gravité (+45,7 µs/jour), vitesse (−7,2 µs/jour), total +38,5 µs/jour ; et l'effet d'une erreur d'horloge sur un seul satellite (1 ns = 30 cm de distance).
4. **Bilan et limites.**

## Les mathématiques

- Orbite circulaire : position d'un satellite à l'instant t à partir du rayon orbital a, de l'inclinaison et de la longitude du nœud ascendant ; période T = 2π√(a³/μ).
- Pseudodistance : ρᵢ = |sᵢ − x| + c·b (+ bruit). Résolution par Gauss-Newton sur (x, y, z, c·b) avec le jacobien [−(sᵢ − x)/|sᵢ − x|, 1].
- Relativité générale : Δ = (GM/c²)(1/R − 1/r) par seconde ; relativité restreinte : −v²/(2c²) avec v = √(GM/r).

## Auto-tests (`python gps_core.py`, voir `results/resultats.md`)

- Période orbitale 11,966 h (11 h 58 min), altitude ≈ 20 189 km.
- Satellites visibles depuis Alger (élévation ≥ 10°), échantillon toutes les 5 min sur 24 h : minimum 6, moyenne 6,8, maximum 8.
- Sans bruit, la trilatération retrouve la position à 3·10⁻⁹ m près et le biais d'horloge exact (100 µs = 30 km).
- Avec un bruit gaussien de 5 m sur chaque distance (1800 tirages) : erreur 3D médiane 8,5 m, RMS 11,6 m, 95e centile 21,4 m, PDOP médian 2,30. La vidéo affiche 8,8 m, 11,4 m et 2,25 sur son propre échantillon de 900 tirages.
- Erreur d'horloge sur un seul satellite : 1 ns donne 0,24 m d'erreur de position, 100 ns donnent 24 m.
- Relativité : +45,7 − 7,2 = +38,5 µs/jour, soit 11,5 km de distance par jour (c × 38,5 µs), et un décalage relatif de fréquence de 4,46·10⁻¹⁰.

## Limites à connaître

- Modèle pédagogique : constellation nominale idéalisée (orbites circulaires, positions non issues des vraies éphémérides), bruit gaussien de 5 m choisi arbitrairement, ni ionosphère, ni troposphère, ni multitrajets. La vraie constellation compte plus de 24 satellites sur des orbites légèrement elliptiques. Ce n'est pas un récepteur GPS.
- Les 11,5 km/jour sont l'ordre de grandeur de l'erreur de distance par satellite si la dérive relativiste n'était pas corrigée. Un décalage identique pour tous les satellites serait absorbé par le biais d'horloge du récepteur : ce ne serait donc pas directement 11,5 km d'erreur de position. Ce sont les écarts entre satellites qui dégradent la position, comme le montre la simulation à un seul satellite.
- Le calcul relativiste utilise une Terre sphérique et néglige la rotation de l'horloge au sol.
- Alger est un exemple de position de récepteur.
- La carte est faite de contours SIMPLIFIÉS des continents, dessinés à la main (`coast.py`, environ 970 points, précision d'environ ± 2 à 3 degrés), car aucune donnée cartographique n'est disponible hors ligne. Ce n'est pas une carte exacte, il n'y a ni relief ni frontières, et les petites îles sont absentes. Pour de vraies côtes : `GPS_GEOJSON=chemin/fichier.geojson python gps_video.py` avec un GeoJSON de polygones (par exemple Natural Earth). Le chargement GeoJSON a été testé avec un fichier généré à partir des contours intégrés, pas avec un fichier Natural Earth.

## Lancer

    pip install numpy matplotlib      # + ffmpeg installé
    python gps_core.py                # auto-tests
    python gps_video.py               # vidéo dans results/ (environ 3 minutes)
