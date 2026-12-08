# Auto-tests (python gps_core.py)

1. Constellation nominale : 24 satellites, 6 plans à 55°, a = 26 559,7 km
   - altitude ≈ 20 189 km  période orbitale = 11.966 h = 11 h 58 min
2. Satellites visibles (élévation ≥ 10°) depuis Alger, échantillon toutes les 5 min sur 24 h : min 6, moyenne 6.8, max 8 ; au moins 4 visibles : 100.0 % du temps
3. Trilatération sans bruit (t = 1.33 h, 8 satellites, biais d'horloge 100 µs = 30 km) :
   - départ au centre de la Terre (6371 km de la vraie position), erreur finale 3.1e-09 m, biais retrouvé exact
4. Bruit gaussien de 5 m sur chaque pseudodistance (1800 tirages, instants aléatoires sur 24 h) :
   - erreur de position 3D : médiane 8.5 m, RMS 11.6 m, 95e centile 21.4 m ; PDOP médian 2.30
5. Erreur d'horloge sur un seul satellite (bruit nul), erreur de position 3D moyenne sur 200 instants :
   -    1 ns (= 0.30 m de distance) : 0.24 m
   -   10 ns (= 3.00 m de distance) : 2.44 m
   -  100 ns (= 29.98 m de distance) : 24.00 m
   - 1000 ns (= 299.79 m de distance) : 247.49 m
6. Relativité (horloge de bord comparée à une horloge au sol, Terre sphérique, rotation négligée) :
   - gravitation (relativité générale) : +45.7 µs/jour ; vitesse (relativité restreinte) : -7.2 µs/jour ; net : +38.5 µs/jour
   - c × 38.5 µs = 11.5 km de distance par jour si on ne corrigeait pas ; décalage de fréquence 4.46e-10 (fraction)
