# TODO

## Implementazione

- [ x ] Selezionare le coppie LiDAR-camera usando i timestamp.
- [ x ] Rilevare la scacchiera nelle immagini camera e LiDAR.
- [ x ] Stimare gli intrinseci della camera e la trasformazione LiDAR-camera (`R`, `T`) con `cv2.stereoCalibrateExtended`.
- [ ] Proiettare i punti LiDAR nel frame della camera e generare la depth map.
- [ ] Gestire più punti LiDAR proiettati sullo stesso pixel mantenendo il punto più vicino.
- [ ] Visualizzare e validare la nuvola 3D ottenuta dai pixel camera.

## Suggerimenti dal notebook

- [ x ] Usare almeno 10 coppie LiDAR-camera valide.
- [ x ] Usare `cv2.findChessboardCornersSB` e, se necessario, migliorare il contrasto dell’immagine LiDAR.
- [ ] Verificare visivamente i corner rilevati e che il primo corner corrisponda alla stessa posizione fisica.
- [ x ] Usare millimetri in tutti i dati e nei punti della scacchiera.
- [ ] Considerare crop o resize della camera e aggiornare di conseguenza gli intrinseci.
