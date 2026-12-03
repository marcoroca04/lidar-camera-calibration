# TODO

## Implementazione

- [x] Selezionare le coppie LiDAR-camera usando i timestamp.
- [x] Rilevare la scacchiera nelle immagini camera e LiDAR.
- [x] Stimare gli intrinseci della camera e la trasformazione LiDAR-camera (`R`, `T`) con `cv2.stereoCalibrateExtended`.
- [ ] Proiettare i punti LiDAR nel frame della camera e generare la depth map.
- [ ] Gestire più punti LiDAR proiettati sullo stesso pixel mantenendo il punto più vicino.
- [ ] Visualizzare e validare la nuvola 3D ottenuta dai pixel camera.

## Suggerimenti dal notebook

- [x] Usare almeno 10 coppie LiDAR-camera valide.
- [x] Usare `cv2.findChessboardCornersSB` e, se necessario, migliorare il contrasto dell’immagine LiDAR.
- [ ] Verificare visivamente i corner rilevati e che il primo corner corrisponda alla stessa posizione fisica.
- [x] Usare millimetri in tutti i dati e nei punti della scacchiera.
- [ ] Considerare crop o resize della camera e aggiornare di conseguenza gli intrinseci.

## Da correggere

Problemi ordinati per priorità:

1. [`scripts/5_stereocalibration.py:38`](scripts/5_stereocalibration.py) — `lidar_data["image_size"]` viene caricato e subito ignorato. Rimuovere la riga inutilizzata.
2. [`scripts/6_plot_results.py`](scripts/6_plot_results.py) — una nuvola di punti vuota causa un errore: `main()` chiama `points_3d[:, 2].min()`/`max()` e `subsample()` accede a `points[:, 2]` senza verificare che esistano punti. Aggiungere un controllo per `len(points_3d) == 0` e proteggere `depth_to_point_cloud()`. È un caso reale quando non ci sono profondità valide.
3. [`scripts/6_plot_results.py`](scripts/6_plot_results.py), `show_point_cloud_3d()` — se Plotly non è installato, la funzione restituisce silenziosamente il controllo e i file `.html` attesi non vengono creati. Stampare un messaggio esplicativo.
4. Tutti gli script — i percorsi sono relativi alla directory di esecuzione (`Path("Data/...")`, `Path("outputs/...")`) e funzionano solo dalla root del progetto. Usare `ROOT = Path(__file__).resolve().parents[1]` e costruire i percorsi a partire da `ROOT`.
5. [`scripts/1_generate_lidar_images.py:5`](scripts/1_generate_lidar_images.py) — sostituire `from ...constants import *` con import espliciti (`VIRTUAL_LIDAR_*`) per evitare collisioni tra nomi.
6. [`scripts/4_calibrate_camera.py:49`](scripts/4_calibrate_camera.py) — lo stesso array `pattern_points` viene aggiunto a `obj_points` per ogni vista. Usare `pattern_points.copy()` per evitare di condividere lo stesso buffer.
7. [`scripts/5_stereocalibration.py:119`](scripts/5_stereocalibration.py) — se rimangono meno di 10 inlier, la calibrazione rumorosa viene comunque mantenuta senza avviso. Sollevare un errore oppure stampare almeno il numero di inlier.
8. [`scripts/3_find_correlated_camera.py:45`](scripts/3_find_correlated_camera.py) — eliminare il controllo `if not exists()` prima di `mkdir(parents=True, exist_ok=True)`.
9. [`scripts/3_find_correlated_camera.py`](scripts/3_find_correlated_camera.py) — le immagini chessboard salvate usano il nome dell’immagine LiDAR, mentre `detections.npz` memorizza i nomi reali delle immagini camera. Documentare questa scelta oppure usare i nomi camera anche su disco.
10. [`scripts/2_detect_lidar_chessboards.py`](scripts/2_detect_lidar_chessboards.py) e [`scripts/3_find_correlated_camera.py`](scripts/3_find_correlated_camera.py) — il controllo di rilevamento e dimensione è duplicato. Non astrarre finché non compare un terzo chiamante.
11. `scripts/__pycache__/6_plot_results.cpython-314.pyc` — artefatto temporaneo ignorato da Git; rimuovere se necessario.

Non sono stati verificati: le prestazioni di `np.minimum.at` in `project_lidar_to_camera_depth()`, la correttezza dell’offset del centro pixel `+0.5`, l’uso del parametro `P` in `cv2.undistortPoints()` e il notebook/Cython. Non esistono test automatici per questi punti.

Gli elementi 2 e 7 sono gli unici che possono interrompere l’esecuzione o produrre silenziosamente una calibrazione errata; gli altri sono interventi di pulizia o robustezza.

## Domande aperte

- **Ridimensionamento delle immagini LiDAR per rilevare la scacchiera.** Essendo la risoluzione del lidar relativamente bassa, la funzione di cv2 non trova la scacchiera. Abbiamo qunidi pensato di ridimensiona l’immagine prima di chiamare `cv2.findChessboardCornersSB` in modo da fare denoising e mettere in risalto le feature più importanti (es. scacchiera). è giusto usitlizzare questo fattore di scale o conviene usare solo diversi valore di focal_x, focal_y, altezza e larghezza?
- **Seconda calibrazione stereo dopo il filtraggio.** La pipeline esegue `cv2.stereoCalibrateExtended` su tutte le coppie, seleziona quelle con errore per vista sotto `MAX_PER_VIEW_ERROR` e ripete la stima se restano almeno 10 coppie. Il secondo passaggio abbassa l’RMS di circa 0,5 px, ma usa meno viste: è giusto fare questa doppia operazione ocn una scrematura?
- **Numero e qualità delle coppie.** Il progetto richiede almeno 10 coppie LiDAR-camera valide. Meglio mantenerne poche (10 - 15) ma con un RMS molto basso (sotto 0.7 px) oppure più coppie (circa 40) ma con un RMS di 1.5 px?
- **Frame di riferimento e punto in cui applicare la trasformazione.** Qual'è il sistema di riferimento del LiDar grezzo? Se questo è diverso da quello della camera, quando dobbiamo effettuare la rotazione per allineare i due sistemi di riferimento? Prima della prioiezione dei punti (per creare le `lidar_images`) o solo prima di proiettare i piunti sulle immagini della camera?




py setup.py build_ext --inplace