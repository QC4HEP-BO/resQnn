# Quantum Reservoir Fast Calorimeter Generator

Proof-of-concept generativo per FastCaloChallenge e CaloChallenge basato su:

```text
classical encoder -> fixed quantum reservoir -> classical decoder
```

La pipeline genera shower in due passi:

```text
1. E_inc + noise -> layer energies
2. E_inc + E_layer + layer_id + noise -> normalized layer shape
```

La repo e' focalizzata sulla generazione.

## Geometria CaloChallenge

Per il modello coordinate-aware deve esistere localmente una cartella `geometry/` con file copiati dalla repo ufficiale CaloChallenge:

```text
geometry/XMLHandler.py
geometry/HighLevelFeatures.py
geometry/binning_dataset_1_photons.xml
geometry/binning_dataset_1_pions.xml
geometry/binning_dataset_2.xml
geometry/binning_dataset_3.xml
```

Il progetto non scarica e non modifica questi file. La geometria viene letta dinamicamente da `XMLHandler.py` tramite `importlib.util`, senza assumere che `geometry/` sia un package Python.

`calo_geometry.py` usa:

- `XMLHandler.GetBinEdges()`
- `XMLHandler.GetRelevantLayers()`
- `XMLHandler.GetEtaPhiAllLayers()`
- `r_edges`, `r_midvalue`, `alphaListPerLayer`, `nBinAlphaPerlayer`, `r_bins`, `a_bins`

Il flattening voxel segue `XMLHandler.fill_r_a_lists`: loop esterno su alpha, loop interno su r. Questo mantiene coerenza con l ordine flattenato delle showers CaloChallenge.

## Preprocessing

Per ogni evento e layer:

```text
E_layer[l] = sum_i voxel_energy[l, i]
shape_layer[l, i] = voxel_energy[l, i] / (E_layer[l] + eps)
```

Layer quasi vuoti usano fallback uniforme per evitare NaN. Le loss usano `log1p(E)` per stabilita numerica.

Se `--shape-model coordinate` e selezionato, `load_showers` usa `geometry.layer_sizes` e valida che il numero totale di voxel della shower coincida con la geometria XML.

## Coordinate Voxel

Sono supportate due rappresentazioni:

```text
--geometry-coordinates alpharz
    sin_alpha, cos_alpha, r_norm, z_norm, layer_norm

--geometry-coordinates etaphi_rz
    eta_norm, sin_phi, cos_phi, r_norm, z_norm, layer_norm
```

Le variabili angolari periodiche usano sin/cos, non il valore grezzo.

`z_norm` di default e una coordinata longitudinale normalizzata derivata dall ordine dei relevant layers CaloChallenge. Non e necessariamente il vero z detector in mm. Se hai un file JSON con centri z fisici puoi passare:

```bash
--layer-z-file layer_z.json
```

con formato:

```json
{"z_centers": [0.0, 1.0, 2.0]}
```

## Modelli

Il blocco riutilizzabile e `EncoderQReservoirDecoder` in `models/generative.py`:

```text
conditioning + noise -> encoder classico -> angoli [0, pi]
angoli -> reservoir PennyLane fisso -> <Z_i>
<Z_i> -> decoder classico -> output
```

Il reservoir usa `AngleEmbedding`, rotazioni `RX/RZ/RX`, entanglement `CZ` a ring e misura aspettazioni `<Z_i>`. I parametri random del reservoir sono buffer PyTorch, non parametri trainabili.

Modelli disponibili:

- `QReservoirLayerEnergyModel`: genera energie positive per layer con visible fraction e softmax sulle frazioni layer.
- `QReservoirLayerShapeModel`: baseline flat, genera un vettore anonimo per layer.
- `QReservoirCoordinateShapeModel`: genera score voxel-wise da feature quantistiche + coordinate XML, poi softmax sui voxel del layer.

## Variabili di configurazione

Le opzioni principali sono definite nell'interfaccia a riga di comando di
`train_generative.py`. I parametri interni dei modelli e le trasformazioni
applicate durante la generazione si trovano in `models/generative.py`.

### Sampling e variabilita della generazione

| Variabile | Default | Funzionamento e impatto |
|---|---:|---|
| `--shape-temperature` | `1.0` | Temperatura applicata alle probabilita voxel normalizzate durante il sampling finale. Non modifica il training. Un valore minore di `1` concentra maggiormente l'energia sui voxel dominanti; un valore maggiore di `1` rende la shape piu piatta. La somma delle probabilita del layer resta uguale a `1`, quindi l'energia totale del layer non cambia. |
| `--shape-noise-scale` | `1.0` | Moltiplica la deviazione standard del rumore gaussiano latente usato dal modello delle shape, sia durante training e validation sia durante il sampling. Controlla l'ampiezza delle variazioni latenti presentate al generatore per ciascun layer. |
| `--energy-noise-scale` | `1.0` | Moltiplica la deviazione standard del rumore gaussiano latente usato dal modello delle energie di layer, sia durante training e validation sia durante il sampling. |
| `--energy-sampling-sigma` | `0.0` | Se maggiore di zero, applica durante il solo sampling un fattore lognormale indipendente alle energie generate dei layer. Con `0.0` il jitter e disabilitato. Valori maggiori aumentano la dispersione delle energie generate. |
| `--latent-dim` | `4` | Numero di componenti del vettore di rumore fornito ai modelli di energia e shape. Determina la dimensionalita dello spazio latente disponibile per descrivere fluttuazioni evento-per-evento. |
| `--seed` | `42` | Seed usato per NumPy e PyTorch e come base per inizializzare in modo riproducibile i parametri casuali fissi dei reservoir. I blocchi delle shape usano offset del seed per ottenere reservoir distinti. |
| `--n-shots` | `None` | Numero di misure del circuito quantistico. Con `None`, i backend di simulazione compatibili calcolano expectation values analitiche; con un intero positivo introducono la statistica finita delle misure e aumentano il costo di valutazione. |

La trasformazione di temperatura implementata da
`apply_shape_temperature()` in `models/generative.py` e:

```text
p_T[i] = p[i]^(1/T) / sum_j p[j]^(1/T)
```

dove `p[i]` e la probabilita normalizzata del voxel `i` e `T` e
`--shape-temperature`. La trasformazione conserva l'ordinamento dei voxel e la
normalizzazione della shape.

### Soglie, cutoff e stabilita numerica

| Variabile | Default | Funzionamento e impatto |
|---|---:|---|
| `--active-threshold-rel` | `1e-3` | Componente relativa della soglia usata per contare i voxel attivi nelle metriche e nei plot di validazione. Viene moltiplicata per l'energia media per voxel dell'evento. Non modifica le shower salvate. |
| `--active-threshold-abs` | `1e-8` | Floor assoluto della soglia dei voxel attivi. La soglia effettiva e il massimo tra questo valore e la componente relativa. Non azzera direttamente i voxel generati. |
| `eps` in `loader.py` | `1e-8` | Soglia che distingue un layer non vuoto da un layer quasi vuoto durante il preprocessing. Per un layer non vuoto la shape e ottenuta dividendo le energie voxel per l'energia del layer; per un layer sotto soglia viene usata una shape uniforme per evitare divisioni per zero e NaN. |
| `eps` nelle loss | `1e-8` | Floor numerico usato in `models/generative.py` nelle divisioni per l'energia totale e nel logaritmo delle probabilita. Non rappresenta una soglia fisica del detector. |
| floor della temperatura | `1e-12` | Floor interno applicato alle probabilita e alla loro somma durante la trasformazione di temperatura. Serve a evitare underflow e divisioni per zero. |
| `max_visible_fraction` | `1.2` | Parametro interno di `QReservoirLayerEnergyModel`. La visible fraction e calcolata come `1.2 * sigmoid(raw)`, limitando la somma delle energie dei layer prodotta direttamente dal modello tra zero e `1.2 * E_inc`, prima dell'eventuale jitter di sampling. |
| `energy_scale` | `12.0` | Parametro interno dei modelli di energia e shape. Divide `log1p(E_inc)` e `log1p(E_layer)` prima che entrino nel blocco ibrido, mantenendo le feature energetiche su una scala numerica controllata. |

La soglia effettiva usata da `train_generative.py` per il conteggio dei voxel
attivi e:

```text
threshold = max(
    active_threshold_abs,
    active_threshold_rel * total_event_energy / number_of_voxels
)
```

La funzione `HighLevelFeatures.CalculateFeatures()` in
`geometry/HighLevelFeatures.py` possiede inoltre un parametro `threshold`, con
default `0.0`, usato per calcolare la sparsita come frazione di voxel con energia
non superiore alla soglia. Questo parametro appartiene alle high-level features
della geometria e non alla generazione in `train_generative.py`.

### Architettura del modello

| Variabile | Default | Funzionamento e impatto |
|---|---:|---|
| `--shape-model` | `flat` | Seleziona il generatore delle shape. `flat` produce direttamente un vettore di probabilita per layer; `coordinate` calcola score voxel-wise usando anche le coordinate derivate dalla geometria XML. |
| `--n-qubits` | `16` | Numero di qubit e numero di expectation values `<Z_i>` prodotti dal reservoir. Determina la dimensione della rappresentazione quantistica intermedia. Il codice impone `n_qubits <= 20`. |
| `--n-layers-reservoir` | `4` | Numero di layer `RX/RZ/RX` con entanglement `CZ` nel reservoir fisso. Influenza profondita del circuito e trasformazione delle feature. Il codice impone un massimo di `15`. |
| `--hidden-dim` | `64` | Dimensione dei layer nascosti negli encoder e decoder classici. Controlla la capacita delle parti trainabili che precedono e seguono il reservoir. |
| `--lambda-voxel` | `0.2` | Peso della MSE sulle energie voxel in scala `log1p` nella loss del modello delle shape. La loss totale combina questo termine con la cross-entropy sulle shape normalizzate. |
| `--stage` | `both` | Seleziona gli stadi eseguiti: `energy`, `shape` oppure `both`. Con `both` vengono addestrati in sequenza il modello delle energie e quello delle shape. |

L'energy model produce una visible fraction tramite sigmoid e una distribuzione
delle frazioni energetiche tra layer tramite softmax. I modelli delle shape
producono, per ciascun layer, probabilita voxel positive e normalizzate tramite
softmax.

### Training, dataset e valutazione

| Variabile | Default | Funzionamento e impatto |
|---|---:|---|
| `--nEv`, `--n-events` | `-1` | Alias per il numero di eventi da usare. Un valore positivo sovrascrive `--max-samples`. |
| `--max-samples` | `512` | Numero massimo di eventi caricati quando `--nEv` non e positivo. |
| `--epochs` | `10` | Numero di epoche eseguite per ciascuno stadio selezionato. |
| `--batch-size` | `32` | Numero di eventi per aggiornamento dell'ottimizzatore. |
| `--lr` | `1e-3` | Learning rate dell'ottimizzatore Adam usato per encoder, decoder e readout classici. |
| `--eval-samples` | `128` | Numero massimo di eventi usati nelle valutazioni intermedie e finali. |
| `--data-path` | `None` | Percorso del file HDF5 CaloChallenge contenente `showers` e `incident_energies`. Se non e specificato, viene usato il dataset sintetico. |
| `--demo` | disattivato | Forza l'uso delle shower sintetiche prodotte da `make_toy_showers()` in `loader.py`. |
| `--layer-sizes` | `dataset_1` | Preset o lista separata da virgole delle dimensioni dei layer, usata dal modello `flat`. Con il modello `coordinate`, le dimensioni vengono ricavate dalla geometria XML. |
| `--output-dir` | `results_generative` | Directory in cui vengono salvati checkpoint, metriche, plot, dump della geometria e `generated_showers.hdf5`. |

Il parametro `--energy-sampling-sigma` e la temperatura delle shape vengono
applicati nella generazione finale eseguita dalle funzioni
`sample_full_shower()` e `sample_full_shower_coordinate()` in
`models/generative.py`.

### Geometria e backend

| Variabile | Default | Funzionamento e impatto |
|---|---:|---|
| `--dataset` | `dataset_1_photons` | Seleziona il preset XML CaloChallenge usato dal modello coordinate-aware. |
| `--geometry-dir` | `geometry` | Directory contenente `XMLHandler.py`, `HighLevelFeatures.py` e i file XML. |
| `--geometry-xml` | `None` | Permette di specificare direttamente un XML invece di usare il preset `--dataset`; richiede anche `--particle`. |
| `--particle` | `None` | Nome della particella associata all'XML fornito tramite `--geometry-xml`. |
| `--geometry-coordinates` | `alpharz` | Seleziona le feature geometriche `alpharz` oppure `etaphi_rz` fornite al coordinate decoder. |
| `--layer-z-file` | `None` | File JSON opzionale contenente i centri longitudinali fisici dei layer. In sua assenza `z_norm` deriva dall'ordine dei relevant layers. |
| `--dump-geometry` | disattivato | Se attivato, salva nel percorso di output il riepilogo e gli array della geometria caricata. |
| `--backend` | `simulation` | Seleziona `default.qubit` con `simulation` oppure `lightning.qubit` con `lightning`. Il training diretto con `ibmq` viene rifiutato dall'entry point. |
| `--ibmq-backend` | `ibm_nairobi` | Nome del backend IBM previsto per il contesto hardware. Non viene usato dal normale training simulato. |
| `--ibmq-token` | `None` | Token opzionale previsto per l'autenticazione IBM Quantum. Nel normale percorso di training simulato non viene utilizzato. |

Esempio di configurazione esplicita dei parametri di sampling e delle soglie:

```bash
python train_generative.py \
  ... \
  --shape-temperature 1.5 \
  --shape-noise-scale 1.0 \
  --energy-noise-scale 1.0 \
  --energy-sampling-sigma 0.05 \
  --active-threshold-rel 1e-3 \
  --active-threshold-abs 1e-8
```

## Installazione

Su EOS e CPU e consigliata la wheel CPU-only di PyTorch:

```bash
python -m venv /eos/home-m/matteo/venvs/venv_resQ
source /eos/home-m/matteo/venvs/venv_resQ/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0,<2.4"
python -m pip install -r requirements.txt
```

## Dump Geometria

```bash
python dump_geometry.py \
--geometry-dir geometry \
--dataset dataset_1_photons \
--geometry-coordinates alpharz \
--output-dir geometry_dumps
```

Output:

- `geometry_summary.json`
- `geometry_arrays.npz`
- `layer_sizes.txt`

## Training Flat (Only for tests)

```bash
python train_generative.py \
--data-path /eos/home-m/matteo/FastCalo/FastCaloChallenge/input/dataset1/dataset_1_pions_1.hdf5 \
--backend simulation \
--nEv 500 \
--shape-model flat \
--layer-sizes dataset_1 \
--n-qubits 16 \
--n-layers-reservoir 4 \
--latent-dim 4 \
--hidden-dim 16 \
--epochs 20 \
--batch-size 32 \
--output-dir output/results_flat
```

## Training Coordinate-Aware


### Smoke Quick Test

```bash
python train_generative.py \
--data-path /eos/home-m/matteo/FastCalo/FastCaloChallenge/input/dataset1/dataset_1_pions_1.hdf5 \
--dataset dataset_1_pions \
--geometry-dir geometry \
--geometry-coordinates alpharz \
--shape-model coordinate \
--dump-geometry \
--nEv 10 \
--backend simulation \
--n-qubits 4 \
--n-layers-reservoir 1 \
--latent-dim 2 \
--hidden-dim 4 \
--epochs 1 \
--batch-size 8 \
--output-dir output/results_smoke
```


### Interactive Test

```bash
python train_generative.py \
--data-path /eos/home-m/matteo/FastCalo/FastCaloChallenge/input/dataset1/dataset_1_pions_1.hdf5 \
--dataset dataset_1_pions \
--geometry-dir geometry \
--geometry-coordinates alpharz \
--shape-model coordinate \
--dump-geometry \
--nEv 100 \
--backend simulation \
--n-qubits 6 \
--n-layers-reservoir 3 \
--latent-dim 2 \
--hidden-dim 8 \
--epochs 20 \
--batch-size 32 \
--output-dir output/results_coord_3ly_8q
```

### Full Run

```bash
python train_generative.py \
--data-path /eos/home-m/matteo/FastCalo/FastCaloChallenge/input/dataset1/dataset_1_pions_1.hdf5 \
--dataset dataset_1_pions \
--geometry-dir geometry \
--geometry-coordinates alpharz \
--shape-model coordinate \
--dump-geometry \
--nEv 5000 \
--backend simulation \
--n-qubits 16 \
--n-layers-reservoir 4 \
--latent-dim 4 \
--hidden-dim 16 \
--epochs 100 \
--batch-size 32 \
--output-dir results_coord
```

`--nEv` e `--n-events` sono alias. Se il valore e maggiore di zero, sovrascrive `--max-samples`.

## Output HDF5

Il file `generated_showers.hdf5` contiene:

- `incident_energies`
- `generated_showers`
- `generated_layer_energies`
- `showers` come alias compatibile

## Test

```bash
python tests/test_generative_smoke.py
python tests/test_geometry.py
```

I test controllano parsing XML, coordinate modes, dump geometria, override `--nEv`, shape normalizzate e assenza di parametri quantistici trainabili.

## Hardware Awareness

Il training normale usa `default.qubit`. Il design resta hardware-aware:

- `n_qubits <= 20`
- `n_layers_reservoir <= 15`
- gate semplici: `RX`, `RZ`, `CZ`
- reservoir fisso, nessun parametro quantistico trainato

Training diretto su hardware reale e disabilitato intenzionalmente. Il percorso realistico e precomputare feature reservoir su piccoli campioni shot-based o hardware.

## Limiti

- La geometria XML e usata come coordinate per voxel, ma non modella ancora occupancy discreta.
<!-- - `z_norm` e normalizzato dall ordine layer salvo `--layer-z-file`. -->
- Le chiamate PennyLane dentro PyTorch sono corrette ma lente per dataset grandi.
- Per studi seri servono caching, metriche fisiche piu ricche e validazione contro distribuzioni CaloChallenge.
