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

Il vecchio codice di particle classification e stato rimosso. La repo ora e focalizzata sulla generazione.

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

## Training Flat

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

- Non compete con flows o diffusion.
- La geometria XML e usata come coordinate per voxel, ma non modella ancora occupancy discreta.
- `z_norm` e normalizzato dall ordine layer salvo `--layer-z-file`.
- Le chiamate PennyLane dentro PyTorch sono corrette ma lente per dataset grandi.
- Per studi seri servono caching, metriche fisiche piu ricche e validazione contro distribuzioni CaloChallenge ufficiali.
