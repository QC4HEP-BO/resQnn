# Quantum Reservoir Fast Calorimeter Generator

Proof-of-concept generativo per FastCaloChallenge/CaloChallenge basato su:

```text
classical encoder -> fixed quantum reservoir -> classical decoder
```

Il vecchio codice di particle classification e' stato rimosso. Questo progetto ora contiene solo la pipeline generativa.

## Obiettivo Fisico

Dato un evento condizionato dall'energia incidente `E_inc`, il modello genera una shower calorimetrica compatta. La fattorizzazione scelta e':

```text
shower_layer_l = E_layer_l * normalized_shape_l
```

Separare energia per layer e shape per layer e' utile perche' il profilo longitudinale dell'energia e la distribuzione trasversa/voxelizzata hanno scale numeriche diverse. La rete energia impara le scale fisiche; la rete shape impara distribuzioni normalizzate sui voxel.

## Struttura Dati

Il loader supporta file HDF5 in stile CaloChallenge/FastCaloChallenge con almeno:

- `incident_energies`: shape `(N, 1)`
- `showers`: shape `(N, V)`

Dataset 1 e' il caso minimo, con split default:

```python
dataset_1 = [288, 144]
```

Puoi cambiare la mappa voxel-layer con:

```bash
--layer-sizes 288,144
```

Se non hai dati reali, usa `--demo`: genera un toy dataset calorimetrico positivo, sparso, con energie e shape normalizzate.

## Preprocessing

Per ogni evento e layer:

```text
E_layer[l] = sum_i voxel_energy[l, i]
shape_layer[l, i] = voxel_energy[l, i] / (E_layer[l] + eps)
```

Layer quasi vuoti sono gestiti con fallback uniforme per evitare NaN. Le loss usano trasformazioni stabili come `log1p(E)`.

## Modulo Base

Il blocco riutilizzabile e' `EncoderQReservoirDecoder` in `models/generative.py`.

```text
conditioning fisico + noise
        -> encoder classico trainabile
        -> angoli in [0, pi]
        -> reservoir PennyLane fisso/random
        -> misure <Z_i>
        -> decoder classico trainabile
```

Il reservoir usa `AngleEmbedding`, rotazioni `RX/RZ/RX`, entanglement `CZ` a ring e misura aspettazioni `<Z_i>`. I parametri random del circuito sono PyTorch buffers, non `nn.Parameter`, quindi non vengono addestrati.

## Modelli Generativi

Energia per layer:

```text
input  = [log1p(E_inc), z_energy]
output = E_layers
```

Il modello `QReservoirLayerEnergyModel` predice:

```text
visible_fraction = sigmoid(...)
layer_fractions  = softmax(...)
E_layers         = E_inc * visible_fraction * layer_fractions
```

Shape per layer:

```text
input  = [log1p(E_inc), log1p(E_layer), layer_id, z_shape]
output = normalized_shape_layer
```

Il modello `QReservoirLayerShapeModel` usa un blocco Encoder-QReservoir-Decoder per layer e applica softmax sui voxel, quindi `sum_i shape_i = 1`.

## Installazione

Su EOS/CPU e' consigliata la wheel CPU-only di PyTorch:

```bash
python -m venv /eos/home-m/matteo/venvs/venv_resQ
source /eos/home-m/matteo/venvs/venv_resQ/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0,<2.4"
python -m pip install -r requirements.txt
```

## Test Rapido

```bash
python tests/test_generative_smoke.py
```

Controlla:

- dimensioni dei tensori
- energie positive
- frazioni layer che sommano a 1
- shape layer che sommano a 1
- shower generata con dimensione corretta
- assenza di NaN/Inf
- reservoir senza parametri addestrabili

## Training Toy

```bash
python train_generative.py \
    --demo \
    --max-samples 64 \
    --epochs 1 \
    --batch-size 8 \
    --n-qubits 4 \
    --n-layers-reservoir 1 \
    --latent-dim 2 \
    --hidden-dim 16 \
    --output-dir results_demo
```

## Training Su Dataset 1

```bash
python train_generative.py \
    --data-path dataset_1_photons_1.hdf5 \
    --backend simulation \
    --n-qubits 16 \
    --n-layers-reservoir 4 \
    --latent-dim 4 \
    --max-samples 512 \
    --epochs 20 \
    --batch-size 32 \
    --output-dir results_generative
```

Puoi allenare solo una parte:

```bash
python train_generative.py --demo --stage energy
python train_generative.py --demo --stage shape
```

## Output

Lo script salva:

- `energy_model.pt`
- `shape_model.pt`
- `checkpoint.pt`
- `generated_showers.hdf5`
- `metrics.json`
- plot di validazione

Il file HDF5 generato contiene:

- `incident_energies`
- `generated_showers`
- `generated_layer_energies`
- `showers` come alias compatibile

## Metriche

Metriche numeriche:

- MSE su energia totale depositata
- MSE su `log1p(E_total)`
- MSE su `log1p(E_layers)`
- MAE sulle frazioni di energia per layer
- MAE sul numero di voxel attivi

Plot:

- `incident_vs_total_energy.png`
- `total_energy_hist.png`
- `layer_energy_fractions.png`
- `voxel_energy_log_hist.png`
- `active_voxels.png`

## Hardware Awareness

Il training normale usa `default.qubit`. Il design e' hardware-aware perche':

- `n_qubits <= 20`
- `n_layers_reservoir <= 15`
- circuito fisso, nessun parametro quantistico trainato
- gate semplici: `RX`, `RZ`, `CZ`

Training diretto su hardware reale e' intenzionalmente disabilitato: sarebbe troppo lento. Il passo successivo realistico e' precomputare feature reservoir su piccoli campioni shot-based o hardware e confrontarle con la simulazione.

## File Principali

- `loader.py`: HDF5, split layer, energia per layer, shape normalizzate, toy data
- `models/generative.py`: `EncoderQReservoirDecoder`, energy model, shape model, loss e sampling
- `train_generative.py`: training energia, training shape, generazione, metriche, output
- `reservoir.py`: reservoir PennyLane fisso standalone, utile come riferimento
- `tests/test_generative_smoke.py`: controlli minimi

## Limiti Del Prototipo

- Non compete con flows/diffusion.
- La geometria layer e' flat; non usa ancora eta/phi reali.
- Le shape sono generate con softmax, quindi non modellano esplicitamente occupancy discreta.
- Le chiamate PennyLane dentro PyTorch sono corrette ma lente per dataset grandi.
- Per studi seri serve caching delle feature, compressione geometrica e metriche fisiche piu' ricche.
