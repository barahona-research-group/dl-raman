import numpy as np
import tensorflow as tf
import time
from pathlib import Path

from . import utils
from . import losses
from .vca import _vca
from .spectral_data import measured_spectra, abundance_map


def _soft_rectified_tanh(x, gamma=10.0):
    return (1 / gamma) * tf.math.log(1 + tf.math.exp(gamma * tf.keras.activations.tanh(x)))


class ConvUnmixingAEModel(tf.keras.Model):
    def __init__(self, input_dim, bottleneck_dim, use_bias):
        super(ConvUnmixingAEModel, self).__init__()
        
        
        kernel_sizes=[5, 10, 15, 20]
        num_filters=[32, 32, 32, 32]
        encoder_hidden_dims=[256, 128, 64, 32]

        
        # ENCODER
        self.conv_layers = []
        for kernel_size, num_filter in zip(kernel_sizes, num_filters):
            conv_block = tf.keras.models.Sequential([
                tf.keras.layers.Conv1D(num_filter, kernel_size=kernel_size, padding='same', activation='relu', kernel_initializer=tf.keras.initializers.HeNormal()),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.2)
            ])
            self.conv_layers.append(conv_block)

        self.concat = tf.keras.layers.Concatenate(axis=-1)
        self.linear_dim_reduce = tf.keras.layers.Dense(1)

        
        # ENCODER
        self.ffn_layers = tf.keras.models.Sequential()
        for dim in encoder_hidden_dims:
            self.ffn_layers.add(tf.keras.layers.Dense(dim, activation='relu', kernel_initializer=tf.keras.initializers.HeNormal()))
            self.ffn_layers.add(tf.keras.layers.BatchNormalization())
            self.ffn_layers.add(tf.keras.layers.Dropout(0.5))
    
        self.bottleneck_layer = tf.keras.layers.Dense(bottleneck_dim, activation=_soft_rectified_tanh)


        # DECODER
        self.linear_decoder_layer = tf.keras.layers.Dense(input_dim, activation='linear', kernel_constraint=tf.keras.constraints.NonNeg(), use_bias=use_bias)

    
    def _encode(self, input_x, training=None):
        x = tf.expand_dims(input_x, axis=-1)

        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_outputs.append(conv_layer(x, training=training))

        x = self.concat(conv_outputs)
        x = self.linear_dim_reduce(x)
        x = tf.squeeze(x, axis=-1)

        
        # x = tf.keras.layers.Add()([input_x, x])
        
        x = self.ffn_layers(x, training=training)
        
        x = self.bottleneck_layer(x)

        return x

    def predict_abundances(self, data):
        return self._encode(data, training=False)

    def _initialise_endmembers(self, endmembers):
        endmembers = np.array(endmembers)
        self.linear_decoder_layer.build(input_shape=(None, endmembers.shape[0]))
        weigths = [endmembers, self.linear_decoder_layer.get_weights()[1]] if len(self.linear_decoder_layer.get_weights())>1 else [endmembers]
        self.linear_decoder_layer.set_weights(weigths)

    def predict_endmembers(self):
        return self.linear_decoder_layer.trainable_variables[0].numpy()

    def _decode(self, x):
        return self.linear_decoder_layer(x)

    def call(self, x, training=None):
        z = self._encode(x, training=training)
        x_hat = self._decode(z)

        return x_hat


class ConvUnmixingAE:
    def apply(self, raman_objects, *, num_endmembers, use_bias=False, loss=losses.SAD, batch_size=32, epochs=5, vca_init=False, max_vca_spectra=100_000, seed=None, learning_rate=0.001, learning_rate_decay=False, verbose=0, return_endmember_init=False, inference_batch_size=256, model_path=None, checkpoint_path=None, progress=None, result_callback=None):
        if not isinstance(raman_objects, list):
            raman_objects = [raman_objects]

        flat_spectral_data = [measured_spectra(v) for v in raman_objects]
        batches = _SpectralBatches(flat_spectral_data, batch_size, seed)

        input_dim = len(raman_objects[0].spectral_axis)
        
        utils.set_seed(seed)

        # create the model
        model = ConvUnmixingAEModel(input_dim, num_endmembers, use_bias=use_bias)
        endmember_init = None

        def report(message, current=None, total=None, *, log=True):
            if log:
                print(message, flush=True)
            if progress is not None:
                progress(message, current, total)

        if learning_rate_decay:
            steps_per_epoch = len(batches)
            decay_epochs = 1
            learning_rate = tf.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=learning_rate,
                decay_steps=steps_per_epoch * decay_epochs,
                decay_rate=0.9,
                staircase=True
            )
        
        if not model_path:
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss=loss)

        if model_path:
            report("Loading trained model; skipping training.")
            model(tf.zeros((1, input_dim), dtype=tf.float32), training=False)
            model.load_weights(str(model_path))
        elif vca_init:
            report("Initializing endmembers with VCA...")
            total_spectra = int(batches.offsets[-1])
            count = min(max_vca_spectra or total_spectra, total_spectra)
            indices = np.sort(np.random.default_rng(seed).choice(total_spectra, count, replace=False))
            vca_data = batches.take(indices)
            if len(vca_data) < num_endmembers:
                raise ValueError(
                    "VCA initialization requires at least as many spectra as endmembers."
                )
            if len(vca_data) < total_spectra:
                print(
                    f"Using a seeded sample of {len(vca_data):,} out of "
                    f"{total_spectra:,} spectra for VCA initialization."
                )
            endmember_init = _vca(vca_data, num_endmembers)
        
            model._initialise_endmembers(endmember_init)
            del vca_data
        
        if not model_path:
            report(f"Preparing training: {batches.offsets[-1]:,} spectra, {len(batches):,} batches per epoch.")
            callbacks = [_TrainingProgress(report, epochs, len(batches))] if progress else []
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                callbacks.extend([
                    tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), save_weights_only=True),
                    tf.keras.callbacks.CSVLogger(str(Path(checkpoint_path).with_name("training.csv"))),
                ])
            model.fit(batches, epochs=epochs, verbose=verbose, shuffle=False, callbacks=callbacks)
        if checkpoint_path:
            model.save_weights(str(checkpoint_path))
            report(f"Trained model saved: {checkpoint_path}")
        del batches

        # get endmembers
        endmembers = model.predict_endmembers()

        @tf.function(input_signature=[tf.TensorSpec((None, input_dim), tf.float32)])
        def predict(batch):
            return model.predict_abundances(batch)

        # get abundances
        abundance_maps = []
        for index, (scan, flat_data) in enumerate(zip(raman_objects, flat_spectral_data)):
            report(f"Predicting abundances: file {index + 1}/{len(raman_objects)}.", 0, len(flat_data))
            predictions = np.empty((len(flat_data), num_endmembers), dtype=np.float32)
            last_update = time.monotonic()
            for start in range(0, len(flat_data), inference_batch_size):
                stop = min(start + inference_batch_size, len(flat_data))
                predictions[start:stop] = predict(np.asarray(flat_data[start:stop], dtype=np.float32)).numpy()
                if time.monotonic() - last_update >= 1 or stop == len(flat_data):
                    report(f"Predicting abundances: file {index + 1}/{len(raman_objects)}, {stop:,}/{len(flat_data):,} spectra.", stop, len(flat_data), log=False)
                    last_update = time.monotonic()

            abundances = abundance_map(scan, predictions)

            if result_callback:
                result_callback(index, abundances, endmembers)
            else:
                abundance_maps.append(abundances)

        if return_endmember_init:
            return abundance_maps, endmembers, endmember_init

        return abundance_maps, endmembers


class _SpectralBatches(tf.keras.utils.Sequence):
    """Shuffle spectra across files without allocating a combined spectral array."""

    def __init__(self, arrays, batch_size, seed=None):
        super().__init__()
        self.arrays = arrays
        self.batch_size = batch_size
        self.offsets = np.cumsum([0] + [len(array) for array in arrays])
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(self.offsets[-1])
        self.on_epoch_end()

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def take(self, indices):
        batch = np.empty((len(indices), self.arrays[0].shape[-1]), dtype=np.float32)
        file_indices = np.searchsorted(self.offsets[1:], indices, side="right")
        for file_index in np.unique(file_indices):
            mask = file_indices == file_index
            batch[mask] = self.arrays[file_index][indices[mask] - self.offsets[file_index]]
        return batch

    def __getitem__(self, index):
        batch = self.take(self.indices[index * self.batch_size:(index + 1) * self.batch_size])
        return batch, batch

    def on_epoch_end(self):
        self.rng.shuffle(self.indices)


class _TrainingProgress(tf.keras.callbacks.Callback):
    def __init__(self, report, epochs, steps):
        super().__init__()
        self.report, self.epochs, self.steps = report, epochs, steps

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch
        self.started = self.last_update = time.monotonic()
        self.report(f"Training epoch {epoch + 1}/{self.epochs}...", 0, self.steps)

    def on_train_batch_end(self, batch, logs=None):
        now = time.monotonic()
        if now - self.last_update >= 1:
            remaining = (now - self.started) / (batch + 1) * (self.steps - batch - 1)
            self.report(f"Epoch {self.epoch + 1}/{self.epochs}: batch {batch + 1:,}/{self.steps:,}, loss {(logs or {}).get('loss', 0):.5g}, epoch ETA {remaining:.0f}s.", batch + 1, self.steps, log=False)
            self.last_update = now

    def on_epoch_end(self, epoch, logs=None):
        self.report(f"Epoch {epoch + 1}/{self.epochs} complete: loss {(logs or {}).get('loss', 0):.5g}.", self.steps, self.steps)
