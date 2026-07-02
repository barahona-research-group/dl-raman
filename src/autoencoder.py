import numpy as np
import tensorflow as tf
import scipy.linalg as splin

from . import utils


def _soft_rectified_tanh(x, gamma=10.0):
    return (1 / gamma) * tf.math.log(1 + tf.math.exp(gamma * tf.keras.activations.tanh(x)))


cos = tf.losses.CosineSimilarity()
mse = tf.losses.MeanSquaredError()


def SAD(y_true, y_pred):
    sad_loss = tf.math.acos(-1*cos(y_true, y_pred))
    
    return sad_loss


def MSE_SAD(beta1=0.5, beta2=1):

    def mse_sad(y_true, y_pred):
    
        mse_loss = mse(y_true, y_pred)
        sad_loss = tf.math.acos(-1*cos(y_true, y_pred))
        
        return beta1*mse_loss + beta2*sad_loss

    return mse_sad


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

    
    def _encode(self, input_x):
        x = tf.expand_dims(input_x, axis=-1)

        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_outputs.append(conv_layer(x))

        x = self.concat(conv_outputs)
        x = self.linear_dim_reduce(x)
        x = tf.squeeze(x, axis=-1)

        
        # x = tf.keras.layers.Add()([input_x, x])
        
        x = self.ffn_layers(x)
        
        x = self.bottleneck_layer(x)

        return x

    def predict_abundances(self, data):
        return self._encode(data)

    def _initialise_endmembers(self, endmembers):
        endmembers = np.array(endmembers)
        self.linear_decoder_layer.build(input_shape=(None, endmembers.shape[0]))
        weigths = [endmembers, self.linear_decoder_layer.get_weights()[1]] if len(self.linear_decoder_layer.get_weights())>1 else [endmembers]
        self.linear_decoder_layer.set_weights(weigths)

    def predict_endmembers(self):
        return self.linear_decoder_layer.trainable_variables[0].numpy()

    def _decode(self, x):
        return self.linear_decoder_layer(x)

    def call(self, x):
        z = self._encode(x)
        x_hat = self._decode(z)

        return x_hat


class ConvUnmixingAE:
    def apply(self, raman_objects, *, num_endmembers, use_bias=False, loss=SAD, batch_size=32, epochs=5, vca_init=False, seed=None, learning_rate=0.001, learning_rate_decay=False, verbose=0, return_endmember_init=False):
        if not isinstance(raman_objects, list):
            raman_objects = [raman_objects]

        flat_spectral_data = [_as_2d_spectral_data(v.flat.spectral_data) for v in raman_objects]
        spectral_data_concat = np.concatenate(flat_spectral_data)

        input_dim = len(raman_objects[0].spectral_axis)
        
        utils.set_seed(seed)

        # create the model
        model = ConvUnmixingAEModel(input_dim, num_endmembers, use_bias=use_bias)

        if learning_rate_decay:
            steps_per_epoch = len(spectral_data_concat) / batch_size
            decay_epochs = 1
            learning_rate = tf.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=learning_rate,
                decay_steps=steps_per_epoch * decay_epochs,
                decay_rate=0.9,
                staircase=True
            )
        
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss=loss)

        if vca_init:
            endmember_init = _vca(spectral_data_concat, num_endmembers)
        
            model._initialise_endmembers(endmember_init)
        
        # fit the model
        model.fit(spectral_data_concat, spectral_data_concat, epochs=epochs, verbose=verbose, batch_size=batch_size, shuffle=True)

        # model.summary()

        # get endmembers
        endmembers = model.predict_endmembers()

        # get abundances
        abundance_maps = []
        for scan, flat_data in zip(raman_objects, flat_spectral_data):
            spectral_dataset = tf.data.Dataset.from_tensor_slices(flat_data).batch(batch_size)

            predictions = []
            for batch in spectral_dataset:
                batch_predictions = model.predict_abundances(batch)
                predictions.append(batch_predictions)

            # If needed, concatenate the predictions into one array
            predictions = np.concatenate(predictions, axis=0)

            abundances = predictions.reshape(list(scan.shape) + [-1])

            # move channels to the last axis to comply with ramanspy unmixing
            abundances = np.moveaxis(abundances, -1, 0)

            abundance_maps.append(abundances)

        if return_endmember_init:
            return abundance_maps, endmembers, endmember_init

        return abundance_maps, endmembers


def _as_2d_spectral_data(data):
    data = np.asarray(data)
    if data.ndim == 1:
        return data.reshape(1, -1)
    return data


def _vca(data, n_endmembers, *, snr_input=0):
    """
    Copyright 2018 Adrien Lagrange

    Licensed under the Apache License, Version 2.0.

    Source code available at: https://github.com/Laadr/VCA

    Changes:
    - sp -> np;
    - removed comments;
    - removed semicolons at the end of lines;
    - removed verbose option and print statements;
    - renamed some variables;
    - only return endmembers;
    """
    # Transpose data to comply with code
    data = data.T

    N = data.shape[1]

    # Estimate SNR
    # ------------
    if snr_input == 0:
        data_mean = np.mean(data, axis=1, keepdims=True)
        data_centered = data - data_mean  # data with zero-mean
        Ud = splin.svd(np.dot(data_centered, data_centered.T) / float(N))[0][:, :n_endmembers]
        x_p = np.dot(Ud.T, data_centered)

        P_y = np.sum(data ** 2) / float(N)
        P_x = np.sum(x_p ** 2) / float(N) + np.sum(data_mean ** 2)
        SNR = 10 * np.log10((P_x - n_endmembers / data.shape[0] * P_y) / (P_y - P_x))
    else:
        SNR = snr_input

    SNR_th = 15 + 10 * np.log10(n_endmembers)

    # Projection to n_endmembers-1 subspace if SNR < SNR_th; else, no projective projection
    # -------------------------------------------------------------------------------------
    if SNR < SNR_th:
        d = n_endmembers - 1
        if snr_input == 0:
            Ud = Ud[:, :d]
        else:
            data_mean = np.mean(data, axis=1, keepdims=True)
            data_centered = data - data_mean

            Ud = splin.svd(np.dot(data_centered, data_centered.T) / float(N))[0][:, :d]  # computes the p-projection matrix
            x_p = np.dot(Ud.T, data_centered)

        Yp = np.dot(Ud, x_p[:d, :]) + data_mean

        x = x_p[:d, :]
        c = np.amax(np.sum(x ** 2, axis=0)) ** 0.5
        y = np.vstack((x, c * np.ones((1, N))))
    else:
        d = n_endmembers
        Ud = splin.svd(np.dot(data, data.T) / float(N))[0][:, :d]

        x_p = np.dot(Ud.T, data)
        Yp = np.dot(Ud, x_p[:d, :])

        x = np.dot(Ud.T, data)
        u = np.mean(x, axis=1, keepdims=True)
        y = x / np.dot(u.T, x)

    # VCA algorithm
    # -------------
    indice = np.zeros((n_endmembers), dtype=int)
    A = np.zeros((n_endmembers, n_endmembers))
    A[-1, 0] = 1

    for i in range(n_endmembers):
        w = np.random.rand(n_endmembers, 1)
        f = w - np.dot(A, np.dot(splin.pinv(A), w))
        f = f / splin.norm(f)

        v = np.dot(f.T, y)

        indice[i] = np.argmax(np.absolute(v))
        A[:, i] = y[:, indice[i]]

    Ae = Yp[:, indice]

    return Ae.T
