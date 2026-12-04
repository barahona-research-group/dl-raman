import tensorflow as tf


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


def COSINE(y_true, y_pred, eps=1e-7):
    y_true = tf.math.l2_normalize(y_true, axis=-1, epsilon=eps)
    y_pred = tf.math.l2_normalize(y_pred, axis=-1, epsilon=eps)

    cosine = tf.reduce_sum(y_true * y_pred, axis=-1)
    cosine = tf.clip_by_value(cosine, -1.0, 1.0)

    return tf.reduce_mean(1.0 - cosine)
