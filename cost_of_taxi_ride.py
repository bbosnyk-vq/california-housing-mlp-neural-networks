import numpy as np
import tensorflow as tf

km = np.array([1, 2, 5, 8, 10, 15, 20], dtype=float)
price = np.array([14, 18, 30, 42, 50, 70, 90], dtype=float)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)
model.fit(km, price, epochs=1000, verbose=0)
prediction = model.predict(np.array([12.0]), verbose=0)
print("Прогноз ціни для 12 км:", prediction[0][0])

w, b = model.layers[0].get_weights()
print(f"Тариф за км (w) = {w[0][0]:.2f}, посадка (b) = {b[0]:.2f}")