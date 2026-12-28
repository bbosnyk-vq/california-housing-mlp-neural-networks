import pickle  
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

tf.random.set_seed(42)
np.random.seed(42)

X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').squeeze()
y_test = pd.read_csv('y_test.csv').squeeze()

models_dict = {
    "Model 1 (13-32-1)": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(13,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear')
    ]),
    "Model 2 (13-64-32-1)": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(13,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear')
    ]),
    "Model 3 (13-128-64-32-1)": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(13,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear')
    ])
}

results = []
histories = {}   
predictions = {} 

for name, model in models_dict.items():
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mse'
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=300,
        batch_size=128,
        callbacks=[early_stop],
        verbose=0
    )
    
    y_pred = model.predict(X_test, verbose=0).flatten()
    
    histories[name] = history.history  
    predictions[name] = y_pred         
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    epochs_ran = len(history.history['loss'])
    
    results.append({
        "Model": name,
        "Epoki": epochs_ran,
        "MAE (USD)": round(mae, 2),
        "RMSE (USD)": round(rmse, 2),
        "R2": round(r2, 4)
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))


with open('wyniki_treningu.pkl', 'wb') as f:
    pickle.dump({
        'histories': histories,
        'results_df': results_df,
        'y_test': y_test.values,
        'predictions': predictions
    }, f)