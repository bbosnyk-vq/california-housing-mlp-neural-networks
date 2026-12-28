import pickle
import numpy as np
import matplotlib.pyplot as plt

with open('wyniki_treningu.pkl', 'rb') as f:
    dane = pickle.load(f)

histories = dane['histories']
results_df = dane['results_df']
y_test = dane['y_test']
predictions = dane['predictions']

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, hist) in zip(axes, histories.items()):
    ax.plot(hist['loss'], label='Zbiór treningowy (loss)', linewidth=2)
    ax.plot(hist['val_loss'], label='Zbiór walidacyjny (val_loss)', linewidth=2)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Epoka')
    ax.set_ylabel('MSE')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('wykres_1_krzywe_uczenia.png', dpi=300)
plt.close()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

labels = ['Model 1\n(13-32-1)', 'Model 2\n(13-64-32-1)', 'Model 3\n(13-128-64-32-1)', 'Referencja\n(średnia)']
mae_vals = list(results_df['MAE (USD)']) + [90606.85]
rmse_vals = list(results_df['RMSE (USD)']) + [114485.64]
r2_vals = list(results_df['R2']) + [0.0]

x = np.arange(len(labels))
width = 0.35

ax1.bar(x - width/2, mae_vals, width, label='MAE (USD)', color='#2E5597')
ax1.bar(x + width/2, rmse_vals, width, label='RMSE (USD)', color='#6BAED6')
ax1.set_title('Porównanie błędów MAE i RMSE', fontsize=11, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylabel('Błąd (USD)')
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.legend()

colors_r2 = ['#D9534F' if v < 0 else '#2E5597' for v in r2_vals]
ax2.bar(x, r2_vals, color=colors_r2, width=0.5)
ax2.axhline(0, color='black', linewidth=1)
ax2.set_title('Porównanie współczynnika determinacji R²', fontsize=11, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylabel('Wartość R²')
ax2.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('wykres_2_porownanie_metryk.png', dpi=300)
plt.close()

best_pred = predictions['Model 3 (13-128-64-32-1)']

plt.figure(figsize=(7.5, 6))
plt.scatter(y_test, best_pred, alpha=0.25, s=12, color='#2E5597', label='Obserwacje testowe')
plt.plot([0, 520000], [0, 520000], 'r--', linewidth=2, label='Idealne dopasowanie (y = x)')
plt.axvline(500001, color='gray', linestyle=':', linewidth=1.5, label='Górny limit zbioru (500 001 USD)')
plt.title('Wartości rzeczywiste vs. przewidywane – Model 3 (13-128-64-32-1)', fontsize=11, fontweight='bold')
plt.xlabel('Wartość rzeczywista median_house_value (USD)')
plt.ylabel('Wartość przewidywana przez sieć (USD)')
plt.xlim(0, 530000)
plt.ylim(0, 530000)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

plt.tight_layout()
plt.savefig('wykres_3_rzeczywiste_vs_przewidywane.png', dpi=300)
plt.close()
print("Wygenerowano wszystkie 3 wykresy PNG")