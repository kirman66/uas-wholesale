# Mengimpor library pandas untuk membaca dan mengolah data CSV
import pandas as pd
# Mengimpor fungsi train_test_split untuk membagi data jadi data latih dan data uji
from sklearn.model_selection import train_test_split
# Mengimpor algoritma Random Forest untuk klasifikasi
from sklearn.ensemble import RandomForestClassifier
# Mengimpor fungsi metrik evaluasi untuk mengukur seberapa bagus modelnya
from sklearn.metrics import accuracy_score, classification_report
# Mengimpor pickle untuk menyimpan model ke dalam file agar bisa dipakai ulang
import pickle

# 1. Memuat dataset dari file CSV ke dalam DataFrame
df = pd.read_csv("Wholesale customers data.csv")

# 2. Menentukan fitur (X) dan target (y)
# X = 6 kategori pengeluaran tahunan pelanggan sebagai input prediksi
X = df[["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]]
# y = Channel (1 = Horeca, 2 = Retail) sebagai target yang ingin diprediksi
y = df["Channel"]

# 3. Membagi data menjadi 80% data training dan 20% data testing
# random_state=42 supaya hasil pembagian datanya konsisten setiap kali dijalankan
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Membuat dan melatih model Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Menguji model menggunakan data testing dan menghitung metrik evaluasi
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)

# Mencetak hasil metrik ke terminal/konsol
print("=== HASIL EVALUASI MODEL ===")
print(f"Accuracy: {akurasi:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Horeca (1)", "Retail (2)"]))

# 6. Menyimpan model yang sudah dilatih ke file 'model.pkl'
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel berhasil disimpan ke 'model.pkl'!")
