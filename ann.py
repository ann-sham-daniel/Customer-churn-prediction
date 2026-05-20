# churn_ann.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load dataset ─────────────────────────────
df = pd.read_excel("Telco_customer_churn.xlsx")

print("Columns:", df.columns)
print("Shape:", df.shape)

# ── 2. Drop unnecessary columns ─────────────────
df.drop([
    'CustomerID','Count','Country','State','City','Zip Code',
    'Lat Long','Latitude','Longitude','Churn Label',
    'Churn Score','CLTV','Churn Reason'
], axis=1, inplace=True)

# Target column
y = df["Churn Value"]
X = df.drop("Churn Value", axis=1)

# ── 3. Encode categorical columns ───────────────
X = pd.get_dummies(X, drop_first=True)

# ── 4. Train-test split ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 5. Feature scaling ──────────────────────────
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ── 6. Handle class imbalance (SMOTE) ───────────
sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_train_bal))

# ── 7. Build ANN model ──────────────────────────
input_dim = X_train_bal.shape[1]

model = Sequential([
    Dense(64, activation="relu", input_dim=input_dim),
    BatchNormalization(),
    Dropout(0.3),

    Dense(32, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),

    Dense(16, activation="relu"),
    Dropout(0.1),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── 8. Callbacks ────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_auc", patience=10, restore_best_weights=True, mode="max"),
    ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5)
]

# ── 9. Train model ──────────────────────────────
history = model.fit(
    X_train_bal,
    y_train_bal,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── 10. Evaluate model ──────────────────────────
y_pred_prob = model.predict(X_test).ravel()
y_pred = (y_pred_prob >= 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("AUC-ROC:", roc_auc_score(y_test, y_pred_prob))

# ── 11. Plot results ────────────────────────────
fig, axes = plt.subplots(1,3,figsize=(16,5))

axes[0].plot(history.history["accuracy"], label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Accuracy over epochs")
axes[0].legend()

axes[1].plot(history.history["loss"],label="Train loss")
axes[1].plot(history.history["val_loss"],label="Val loss")
axes[1].set_title("Loss over epochs")
axes[1].legend()

cm = confusion_matrix(y_test,y_pred)
ConfusionMatrixDisplay(cm,display_labels=["Stayed","Churned"]).plot(ax=axes[2],colorbar=False)

plt.tight_layout()
plt.savefig("churn_results.png")
plt.show()

# ROC Curve
fpr,tpr,_ = roc_curve(y_test,y_pred_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr,tpr,label=f"AUC={roc_auc_score(y_test,y_pred_prob):.3f}")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.show()

# ── 12. Save model ──────────────────────────────
model.save("churn_ann_model.h5")

print("Model saved successfully.")