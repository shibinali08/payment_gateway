import pandas as pd

# Load the dataset
df = pd.read_csv("creditcard.csv")

# See what it looks like
print(df.shape)       # (284807, 31)
print(df.head())      # first 5 rows
print(df['Class'].value_counts())
# 0 = legit (284315 rows)
# 1 = fraud (492 rows)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Separate features (X) from label (y)
X = df.drop('Class', axis=1).values
y = df['Class'].values

# Scale the Amount and Time columns
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for CNN: (samples, features, 1)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout
)

model = Sequential([
    # Conv layer — finds patterns
    Conv1D(32, kernel_size=3, activation='relu',
           input_shape=(30, 1)),
    MaxPooling1D(pool_size=2),

    # Second conv layer — deeper patterns
    Conv1D(64, kernel_size=3, activation='relu'),
    Flatten(),

    # Dense layers — make the decision
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  # output: 0.0–1.0
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

from sklearn.utils import class_weight
import numpy as np

# Handle class imbalance — give fraud cases more weight
weights = class_weight.compute_class_weight(
    'balanced', classes=np.unique(y_train), y=y_train
)
class_weights = {0: weights[0], 1: weights[1]}

# Train the model
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    class_weight=class_weights,
    validation_split=0.1
)

# Save it so FastAPI can load it
model.save("fraud_model.h5")
print("Model saved!")
