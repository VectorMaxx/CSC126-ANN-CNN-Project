import os
import math
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical


def ensure_directories():
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)


def show_grid(images_28x28, labels=None, title=None, n=20):
    n = min(n, len(images_28x28))
    num_cells = math.ceil(math.sqrt(n))

    plt.figure(figsize=(6, 6))
    if title:
        plt.suptitle(title)

    for i in range(n):
        plt.subplot(num_cells, num_cells, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.imshow(images_28x28[i], cmap=plt.cm.binary)

        if labels is not None:
            plt.xlabel(str(labels[i]))

    plt.tight_layout()
    plt.show()


def save_grid(images_28x28, labels=None, title=None, n=20, filename="plots/cnn_samples.png"):
    n = min(n, len(images_28x28))
    num_cells = math.ceil(math.sqrt(n))

    plt.figure(figsize=(6, 6))
    if title:
        plt.suptitle(title)

    for i in range(n):
        plt.subplot(num_cells, num_cells, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.imshow(images_28x28[i], cmap=plt.cm.binary)

        if labels is not None:
            plt.xlabel(str(labels[i]))

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_training_history(history, prefix="cnn"):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"{prefix.upper()} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/{prefix}_accuracy.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{prefix.upper()} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/{prefix}_loss.png")
    plt.close()


def preprocess_custom_image_cnn(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    coords = cv2.findNonZero(thresh)
    if coords is None:
        padded = np.zeros((28, 28), dtype=np.float32)
        return padded.reshape(1, 28, 28, 1), padded

    x, y, w, h = cv2.boundingRect(coords)
    digit = thresh[y:y + h, x:x + w]

    if w > h:
        new_w = 20
        new_h = max(1, int(round(h * (20 / w))))
    else:
        new_h = 20
        new_w = max(1, int(round(w * (20 / h))))

    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    box20 = np.zeros((20, 20), dtype=np.uint8)
    xoff = (20 - new_w) // 2
    yoff = (20 - new_h) // 2
    box20[yoff:yoff + new_h, xoff:xoff + new_w] = digit

    padded = np.zeros((28, 28), dtype=np.uint8)
    padded[4:24, 4:24] = box20

    padded = padded.astype("float32") / 255.0
    return padded.reshape(1, 28, 28, 1), padded


def load_dataset(csv_path="train.csv"):
    train_df = pd.read_csv(csv_path)

    y = train_df["label"].to_numpy()
    X = train_df.drop("label", axis=1).astype("float32").to_numpy()
    X = X / 255.0
    X = X.reshape(-1, 28, 28, 1)

    y_cat = to_categorical(y, num_classes=10)

    return X, y, y_cat


def build_cnn_model():
    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def evaluate_model(model, X_test, y_test_cat, y_test_raw, prefix="cnn"):
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n{prefix.upper()} Test Accuracy: {acc:.4f}")
    print(f"{prefix.upper()} Test Loss: {loss:.4f}")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_test_raw, y_pred)
    report = classification_report(y_test_raw, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    with open(f"results/{prefix}_metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"{prefix.upper()} Test Accuracy: {acc:.4f}\n")
        f.write(f"{prefix.upper()} Test Loss: {loss:.4f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n\nClassification Report:\n")
        f.write(report)

    return acc, loss


def predict_custom_images(model, folder_path="DATASETS_NUMBER", prefix="cnn"):
    if not os.path.exists(folder_path):
        print(f"\nFolder '{folder_path}' not found. Skipping custom image prediction.")
        return

    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    image_files.sort()

    if not image_files:
        print(f"\nNo image files found in '{folder_path}'.")
        return

    pred_list = []
    display_imgs = []
    display_labels = []

    for f in image_files:
        path = os.path.join(folder_path, f)
        x1, img28 = preprocess_custom_image_cnn(path)

        pred = model.predict(x1, verbose=0)
        digit = int(np.argmax(pred, axis=1)[0])

        pred_list.append((f, digit))
        display_imgs.append(img28)
        display_labels.append(f"Pred:{digit}")

    print("\nCustom Image Predictions:")
    for name, digit in pred_list:
        print(f"{name} -> {digit}")

    save_grid(
        display_imgs,
        labels=display_labels,
        title="CNN Custom Images (Preprocessed) + Predictions",
        n=min(16, len(display_imgs)),
        filename=f"plots/{prefix}_custom_predictions.png"
    )

    show_grid(
        display_imgs,
        labels=display_labels,
        title="CNN Custom Images (Preprocessed) + Predictions",
        n=min(16, len(display_imgs))
    )


def main():
    ensure_directories()

    X, y_raw, y_cat = load_dataset("train.csv")

    sample_imgs = X[:20].reshape(-1, 28, 28)
    show_grid(sample_imgs, labels=y_raw[:20], title="CNN Training Samples (MNIST CSV)", n=20)
    save_grid(sample_imgs, labels=y_raw[:20], title="CNN Training Samples (MNIST CSV)", n=20,
              filename="plots/cnn_training_samples.png")

    X_train, X_test, y_train_cat, y_test_cat, y_train_raw, y_test_raw = train_test_split(
        X, y_cat, y_raw, test_size=0.2, random_state=42, stratify=y_raw
    )

    classifier = build_cnn_model()
    classifier.summary()

    history = classifier.fit(
        X_train,
        y_train_cat,
        batch_size=128,
        epochs=10,
        validation_split=0.1,
        verbose=1
    )

    plot_training_history(history, prefix="cnn")

    evaluate_model(classifier, X_test, y_test_cat, y_test_raw, prefix="cnn")

    classifier.save("saved_models/cnn_model.h5")
    print("\nCNN model saved to: saved_models/cnn_model.h5")

    predict_custom_images(classifier, folder_path="DATASETS_NUMBER", prefix="cnn")


if __name__ == "__main__":
    main()