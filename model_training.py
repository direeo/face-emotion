import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# Adjust dataset path to your folder name
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "archive")  # 'archive' contains train/ and test/
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

def main():
    print("🚀 Loading dataset from:", DATA_DIR)

    # Data generators
    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(48, 48),
        batch_size=64,
        color_mode='grayscale',
        class_mode='categorical'
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(48, 48),
        batch_size=64,
        color_mode='grayscale',
        class_mode='categorical'
    )

    print("✅ Dataset loaded. Building model...")

    # Model definition
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(48, 48, 1)),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(7, activation='softmax')  # FER2013 has 7 emotion classes
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    print("🧠 Training model...")
    model.fit(train_generator, epochs=20, validation_data=test_generator)

    print("💾 Saving model as face_emotionModel.h5 ...")
    model.save("face_emotionModel.h5")
    print("✅ Training complete and model saved!")

if __name__ == "__main__":
    print("🚀 Starting model_training.py ...")
    main()
    print("✅ Script finished running.")
