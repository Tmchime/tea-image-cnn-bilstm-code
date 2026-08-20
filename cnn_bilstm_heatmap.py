"""Reproducible construction of 224 x 224 x 3 feature heatmaps and CNN-BiLSTM modelling."""

from pathlib import Path
import os
import random

import matplotlib
from matplotlib import colormaps
from matplotlib import image as mpl_image
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras import Model, layers


# -----------------------------------------------------------------------------
# 1. Reproducibility and data definitions
# -----------------------------------------------------------------------------
SEED = 2026
DATA_FILE = Path("classification_dataset.xlsx")
SAMPLE_ID_COLUMN = "SampleID"
LABEL_COLUMN = "Origin"
STATE_COLUMN = "State"
ORIENTATION_COLUMN = "Orientation"
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
N_CHANNELS = 3
CLIP_Z = 3.0

BASE_FEATURES = [
    "R", "G", "B", "CIE X", "CIE Y", "CIE Z",
    "Red", "Orange", "Yellow", "Green", "Blue", "Indigo", "Violet",
    "Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation", "ASM",
]
FULL_FEATURES = [
    f"{feature}-{state}"
    for state in ("dry", "wet")
    for feature in BASE_FEATURES
]

# The 24 state-specific variables retained by PLS-DA VIP screening (VIP > 1).
VIP_FEATURES = [
    "ASM-dry", "Energy-dry", "Violet-wet", "Correlation-dry",
    "Indigo-dry", "Violet-dry", "Contrast-wet", "Contrast-dry",
    "Green-dry", "Blue-dry", "Homogeneity-dry", "ASM-wet",
    "Energy-wet", "CIE Y-dry", "CIE X-dry", "CIE Z-dry",
    "Correlation-wet", "Dissimilarity-dry", "Indigo-wet", "B-dry",
    "G-dry", "R-dry", "Homogeneity-wet", "Dissimilarity-wet",
]


def set_reproducible_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_sample_level_features(path=DATA_FILE):
    """Return one row per biological sample with 38 ordered dry/wet features.

    Two input layouts are accepted. In long format, each row is one orientation
    of one state and the three orientations are averaged before dry/wet pivoting.
    In wide format, the workbook already contains one row per sample and the 38
    columns listed in FULL_FEATURES.
    """
    raw = pd.read_excel(path)
    long_required = {
        SAMPLE_ID_COLUMN, LABEL_COLUMN, STATE_COLUMN, ORIENTATION_COLUMN,
        *BASE_FEATURES,
    }

    if long_required.issubset(raw.columns):
        raw[STATE_COLUMN] = raw[STATE_COLUMN].astype(str).str.lower()
        if not set(raw[STATE_COLUMN]).issubset({"dry", "wet"}):
            raise ValueError("State must contain only 'dry' and 'wet'.")

        view_counts = raw.groupby(
            [SAMPLE_ID_COLUMN, LABEL_COLUMN, STATE_COLUMN]
        )[ORIENTATION_COLUMN].nunique()
        if not (view_counts == 3).all():
            raise ValueError("Each sample/state combination must contain three orientations.")

        averaged = raw.groupby(
            [SAMPLE_ID_COLUMN, LABEL_COLUMN, STATE_COLUMN], as_index=False
        )[BASE_FEATURES].mean()

        dry = averaged.loc[averaged[STATE_COLUMN] == "dry"].copy()
        wet = averaged.loc[averaged[STATE_COLUMN] == "wet"].copy()
        dry = dry.rename(columns={feature: f"{feature}-dry" for feature in BASE_FEATURES})
        wet = wet.rename(columns={feature: f"{feature}-wet" for feature in BASE_FEATURES})
        dry = dry.drop(columns=[STATE_COLUMN])
        wet = wet.drop(columns=[STATE_COLUMN])
        data = dry.merge(
            wet,
            on=[SAMPLE_ID_COLUMN, LABEL_COLUMN],
            how="inner",
            validate="one_to_one",
        )
    else:
        wide_required = {SAMPLE_ID_COLUMN, LABEL_COLUMN, *FULL_FEATURES}
        missing = sorted(wide_required.difference(raw.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        data = raw[[SAMPLE_ID_COLUMN, LABEL_COLUMN, *FULL_FEATURES]].copy()

    if data[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError("Each SampleID must represent one independent biological sample.")
    if data[FULL_FEATURES].isna().any().any():
        raise ValueError("The 38-feature matrix contains missing values.")
    return data


# -----------------------------------------------------------------------------
# 2. Sample-level 2 x 19 grid and 224 x 224 x 3 RGB heatmap construction
# -----------------------------------------------------------------------------
def feature_mask(selected_features=None):
    """Return a 2 x 19 mask while preserving the fixed dry/wet grid positions."""
    if selected_features is None:
        return np.ones((2, 19), dtype=np.float32)
    unknown = sorted(set(selected_features).difference(FULL_FEATURES))
    if unknown:
        raise ValueError(f"Unknown selected features: {unknown}")
    flat_mask = np.array(
        [feature in set(selected_features) for feature in FULL_FEATURES],
        dtype=np.float32,
    )
    return flat_mask.reshape(2, 19)


def vectors_to_rgb_heatmaps(z_vectors, selected_features=None):
    """Convert standardized 38-feature vectors into 224 x 224 x 3 RGB arrays.

    Rows of the native grid represent dry and wet states. Columns represent the
    fixed 19-feature order in BASE_FEATURES. For the VIP representation, the 24
    selected cells retain their standardized values and the other 14 cells are
    set to zero, which is the training-set mean after Z-score normalization.
    """
    z_vectors = np.asarray(z_vectors, dtype=np.float32)
    if z_vectors.ndim != 2 or z_vectors.shape[1] != 38:
        raise ValueError("Expected an n_samples x 38 standardized feature matrix.")

    grids = z_vectors.reshape(-1, 2, 19)
    grids = grids * feature_mask(selected_features)[None, :, :]
    grids = np.clip(grids, -CLIP_Z, CLIP_Z)
    scaled = (grids + CLIP_Z) / (2.0 * CLIP_Z)

    resized = tf.image.resize(
        scaled[..., None],
        size=(IMAGE_HEIGHT, IMAGE_WIDTH),
        method="bilinear",
        antialias=True,
    ).numpy()[..., 0]

    # The final dimension contains RGB color channels from one fixed colormap;
    # it does not represent the three feature families.
    rgb = colormaps["jet"](resized)[..., :3].astype(np.float32)
    if rgb.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH, N_CHANNELS):
        raise RuntimeError(f"Unexpected heatmap shape: {rgb.shape}")
    return rgb


def save_example_heatmap(rgb_image, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mpl_image.imsave(output_path, np.clip(rgb_image, 0.0, 1.0))


# -----------------------------------------------------------------------------
# 3. CNN-BiLSTM model
# -----------------------------------------------------------------------------
def build_cnn_bilstm(number_of_classes):
    inputs = layers.Input(
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, N_CHANNELS), name="heatmap_input"
    )
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1")(inputs)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)

    # The 56 image rows form the sequence dimension for the BiLSTM. Each time
    # step contains the 56 x 64 convolutional responses from one heatmap row.
    x = layers.Reshape((56, 56 * 64), name="cnn_to_sequence")(x)
    x = layers.Bidirectional(layers.LSTM(64), name="bilstm")(x)
    x = layers.Dense(128, activation="relu", name="dense128")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(number_of_classes, activation="softmax", name="class_output")(x)

    model = Model(inputs, outputs, name="CNN_BiLSTM_heatmap_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_holdout_model(X, y, selected_features, model_name):
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )

    scaler = StandardScaler().fit(X[train_indices])
    X_train_z = scaler.transform(X[train_indices])
    X_test_z = scaler.transform(X[test_indices])
    X_train_images = vectors_to_rgb_heatmaps(X_train_z, selected_features)
    X_test_images = vectors_to_rgb_heatmaps(X_test_z, selected_features)

    model = build_cnn_bilstm(number_of_classes=len(np.unique(y)))
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        mode="max",
        restore_best_weights=True,
    )
    history = model.fit(
        X_train_images,
        y[train_indices],
        validation_split=0.15,
        epochs=50,
        batch_size=32,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=2,
    )

    train_predictions = np.argmax(model.predict(X_train_images, verbose=0), axis=1)
    test_predictions = np.argmax(model.predict(X_test_images, verbose=0), axis=1)
    metrics = {
        "train_accuracy": accuracy_score(y[train_indices], train_predictions),
        "train_macro_f1": f1_score(y[train_indices], train_predictions, average="macro"),
        "test_accuracy": accuracy_score(y[test_indices], test_predictions),
        "test_macro_f1": f1_score(y[test_indices], test_predictions, average="macro"),
    }
    model.save(f"{model_name}.keras")
    return model, scaler, history, metrics, train_indices, test_indices


def stratified_five_fold_cv(X, y, selected_features):
    fold_metrics = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(X, y), 1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + fold)

        scaler = StandardScaler().fit(X[train_indices])
        train_images = vectors_to_rgb_heatmaps(
            scaler.transform(X[train_indices]), selected_features
        )
        validation_images = vectors_to_rgb_heatmaps(
            scaler.transform(X[validation_indices]), selected_features
        )

        model = build_cnn_bilstm(number_of_classes=len(np.unique(y)))
        model.fit(
            train_images,
            y[train_indices],
            validation_split=0.15,
            epochs=50,
            batch_size=32,
            shuffle=True,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    patience=5,
                    mode="max",
                    restore_best_weights=True,
                )
            ],
            verbose=0,
        )
        predictions = np.argmax(model.predict(validation_images, verbose=0), axis=1)
        fold_metrics.append(
            {
                "fold": fold,
                "accuracy": accuracy_score(y[validation_indices], predictions),
                "macro_f1": f1_score(
                    y[validation_indices], predictions, average="macro"
                ),
            }
        )
    return pd.DataFrame(fold_metrics)


def gradcam_feature_region_map(model, rgb_image, class_index=None):
    grad_model = Model(
        model.inputs,
        [model.get_layer("conv2").output, model.output],
    )
    image_batch = rgb_image[None, ...]
    with tf.GradientTape() as tape:
        convolution_output, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, convolution_output)
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    activation_map = tf.reduce_sum(convolution_output[0] * channel_weights, axis=-1)
    activation_map = tf.maximum(activation_map, 0)
    maximum = tf.reduce_max(activation_map)
    activation_map = tf.where(maximum > 0, activation_map / maximum, activation_map)
    return tf.image.resize(
        activation_map[..., None], (IMAGE_HEIGHT, IMAGE_WIDTH)
    ).numpy()[..., 0]


# -----------------------------------------------------------------------------
# 4. Explicit Python equivalents of helper names used in an earlier draft
# -----------------------------------------------------------------------------
def OptimizeBayeCl_CNNS1(opt, data_struct):
    """Backward-compatible Python adapter for the earlier helper name.

    This function replaces the former MATLAB-style helper name. It performs
    deterministic hold-out training using the same Python CNN-BiLSTM pipeline
    defined above and returns the trained model and metrics in ``data_struct``.
    No MATLAB runtime or proprietary helper function is required.
    """
    X = np.asarray(data_struct["X"], dtype=np.float32)
    y = np.asarray(data_struct["Y"])
    selected_features = data_struct.get("SelectedFeatures")
    model_name = str(opt.get("model_name", "cnn_bilstm_python"))
    model, scaler, history, metrics, train_indices, test_indices = train_holdout_model(
        X, y, selected_features=selected_features, model_name=model_name
    )
    data_struct["CNN"] = {"Net": model}
    data_struct["Scaler"] = scaler
    data_struct["History"] = history
    data_struct["Metrics"] = metrics
    data_struct["TrainIndices"] = train_indices
    data_struct["TestIndices"] = test_indices
    return opt, data_struct


def EvaluationData1(opt, data_struct, selected_features=None):
    """Evaluate a trained Python CNN-BiLSTM model on held-out data.

    The function is the explicit Python counterpart of the former
    ``EvaluationData1`` label and returns accuracy and macro-F1 metrics.
    """
    model = data_struct["CNN"]["Net"]
    scaler = data_struct["Scaler"]
    X = np.asarray(data_struct["X"], dtype=np.float32)
    y = np.asarray(data_struct["Y"])
    test_indices = np.asarray(data_struct["TestIndices"])
    images = vectors_to_rgb_heatmaps(scaler.transform(X[test_indices]), selected_features)
    predictions = np.argmax(model.predict(images, verbose=0), axis=1)
    metrics = {
        "accuracy": accuracy_score(y[test_indices], predictions),
        "macro_f1": f1_score(y[test_indices], predictions, average="macro"),
    }
    data_struct["EvaluationMetrics"] = metrics
    return opt, data_struct, predictions, metrics


# -----------------------------------------------------------------------------
# 5. Execute the full-feature and VIP-selected analyses
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    set_reproducible_seed()
    data = load_sample_level_features(DATA_FILE)
    X = data[FULL_FEATURES].to_numpy(dtype=np.float32)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data[LABEL_COLUMN].astype(str))

    full_model, full_scaler, full_history, full_metrics, _, _ = train_holdout_model(
        X, y, selected_features=None, model_name="cnn_bilstm_full_38"
    )
    vip_model, vip_scaler, vip_history, vip_metrics, _, _ = train_holdout_model(
        X, y, selected_features=VIP_FEATURES, model_name="cnn_bilstm_vip_24"
    )

    full_cv = stratified_five_fold_cv(X, y, selected_features=None)
    vip_cv = stratified_five_fold_cv(X, y, selected_features=VIP_FEATURES)
    full_cv.to_csv("cnn_bilstm_full_38_five_fold.csv", index=False)
    vip_cv.to_csv("cnn_bilstm_vip_24_five_fold.csv", index=False)

    print("Class order:", list(label_encoder.classes_))
    print("Full-feature holdout metrics:", full_metrics)
    print("VIP-selected holdout metrics:", vip_metrics)
    print("Full-feature five-fold mean +/- SD:\n", full_cv.agg(["mean", "std"]))
    print("VIP-selected five-fold mean +/- SD:\n", vip_cv.agg(["mean", "std"]))

    # Save one auditable example of each input representation.
    all_z = full_scaler.transform(X)
    save_example_heatmap(
        vectors_to_rgb_heatmaps(all_z[:1], None)[0],
        "example_full_38_heatmap.png",
    )
    save_example_heatmap(
        vectors_to_rgb_heatmaps(all_z[:1], VIP_FEATURES)[0],
        "example_vip_24_heatmap.png",
    )
