import json
import os
import time

import tensorflow as tf


def env_int(name, default):
    return int(os.environ.get(name, default))


def conv_bn_relu(x, filters, kernel_size, strides=1):
    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.ReLU()(x)


def bottleneck_block(x, filters, strides=1, projection=False):
    shortcut = x

    x = conv_bn_relu(x, filters, 1, strides=strides)
    x = conv_bn_relu(x, filters, 3, strides=1)

    x = tf.keras.layers.Conv2D(
        filters * 4,
        1,
        strides=1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)

    if projection:
        shortcut = tf.keras.layers.Conv2D(
            filters * 4,
            1,
            strides=strides,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    return tf.keras.layers.ReLU()(x)


def make_stage(x, filters, blocks, first_stride):
    x = bottleneck_block(x, filters, strides=first_stride, projection=True)
    for _ in range(1, blocks):
        x = bottleneck_block(x, filters, strides=1, projection=False)
    return x


def build_resnet50(input_shape, num_classes=1000):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(
        64,
        7,
        strides=2,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=3, strides=2, padding="same")(x)

    # ResNet50 layout:
    # conv2_x: 3 bottleneck blocks
    # conv3_x: 4 bottleneck blocks
    # conv4_x: 6 bottleneck blocks
    # conv5_x: 3 bottleneck blocks
    x = make_stage(x, 64, blocks=3, first_stride=1)
    x = make_stage(x, 128, blocks=4, first_stride=2)
    x = make_stage(x, 256, blocks=6, first_stride=2)
    x = make_stage(x, 512, blocks=3, first_stride=2)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name="ResNet50")


def make_synthetic_dataset(batch_size, num_classes, image_size):
    images = tf.random.uniform(
        shape=[batch_size, image_size, image_size, 3],
        minval=0,
        maxval=1,
        dtype=tf.float32,
    )

    labels = tf.random.uniform(
        shape=[batch_size],
        minval=0,
        maxval=num_classes,
        dtype=tf.int32,
    )

    ds = tf.data.Dataset.from_tensors((images, labels)).repeat()

    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.OFF
    )

    ds = ds.with_options(options)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds

def main():
    epochs = env_int("EPOCHS", 10)
    batch_size = env_int("BATCH_SIZE", 96)
    samples = env_int("SAMPLES", 30000)
    num_classes = env_int("NUM_CLASSES", 1000)
    image_size = env_int("IMAGE_SIZE", 96)

    steps_per_epoch = max(1, samples // batch_size)

    tf_config = json.loads(os.environ.get("TF_CONFIG", "{}"))

    print(json.dumps({
        "test": "tfjob_resnet50_cluster_training",
        "strategy": "MultiWorkerMirroredStrategy",
        "epochs": epochs,
        "batch_size_per_worker": batch_size,
        "samples": samples,
        "steps_per_epoch": steps_per_epoch,
        "num_classes": num_classes,
        "image_size": image_size,
        "tf_config": tf_config,
        "gpus": [str(x) for x in tf.config.list_physical_devices("GPU")],
    }, indent=2), flush=True)

    class JsonEpochLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            print(json.dumps({
                "event": "epoch_end",
                "epoch": epoch + 1,
                "loss": float(logs.get("loss", 0.0)),
                "accuracy": float(logs.get("accuracy", 0.0)),
            }, indent=2), flush=True)

    strategy = tf.distribute.MultiWorkerMirroredStrategy()

    start = time.time()

    with strategy.scope():
        model = build_resnet50(
            input_shape=(image_size, image_size, 3),
            num_classes=num_classes,
        )
        model.compile(
            optimizer=tf.keras.optimizers.SGD(
                learning_rate=0.1,
                momentum=0.9,
                nesterov=True,
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    model.summary()

    ds = make_synthetic_dataset(
        batch_size=batch_size,
        num_classes=num_classes,
        image_size=image_size,
    )

    history = model.fit(
        ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        verbose=1,
        callbacks=[JsonEpochLogger()],
    )

    elapsed = time.time() - start

    final_loss = history.history.get("loss", [None])[-1]
    final_acc = history.history.get("accuracy", [None])[-1]

    print(json.dumps({
        "status": "training_done",
        "final_loss": float(final_loss) if final_loss is not None else None,
        "final_accuracy": float(final_acc) if final_acc is not None else None,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "batch_size_per_worker": batch_size,
        "image_size": image_size,
        "elapsed_seconds": elapsed,
        "throughput_samples_per_second": samples * epochs / elapsed,
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()


