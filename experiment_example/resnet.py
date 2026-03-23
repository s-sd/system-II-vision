import tensorflow as tf
from tensorflow.keras import layers, Model


def bottleneck_block(x, filters, stride=1, projection=False):
    shortcut = x

    # 1x1
    x = layers.Conv2D(filters, 1, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 3x3
    x = layers.Conv2D(filters, 3, strides=stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 1x1
    x = layers.Conv2D(filters * 4, 1, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)

    # Match dimensions if needed
    if projection:
        shortcut = layers.Conv2D(filters * 4, 1, strides=stride, padding="same")(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)

    return x


def get_resnet38(image_shape=(256, 256, 1), label_shape=(256, 256, 1)):
    image_input = layers.Input(shape=image_shape, name="image_input")
    label_input = layers.Input(shape=label_shape, name="label_input")

    # two branches merged at input
    x = layers.Concatenate(axis=-1)([image_input, label_input])

    # Initial conv
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 12 bottleneck blocks → ~38 layers total
    config = [(2, 32), (3, 64), (4, 128), (3, 256)]

    for stage_idx, (num_blocks, filters) in enumerate(config):
        for block_idx in range(num_blocks):
            stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
            projection = (block_idx == 0)
            x = bottleneck_block(x, filters, stride=stride, projection=projection)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return Model([image_input, label_input], outputs, name="SimpleResNet38")