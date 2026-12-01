"""Explicit experimental presets; paths are supplied on the command line."""

PRESETS = {
    "gopro": dict(scale=1.89, epochs=250, lr=0.0002, weight_decay=0.001),
    "reblur": dict(scale=1.01, epochs=60, lr=0.0001, weight_decay=0.0001),
}
