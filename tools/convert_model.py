"""Convert the trained Keras classifier to TFLite for the browser demo and sanity-check it.

Run on Linux (GitHub Actions: .github/workflows/convert-model.yml):
    python tools/convert_model.py

Writes web/model/yoga_pose.tflite and web/model/check.json.
"""
import glob
import json
import os

import keras
import numpy as np
import tensorflow as tf

CLASSES = ["natrajasana", "utkatasana", "vrikshasana"]  # flow_from_directory order (alphabetical)
OUT = "web/model"
os.makedirs(OUT, exist_ok=True)

model = keras.models.load_model("mobile_net_final.keras")
model.summary()

@tf.function(input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32)])
def serve(x):
    return model(x, training=False)


# Keras 3 Sequential models need an explicit input signature for conversion.
converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # half the size, same accuracy
tflite = converter.convert()
with open(f"{OUT}/yoga_pose.tflite", "wb") as f:
    f.write(tflite)

interp = tf.lite.Interpreter(model_content=tflite)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]


def load(path):
    img = keras.utils.load_img(path, target_size=(224, 224))
    return np.asarray(img, dtype=np.float32)[None] / 255.0  # same rescale as training


report = {"classes": CLASSES, "input": [int(d) for d in inp["shape"]], "per_class": {}, "agreement": 0, "total": 0}
agree = 0
total = 0
for idx, name in enumerate(CLASSES):
    files = sorted(glob.glob(f"dataset_image_with_pose/{name}_output/*.jpg"))
    correct = 0
    for p in files:
        x = load(p)
        k = model.predict(x, verbose=0)[0]
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        t = interp.get_tensor(out["index"])[0]
        correct += int(np.argmax(t) == idx)
        agree += int(np.argmax(t) == np.argmax(k))
        total += 1
    report["per_class"][name] = {"images": len(files), "correct": correct}
report["agreement"] = agree
report["total"] = total
report["size_bytes"] = len(tflite)
print(json.dumps(report, indent=2))
with open(f"{OUT}/check.json", "w") as f:
    json.dump(report, f, indent=2)
