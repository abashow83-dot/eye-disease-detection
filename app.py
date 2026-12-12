import os
import gradio as gr
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("Eye_Disease_Detection_Model.keras")

class_names = [
    "cataract",
    "diabetic_retinopathy",
    "glaucoma",
    "normal"
]

def predict_eye(image):
    image = tf.image.resize(image, (224, 224))
    image = tf.cast(image, tf.float32)
    image = tf.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)
    index = np.argmax(prediction[0])

    return {
        "Predicted Disease": class_names[index],
        "Confidence (%)": round(float(prediction[0][index]) * 100, 2)
    }

demo = gr.Interface(
    fn=predict_eye,
    inputs=gr.Image(type="numpy", label="Upload Retina (Fundus) Image"),
    outputs=gr.JSON(label="Prediction Result"),
    title="Eye Disease Detection System",
    description="AI-Based Eye Disease Classification"
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000)),
    head='<meta name="google-site-verification" content="WrEe4eINCsyGIppZuc12jx8F9xXzmi20SyA-A658ZgY" />'
)
