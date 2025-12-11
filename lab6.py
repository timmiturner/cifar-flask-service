from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Завантаження моделі (тепер файл .keras)
model = tf.keras.models.load_model('cifar_cnn_model.keras')
class_names = ['bird', 'dog', 'frog']

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'Сервіс класифікації CIFAR-10 готовий! Надсилай POST на /predict з зображенням.'})

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'немає файлу в запиті'}), 400
    
    file = request.files['file']
    try:
        # Обробка зображення
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        img = img.convert('RGB')  # на випадок RGBA або grayscale
        img = img.resize((32, 32))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # додаємо batch dimension

        # Передбачення
        predictions = model.predict(img_array)[0]
        predicted_idx = np.argmax(predictions)
        predicted_class = class_names[predicted_idx]
        confidence = float(predictions[predicted_idx])

        # JSON-відповідь
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence, 4),
            'probabilities': {
                class_names[i]: round(float(p), 4) for i, p in enumerate(predictions)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)