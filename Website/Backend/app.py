import os
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)  # Looks for templates in a 'templates' subfolder

# Configuration
UPLOAD_FOLDER = 'uploads'  # Will be created inside backend_folder
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"Created folder: {UPLOAD_FOLDER}")

# Load the trained model
MODEL_PATH = 'Classification_Model.h5'  # Ensure this is in backend_folder
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model '{MODEL_PATH}' loaded successfully.")
    else:
        print(f"Error: Model file not found at '{MODEL_PATH}'. Place your .h5 file here.")
except Exception as e:
    print(f"Error loading model: {e}")
    # Keep model as None, so endpoints can report the issue

# Define class names (MUST match the order from your model's training)
# Based on alphabetical sorting of ['WangDataa', 'SanzalSima', 'Bhihilifa'] by flow_from_directory
CLASS_NAMES = ['Bhihilifa', 'SanzalSima', 'WangDataa']
IMG_HEIGHT, IMG_WIDTH = 128, 128 # Match your model's input size

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Loads and preprocesses the image for the model."""
    try:
        img = Image.open(image_path).convert('RGB') # Ensure 3 channels
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = np.array(img)
        img_array = img_array / 255.0  # Rescale pixel values
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension (1, 128, 128, 3)
        return img_array
    except Exception as e:
        print(f"Error preprocessing image '{image_path}': {e}")
        return None

@app.route('/', methods=['GET'])
def home():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload and returns model prediction."""
    if model is None:
        return jsonify({'error': 'Model is not loaded. Please check server logs.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename) # Sanitize filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(filepath)
        except Exception as e:
            print(f"Error saving file '{filepath}': {e}")
            return jsonify({'error': f'Failed to save file: {str(e)}'}), 500

        processed_image = preprocess_image(filepath)
        
        # Optional: Clean up the uploaded file immediately after processing
        # try:
        #     os.remove(filepath)
        # except Exception as e:
        #     print(f"Error removing uploaded file '{filepath}': {e}")

        if processed_image is None:
            return jsonify({'error': 'Failed to preprocess image'}), 500

        try:
            predictions = model.predict(processed_image)
            predicted_class_index = np.argmax(predictions[0])
            predicted_class_name = CLASS_NAMES[predicted_class_index]
            confidence = float(predictions[0][predicted_class_index]) * 100  # As percentage

            return jsonify({
                'prediction': predicted_class_name,
                'confidence': f'{confidence:.2f}%'
            })
        except Exception as e:
            print(f"Error during prediction: {e}")
            return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    else:
        return jsonify({'error': 'File type not allowed. Allowed types: png, jpg, jpeg'}), 400

if __name__ == '__main__':
    print("Starting Flask app...")
    # For development server:
    app.run(debug=True) 
    # For a more production-ready setup, you'd use a WSGI server like Gunicorn or Waitress.
    # Example with Waitress: waitress-serve --host 0.0.0.0 --port 5000 app:app