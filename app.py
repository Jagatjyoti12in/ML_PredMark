from flask import Flask, render_template, request
import joblib
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load('model.pkl')

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    # Get value from form
    hours = float(request.form['hours'])

    # Convert into array
    input_data = np.array([[hours]])

    # Prediction
    prediction = model.predict(input_data)

    output = round(prediction[0], 2)

    return render_template(
        'index.html',
        prediction_text=f'Predicted Marks: {output}'
    )

# Run app
if __name__ == "__main__":
    app.run(debug=True)