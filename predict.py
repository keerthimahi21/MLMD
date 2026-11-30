#predict.py
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer

#STEP 1: Load the saved model
def load_model(model_path="best_model.joblib"):
    model = joblib.load(model_path)
    return model

#STEP 2: Create a reusable prediction function
def make_prediction(model, input_data):
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)
    result = "Malignant" if prediction[0] == 0 else "Benign"
    return {
        "prediction": result,
        "probabilities": {
            "malignant": probabilities[0][0],
            "benign": probabilities[0][1]
        }
    }

#STEP 3: Run a sample prediction when executed directly
if __name__ == "__main__":
    # Note: Ensure 'best_model.joblib' exists or handle the file loading gracefully.
    try:
        model = load_model()
    except FileNotFoundError:
        # Dummy training or fallback if file doesn't exist yet
        from sklearn.ensemble import RandomForestClassifier
        data = load_breast_cancer()
        fallback_model = RandomForestClassifier(random_state=42)
        fallback_model.fit(data.data, data.target)
        model = fallback_model
        print("Using fallback model as 'best_model.joblib' was not found.")

    data = load_breast_cancer()
    feature_names = data.feature_names
    sample_input = dict(zip(feature_names, data.data[0]))

    #Modify a few values for demonstration
    sample_input["mean radius"] = 15.0
    sample_input["mean texture"] = 18.0
    sample_input["mean perimeter"] = 100.0
    
    input_df = pd.DataFrame(
        [sample_input],
        columns=feature_names
    )
    
    output = make_prediction(model, input_df)
    print("Model loaded successfully!")
    print("\nPrediction:", output["prediction"])
    print("\nPrediction Probabilities:")
    print("Malignant:", output["probabilities"]["malignant"])
    print("Benign:", output["probabilities"]["benign"])
