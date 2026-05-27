from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
import yaml
import pickle
import json
from src.pipeline.prediction_pipeline import preprocess_input

app = FastAPI()

# load config

with open("src/config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# load model

with open(config["artifacts"]["model_path"], "rb") as f:
    model = pickle.load(f)

# load features column

with open(config["artifacts"]["features_path"], "r") as f:
    features_cols = json.load(f)



class LoanApplication(BaseModel):
    person_age: float
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: float

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict(application: LoanApplication):

    """
    In FastAPI, model_dump() is a method provided by Pydantic models (which FastAPI uses for data validation) that converts a model instance into a standard Python dictionary
    """
    df = pd.DataFrame([application.model_dump()])

    # translator the preprocess step after getting the raw values from the client
    processed = preprocess_input(df, features_cols)

    # prediction step

    prob_of_default = float((model.predict_proba(processed)[:,1][0]))

    rounded_prob = round(prob_of_default,3)

    predictions = int(model.predict(processed)[0])

    # df['prediction'] = predictions

    # df['default_probability'] = prob_of_default

    # for i, (pred, prob) in enumerate(zip(predictions, prob_of_default)):
    #     status = "WILL DEFAULT" if pred == 1 else "WILL NOT DEFAULT"

    if predictions == 1:
        status = "WILL DEFAULT"
    else:
        status = "WILL NOT DEFAULT"

    
    return {"prediction": status, "probability": rounded_prob}