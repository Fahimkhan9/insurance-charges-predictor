import gradio as gr
import pandas as pd
import pickle
import numpy as np


with open("insurance_xg.pkl", "rb") as f:
    model = pickle.load(f)


def predict_charges(age, sex, bmi, children, smoker, region):
    bmi_category = pd.cut(
        [bmi],
        bins=[0, 18.5, 24.9, 29.9, float('inf')],
        labels=['Underweight', 'Normal', 'Overweight', 'Obese']
    )[0]
    
    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region, bmi_category
    ]],
    columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region', 'bmi_category'])
    

    prediction = model.predict(input_df)[0]
    
    return f"Predicted Insurance Charges: {prediction:.2f}"


inputs = [
    gr.Number(label="Age", value=30),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 5, step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
]


app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs="text",
    title="Insurance Charges Predictor",
)

app.launch()
