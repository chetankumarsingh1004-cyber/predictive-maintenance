import os
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"


def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline= Pipeline([
        ("imputer", SimpleImputer(strategy = "most_frequent")),
        ("encoding", OneHotEncoder(handle_unknown= 'ignore'))
    ])
    #getting the full pipeline
    full_pipeline = ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat",cat_pipeline,cat_attribs)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    #training phase
    #1)load the dataset
    data = pd.read_excel("DATASET.xlsx")
    #print(data)

    # lets do some feature engineering
    data = data.drop("Product ID", axis= 1)



    #2) divide the data into labels and feature
    X = data.drop("Machine failure", axis= 1)
    y = data["Machine failure"]

    #4)separate numerical and cat columns
    num_attribs = ['Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]','TWF(TOOL WEAR FAILURE)','HDF(HEAT DESSIPATION FAILURE)','PWF(POWER FAILURE)','OSF(OVERSTRAIN FAILURE)','RNF(RANDOM FAILURE)']
    cat_attribs =['Type']

    #3) use train test split 

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,
        test_size=0.2,
        random_state=42
    )
    pipeline = build_pipeline(num_attribs, cat_attribs)
    X_train_prepared = pipeline.fit_transform(X_train)

    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train_prepared, y_train)


    #save the model
    model = joblib.dump(model,MODEL_FILE)
    Pipeline= joblib.dump(Pipeline,PIPELINE_FILE)
    print("model is saved")

else:
    #inference phase
    model= joblib.load(MODEL_FILE)
    Pipeline= joblib.load(PIPELINE_FILE)


    input_data =pd.read_csv("input.csv")
    transformed_input = Pipeline.transform(input_data)
    prediction = model.predict(transformed_input)
    input_data["Machine failure"] = prediction


    input_data.to_csv("output.csv", index= False)
    print("Inference complete. result saved to output.csv")