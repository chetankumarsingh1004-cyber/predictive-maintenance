import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


#1)load the dataset
data = pd.read_excel("DATASET.xlsx")
#print(data)

# lets do some feature engineering
data = data.drop("Product ID", axis= 1)



#2) divide the data into labels and feature
X = data.drop("Machine failure", axis= 1)
y = data["Machine failure"]

#3) use train test split 

X_train, y_train,X_test, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)
#4)separate numerical and cat columns
num_attribs = ['Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]','Machine failure','TWF(TOOL WEAR FAILURE)','HDF(HEAT DESSIPATION FAILURE)','PWF(POWER FAILURE)','OSF(OVERSTRAIN FAILURE)','RNF(RANDOM FAILURE)']
cat_attribs =['Type']

#5)lets make a pipeline
def create_preprocessor():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline= Pipeline([
        ("encoding", OneHotEncoder(handle_unknown= 'ignore')),
        ("imputer", SimpleImputer(strategy = "median"))
    ])
    #getting the full pipeline
    preprocessor = ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat",cat_pipeline,cat_attribs)
    ])

    return preprocessor

#transform the data
preprocessor = create_preprocessor()
x_train_prepared = preprocessor.fit_transform(X_train)
print(x_train_prepared)
 

# from sklearn.tree import DecisionTreeRegressor

# model = Pipeline([
#     ("Pipeline",create_preprocessor()),
#     ("classifier", DecisionTreeRegressor())
# ])

# model.fit(X_train, y_train)
# prediction = model.predict(X_train)
# print("prediction")    

