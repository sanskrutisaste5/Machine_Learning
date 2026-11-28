import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, r2_score

#------------------------------------------------------
# Step 1 : Load the data
#------------------------------------------------------

df = pd.read_csv("california_housing.csv")
print("Shape of Dataset :", df.shape)
print("Shape of records :", df.head())

#------------------------------------------------------
#Step 2: Seperate features and labels
#------------------------------------------------------

X = df.drop("target", axis = 1)
Y = df["target"]

print("Shape of X : ", X.shape)
print("Shape of Y : ", Y.shape)

#------------------------------------------------------
# Step 3 : Split dataset for training and testing
#------------------------------------------------------

X_Train, X_Test, Y_Train, Y_Test = train_test_split(X,Y,test_size=0.2, random_state=42)

#------------------------------------------------------
#Step 4.1 : Create the  base model
#------------------------------------------------------

base_model = DecisionTreeRegressor(random_state=42)

#------------------------------------------------------
#Step 4.2 : Create the  bagging model
#------------------------------------------------------

model = BaggingRegressor(
    estimator=base_model,
    n_estimators=10,
    random_state=42
    )
#-------------------------------------------------------
# Step 5 : Train the model 
#-------------------------------------------------------

model = model.fit(X_Train,Y_Train)

#-------------------------------------------------------
#Step 6: Test the model
#-------------------------------------------------------

Y_pred = model.predict(X_Test)

#-------------------------------------------------------
#Step 7: Evaluate the model
#-------------------------------------------------------

print("MSE :",mean_squared_error(Y_Test,Y_pred))
print("R2 :", r2_score(Y_Test,Y_pred))

