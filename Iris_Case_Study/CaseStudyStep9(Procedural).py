import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

Border = "-"*30
#####################################################
#Step 1 : Load the dataset
#####################################################

def LoadData():
    print(Border)
    print("Step 1 : Load the dataset")
    print(Border)

    DataPath = "iris.csv"       #relative path

    df = pd.read_csv(DataPath)         #df = data frame

    print("Dataset loaded successfully")
    print("Initial Entries from Dataset are :")

    print(df.head())       #default 5 entries yenar

    return df

#####################################################
#Step 2 : Data Analysis (EDA)
#####################################################

def Analysis(df):
    print(Border)
    print("Step 2: Data Analysis (EDA)")
    print(Border)

    print("Shape of dataset:", df.shape)   

    print("Column names: ",list(df.columns))

    print("Missing Values per column :")
    print(df.isnull().sum())

    print("Class Distribution (species count)")
    print(df["species"].value_counts())

    print("Statistical report of dataset:")
    print(df.describe())

#####################################################
#Step 3 : Decide Independent and Dependent variables
#####################################################

def Variables(df):
    print(Border)
    print("Step 3: Decide Independent and Dependent variables")
    print(Border)

# X : Independent variable (Features)
# Y : Dependent Variables (Lables)

    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)"]

    X = df[feature_cols]
    Y = df["species"]

    print("X Shape :",X.shape)
    print("Y Shape :",Y.shape)

    return X, Y


#####################################################
#Step 4 : Visualisation of Dataset
#####################################################

def Visualisation(df):
    print(Border)
    print("Step 4: Visualisation of Dataset")
    print(Border)

#scatter plot
    plt.figure(figsize=(7,5))

    for sp in df["species"].unique():
        temp = df[df["species"]==sp]
        plt.scatter(temp["petal length (cm)"], temp["petal width (cm)"],label = sp)

    plt.title("Marvellous Iris Case Study")

    plt.xlabel("petal length (cm)")
    plt.ylabel("petal width (cm)")

    plt.legend()
    plt.grid()
    plt.show()

#####################################################
#Step 5 : Split the Dataset for training and testing
#####################################################

def SplitData(X,Y):
    print(Border)
    print("Step 5: Split the Dataset for training and testing")
    print(Border)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)

    print("Dataset splitting activity done")

    print("X :",X.shape)         #(150,4)
    print("Y :",Y.shape)         #(150,)

    print("X_train:",X_train.shape)  #(75,4)
    print("X_test :",X_test.shape)   #(75,4)

    print("Y_train :",Y_train.shape)   #(75,)
    print("Y_test :",Y_test.shape)     #(75,)

    return X_train, X_test, Y_train, Y_test

#####################################################
#Step 6 : Build the model
#####################################################

def BuildModel():
    print(Border)
    print("Step 6: Build the model")
    print(Border)

    model = DecisionTreeClassifier(max_depth=5)

    print("Model gets created successfully")

    return model

#####################################################
#Step 7 : Train the model
#####################################################

def Train(model, X_train, Y_train):
    print(Border)
    print("Step 7: Train the model")
    print(Border)

    model.fit(X_train, Y_train)

    print("Model trained successfully")

#####################################################
#Step 8 : Test the model
#####################################################

def Test(model, X_test, Y_test):
    print(Border)
    print("Step 8: Test the model")
    print(Border)

    Y_pred = model.predict(X_test)

    print("Model Testing done ")
    print("Expected ans :")
    print(Y_test)

    print("Predicted ans :")
    print(Y_pred)

    return Y_pred

#####################################################
#Step 9 : Evaluate the model performance
#####################################################

def Evaluate(Y_test, Y_pred):
    print(Border)
    print("Step 9: Evaluate the model performance")
    print(Border)

    accuracy = accuracy_score(Y_test , Y_pred)
    print("Accuracy of model is :", accuracy*100)

    print("Confusion Matrix")
    cm = confusion_matrix(Y_test, Y_pred)
    print(cm)

    print("Classification Report")
    print(classification_report(Y_test, Y_pred))

def main():

    df = LoadData()

    Analysis(df)

    X, Y = Variables(df)

    Visualisation(df)

    X_train, X_test, Y_train, Y_test = SplitData(X, Y)

    model = BuildModel()

    Train(model, X_train, Y_train)

    Y_pred = Test(model, X_test, Y_test)

    Evaluate(Y_test, Y_pred)

#####################################################

if __name__ == "__main__":
    main()