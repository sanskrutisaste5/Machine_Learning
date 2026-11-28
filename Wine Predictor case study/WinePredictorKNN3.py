import pandas as pd                        #for data loading and analysis
import matplotlib.pyplot as plt            #for visualization

from sklearn.neighbors import KNeighborsClassifier     #name of algorithm
from sklearn.model_selection import train_test_split   # 4 tukade karayla
from sklearn.metrics import accuracy_score,confusion_matrix  #true negative , false negative, true positive , true negative
from sklearn.preprocessing import StandardScaler  

def MarvellousClassifier(DataPath):
    border = "-"*40

    #Step 1 : Load the dataset from CSV file
    print(border)
    print("Step 1 : Load the dataset from CSV file")
    print(border)

    df = pd.read_csv(DataPath)

    print(border)
    print("Some entries from dataset :")
    print(df.head())
    print(border)

    #Step 2 : Clean the dataset
    print(border)
    print("Step 2: Clean the dataset")
    print(border)

    df.dropna(inplace = True)   #pn hyat te true mahanun replace krta

    print("Shape of dataset :",df.shape)

    print("Total records : ",df.shape[0])
    print("Total columns : ",df.shape[1])

    print(border)

    # Step 3 : Separate independent and dependent variables
    X = df.drop(columns=['Class'])
    Y = df['Class']

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    print(border)
    print("Input columns : ",X.columns.tolist())  #independent variable
    print("Output column : Class")
    print(border)

def main():
    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()