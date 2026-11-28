import pandas as pd                        #for data loading and analysis
import matplotlib.pyplot as plt            #for visualization

from sklearn.neighbors import KNeighborsClassifier     #name of algorithm
from sklearn.model_selection import train_test_split   # 4 tukade karayla
from sklearn.metrics import accuracy_score,confusion_matrix  #true negative , false negative, true positive , true negative
from sklearn.preprocessing import StandardScaler  

def MarvellousClassifier(DataPath):
    border = "-"*40

    print(border)
    print("Step 1 : Load the dataset from CSV file")
    print(border)

    df = pd.read_csv(DataPath)

    print(border)
    print("Some entries from dataset :")
    print(df.head())
    print(border)

def main():
    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()