import pandas as pd
import numpy as np
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

#Step 1 : Load Data

#------------------------------------------------------------------
# Function Name  : LoadData
# Description    : Load the data from CSV
# Input          :    Name of CSV File
# Output         : Data Frame
#Author          : Sanskruti Saste 
# Data           : 16/08/2026
#--------------------------------------------------------------------

def LoadData(filename):
    df = pd.read_csv(filename)

    print("Dataset Loaded successfully..")
    print(df.head())

    return df

#------------------------------------------------------------------
# Function Name  : main
# Description    : entry point function
# Input          :  none
# Output         : none
#Author          : Sanskruti Saste 
# Data           : 16/08/2026
#--------------------------------------------------------------------

def main():
    LoadData("MarvellousTitanicDataset.csv")

if __name__ == "__main__":
    main()