import pandas as pd

Border = "-"*30
#####################################################
#Step 1 : Load the dataset
#####################################################

print(Border)
print("Step 1 : Load the dataset")
print(Border)

DataPath = "iris.csv"       #relative path

df = pd.read_csv(DataPath)         #df = data frame

print("Dataset loaded successfully")
print("Initial Entries from Dataset are :")

print(df.head())       #default 5 entries yenar




# pandas ---> 1. series     1D array  
#             2. dataframe  2D array
#             3.panel       3D array  removed from pandas