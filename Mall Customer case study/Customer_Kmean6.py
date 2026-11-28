import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def main():
    #Step 1: Load the data
    df = pd.read_csv("Mall_Customers.csv")

    print("Dataset loaded with values")
    print(df.head())

    print("Missing Values :")
    print(df.isnull().sum())

    #Step 2: Feature selection
    X = df[["AnnualIncome","SpendingScore"]]

    print("Selected Features :")
    print(X.head())

    #Step 3: Scale the Data
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("Scaled Data :")
    print(X_scaled[:5])

    #Step 4 : Elbow Method
    WCSS = []

    for k in range(1,11):
        model = KMeans(
            n_clusters = k,
            random_state= 42,
            n_init=10
        )

        model.fit(X_scaled)

        WCSS.append(model.inertia_)

    print("Values of WCSS :")
    for i in range(len(WCSS)):
        print(f"{i+1} : {WCSS[i]}")

    #Step 5 : Visualisation

    plt.plot(range(1,11),WCSS, marker = "o")
    plt.xlabel("Number of clusters : k")
    plt.ylabel("WCSS")
    plt.title("Marvellous Elbow Method")
    plt.grid(True)
    plt.show()

    #Step 6 : Final model
    model = KMeans(
            n_clusters = k,
            random_state= 42,
            n_init=10
        )

    clusters = model.fit_predict(X_scaled)

    df["Cluster"] = clusters

    print("Dataset with cluster :")
    print(df.head(20))

if __name__ == "__main__":
    main()