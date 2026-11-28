import pandas as pd 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.ensemble import VotingClassifier

#-------------------------------------------
# Step 1 : Load the dataset
#-------------------------------------------

df = pd.read_csv("breast_cancer.csv")

print("shape of dataset :", df.shape ) #no of rows aani columns
print(df.head())

#------------------------------------------
#Step 2 : Seperate features and labels
#------------------------------------------

X = df.drop("target", axis = 1) #target drop honar
Y = df["target"]

print("X Shape :",X.shape)
print("Y Shape :",Y.shape)

#-------------------------------------------
#Step 3 : Split dataset from traning and testing
#-------------------------------------------

X_train, X_test , Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42 
)

#-------------------------------------------
#Step 4 : Scale the features
#--------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

#---------------------------------------------
#Step 5.1  : Create the individual models
#--------------------------------------------

model_logistic = LogisticRegression(max_iter = 1000)

model_decision = DecisionTreeClassifier(random_state = 42)

model_KNN = KNeighborsClassifier(n_neighbors = 5)

#---------------------------------------------
#Step 5.2  : Create Voting model
#--------------------------------------------

model = VotingClassifier(
    estimators = [
        ('logistic',model_logistic),
        ('decision_tree',model_decision),
        ('KNN',model_KNN)
    ],
    voting = 'hard'
)

#---------------------------------------------
#Step 6 : Train the model
#---------------------------------------------

model = model.fit(X_train,Y_train)

#----------------------------------------------
#Step 7: Test the model
#-----------------------------------------------

Y_pred = model.predict(X_test)

#-----------------------------------------------
# Step 8: Evaluate the model
#---------------------------------------------

print("Accuracy is :", accuracy_score(Y_test,Y_pred))

print("Confusion matrix :")
print(confusion_matrix(Y_test,Y_pred))


