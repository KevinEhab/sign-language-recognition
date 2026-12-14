import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv("data/dataset.csv")

#droping
df=df.dropna()
#separating features and labels
x=df.drop("label",axis=1)
y=df["label"]

#normalizing the data
x_normalized=x.copy()
#wrist landmarks
wrist_x=x_normalized.iloc[:,0]
wrist_y=x_normalized.iloc[:,1]

for i in range(0,42,2):
    x_normalized.iloc[:,i]=(x_normalized.iloc[:,i]-wrist_x)
    x_normalized.iloc[:,i+1]=x_normalized.iloc[:,i+1]-wrist_y

#training
x_train, x_test, y_train, y_test = train_test_split(x_normalized, y, test_size=0.2, random_state=42, stratify=y)


joblib.dump((x_train, x_test, y_train, y_test), "train_test_data.pkl")