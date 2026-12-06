import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler as ss
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Input

df=pd.read_csv("plant.csv")
print(df)

x=df[["Temperature_C","Humidity_Percent","Soil_Moisture_Percent","Soil_pH","Leaf_Spot_Score","Plant_Age_Days"]]
y=df["Disease"]

x_train,x_test,y_train,y_test=tts(x,y,test_size=0.2,random_state=42)

scaler=ss()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

model=Sequential([
    Input(shape=(x_train.shape[1],)),
    Dense(32,activation="relu"),
    Dense(16,activation="relu"),
    Dense(1,activation="sigmoid")
])
model.compile(optimizer="adam",loss="binary_crossentropy",metrics=['accuracy'])

model.fit(x_train_scaled,y_train,epochs=2,batch_size=5,verbose=0)

pred=model.predict(x_test_scaled,verbose=0)[0][0]
print("Predictiom is :",pred)


print("\n Eveluating the model")
test_loss,test_accu=model.evaluate(x_test_scaled,y_test,verbose=0)
print(f"Accuracy :{test_accu*100:.2f}%")

cll=1 if pred>=0.5 else 0

print(f"Status :{"Disease" if cll==1 else "Not Disease"}")