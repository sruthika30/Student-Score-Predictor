import pandas as pd
from sklearn.linear_model import LinearRegression

data={
    "hours":[1,2,3,4,5,6,7],
    "score":[25,50,75,100,125,150,175]
}
df=pd.DataFrame(data)
X=df[["hours"]]
y=df["score"]

model=LinearRegression()
model.fit(X,y)

# prediction=model.predict([[8]])
prediction = model.predict(pd.DataFrame([[12]], columns=["hours"]))
print("predicted score:",prediction)