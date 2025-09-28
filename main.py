import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Load Data & Data Collection & Analysis
cust_data = pd.read_csv("Mall_Customers.csv")
print(cust_data.head())
print(cust_data.tail())
print(cust_data.describe())

# information about the dataset
print(cust_data.info())

#checking for missing values
print(cust_data.isnull().sum())

# finding the number of rows and columns
print(cust_data.shape)
print(cust_data["Gender"].value_counts())

# choosing the Annual income column and Spending score column

X = cust_data.iloc[:, [3, 4]].values
print(X)
print(X.shape)

# Choosing the number of clusters

# find wcss value for different number of clusters

wcss = []
for i in range(1,11) :
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# plot an elbow graph

sns.set_theme()
plt.plot(range(1,11), wcss)
plt.title("The Elbow Point Graph")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Training the k-Means Clustering Model

kmeans = KMeans(n_clusters=5, init="k-means++", random_state=0)

# return a label for each data point based on their cluster
Y = kmeans.fit_predict(X)
print(Y)

# plotting all the clusters and their Centroids
plt.figure(figsize=(8,8))
plt.scatter(X[Y==0,0], X[Y==0,1], s=50, c="green", label="Cluster 1")
plt.scatter(X[Y==1,0], X[Y==1,1], s=50, c="red", label="Cluster 2")
plt.scatter(X[Y==2,0], X[Y==2,1], s=50, c="yellow", label="Cluster 3")
plt.scatter(X[Y==3,0], X[Y==3,1], s=50, c="violet", label="Cluster 4")
plt.scatter(X[Y==4,0], X[Y==4,1], s=50, c="blue", label="Cluster 5")

# plot the cetroids
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], s=100, c="cyan", label="Centroids")

plt.title("Customer Groups")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()