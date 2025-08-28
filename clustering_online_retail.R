# clustering_online_retail.R

# Install if necessary
# install.packages(c("ggplot2", "plotly", "Rtsne"))

library(ggplot2)
library(plotly)
library(Rtsne)

# Load the dataset
data <- read.csv("OnlineRetail 1.csv", encoding = "ISO-8859-1")

# Clean and filter data
data <- na.omit(data)
data <- subset(data, Quantity > 0 & UnitPrice > 0)

# Use only numerical features for clustering
features <- data[, c("Quantity", "UnitPrice")]

# Optional: scale the data
features_scaled <- scale(features)

# Apply k-means clustering
set.seed(123)
kmeans_result <- kmeans(features_scaled, centers = 4)

# Apply t-SNE
tsne_out <- Rtsne(features_scaled, dims = 2, perplexity = 30, verbose = TRUE)
tsne_df <- data.frame(X = tsne_out$Y[,1], Y = tsne_out$Y[,2],
                      Cluster = as.factor(kmeans_result$cluster))

# Plot with Plotly
plot_ly(tsne_df, x = ~X, y = ~Y, color = ~Cluster, type = 'scatter',
        mode = 'markers') %>%
  layout(title = "K-Means Clustering with t-SNE on OnlineRetail Data")
