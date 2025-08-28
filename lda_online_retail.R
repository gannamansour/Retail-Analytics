# lda_online_retail.R

# Install if necessary
# install.packages(c("tm", "topicmodels", "tidytext", "ggplot2", "tidyverse"))

library(tm)
library(topicmodels)
library(tidytext)
library(ggplot2)
library(tidyverse)

# Load the dataset
data <- read.csv("OnlineRetail 1.csv", encoding = "ISO-8859-1")
data <- na.omit(data)
descriptions <- unique(data$Description)

# Create a corpus from product descriptions
corpus <- VCorpus(VectorSource(descriptions))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removeWords, stopwords("en"))
corpus <- tm_map(corpus, stripWhitespace)

# Document-Term Matrix
dtm <- DocumentTermMatrix(corpus)
dtm <- removeSparseTerms(dtm, 0.99)

# LDA model
lda_model <- LDA(dtm, k = 4, control = list(seed = 1234))

# Extract top terms
topics <- tidy(lda_model, matrix = "beta")
top_terms <- topics %>%
  group_by(topic) %>%
  top_n(10, beta) %>%
  ungroup() %>%
  arrange(topic, -beta)

# Plot
top_terms %>%
  mutate(term = reorder_within(term, beta, topic)) %>%
  ggplot(aes(x = term, y = beta, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ topic, scales = "free") +
  coord_flip() +
  scale_x_reordered() +
  labs(title = "Top Terms per Topic", x = NULL, y = "Beta")
