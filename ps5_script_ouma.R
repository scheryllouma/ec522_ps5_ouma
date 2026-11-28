# EC 522 – Problem Set 5
# Scheryll Ouma

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)
# =====================================================
# Part 2 – Penalized Regression: Forecasting Unemployment
# =====================================================

# ---- 2.1a Load the data ----
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>   # next month's change in unemployment
  filter(!is.na(y_next))             # drop the last row (no "next month")

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all 121 series this month
y <- fm_u$y_next                                       # target: next month's change

# Split the sample (dates = month of the predictors)
train <- fm_u$date < as.Date("1979-12-01")                                       # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01")  # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# ---- 2.1b Means of the target ----
mean(y_train)
mean(y_val)