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

# ---- 2.2 Choose lambda on the validation sample ----
grid <- 10^seq(2, -3, length.out = 60)   # 60 lambdas from 100 down to 0.001

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# ---- 2.3 Which variables does the lasso select? ----
first <- fm_u$date < as.Date("1989-12-01")      # training + validation: 1960-1989
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>    # drop intercept and zeroed-out series
  arrange(desc(abs(beta)))                           # biggest effects first
kept
nrow(kept)