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

# ---- 2.4 The horse race (slow: ~1-2 minutes) ----
origins <- which(fm_u$date >= as.Date("1989-12-01"))   # forecast origins: Dec 1989 ... Nov 2019
own <- X[, "UNRATE"]       # this month's change in unemployment, for the AR(1)
e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))

for (j in seq_along(origins)) {
  T  <- origins[j]
  tr <- 1:(T - 1)          # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j]  <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE  = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE   = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# 2.4a number of forecasts and % RMSE reduction vs AR(1)
length(origins)
unrate_results |>
  mutate(pct_reduction_vs_AR = 100 * (1 - RMSE / RMSE[Model == "AR(1)"]))

# 2.4b Diebold-Mariano test
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# 2.4c number of series kept over time
nk <- tibble(date = fm_u$date[origins], n_kept = n_kept)
ggplot(nk, aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of series kept by the lasso in each training sample",
       x = "Forecast origin", y = "Number of series kept") +
  theme_minimal()
summary(n_kept)

# save the slow results for the write-up
saveRDS(list(unrate_results = unrate_results, e_ar = e_ar, e_ridge = e_ridge,
             e_lasso = e_lasso, nk = nk),
        "results/unrate_race.rds")

# ---- 2.5 Sparse vs dense: housing starts (slow: ~2-3 minutes) ----
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>        # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

race_unrate <- penalized_race("UNRATE")   # should match 2.4
race_houst  <- penalized_race("HOUST")
race_unrate
race_houst
saveRDS(bind_rows(race_unrate, race_houst), "results/penalized_race.rds")

# =====================================================
# Part 3 – Trees, Forests, and Boosting: Peak Electricity Demand
# =====================================================

# ---- 3.1a Build the daily dataset ----
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,       # peak half-hourly demand (GW)
            Temp = max(Temperature),        # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),    # day of the week
         Lag1 = lag(Peak, 1),               # yesterday's peak
         Lag7 = lag(Peak, 7),               # peak one week ago
         TempLag1 = lag(Temp, 1)) |>        # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

elec

# ---- 3.1b Scatter plot ----
ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily Peak Electricity Demand vs. Maximum Temperature, Victoria 2012-2014",
       x = "Daily maximum temperature (degrees C)",
       y = "Peak half-hourly demand (GW)") +
  theme_minimal()

# ---- 3.2 Tune boosting on a validation sample ----
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)   # train on 2012
va <- filter(elec, year(Date) == 2013)   # validate on 2013

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
best

# average validation RMSE by tree depth (helps answer "deeper vs shallow")
xgb_grid |> group_by(depth) |> summarise(mean_rmse = mean(val_rmse), best_rmse = min(val_rmse))

# ---- 3.3 The horse race ----
test_dates  <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]   # refit every 28 days

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end   <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)                     # everything before this block
  test  <- filter(elec, Date >= start, Date <= end)       # the next 28 days
  
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw       = test$Lag7,
    linear    = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest    = predict(m_rf, test)$predictions,
    boosting  = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE  = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

# ---- 3.3b Record-breaking days ----
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# extra: the highest forecast each tree model made all year
max(elec_fc$forest); max(elec_fc$boosting)

saveRDS(list(xgb_grid = xgb_grid, elec_fc = elec_fc), "results/elec_results.rds")

# ---- 3.4 Feature engineering: yesterday's temperature ----
features2 <- c(features, "TempLag1")   # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end   <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test  <- filter(elec, Date >= start, Date <= end)
  
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2  <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                     max_depth = best$depth, learning_rate = best$eta,
                     nthreads = 1, seed = 422)
  
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag  = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# % improvement from adding TempLag1
old <- elec_accuracy(elec_fc)  |> filter(Model %in% c("quadratic", "boosting"))
new <- elec_accuracy(elec_fc2) |> mutate(Model = str_remove(Model, "_templag"))
left_join(old, new, by = "Model", suffix = c("_before", "_after")) |>
  mutate(pct_improvement = 100 * (1 - RMSE_after / RMSE_before))

saveRDS(elec_fc2, "results/elec_fc2.rds")

# =====================================================
# Part 4 – Forecasting Recessions at Short and Long Horizons
# =====================================================

# ---- 4.1 The data (fredr_set_key() was run in the Console) ----
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")
rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)
rec_raw

# ---- 4.2 The horse race at horizon h ----
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term   = GS10 - TB3MS,                 # term spread
           dunemp = UNRATE - lag(UNRATE, 3),      # 3-month change in unemployment
           rec_h  = lead(USREC, h)) |>            # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                         # outcomes known by month o
    m_term  <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both  <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf    <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                      probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term  = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both  = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)      # ~1 minute
set.seed(422)
rec_fc_12 <- rec_race(12)    # ~1 minute
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# ---- 4.3 Brier scores and AUC ----
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)  |> arrange(Brier)
score(rec_fc_12) |> arrange(Brier)

# ---- 4.4a Plot h = 3 forecasts from the unemployment logit ----
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# ---- 4.4b ROC curve and calibration ----
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# ---- 4.4c A 25% decision rule ----
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))