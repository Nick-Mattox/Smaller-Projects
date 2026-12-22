# =============================================================================
# Multilevel Analysis of Smoking Attitudes
#
# Purpose:
#   Estimate mixed-effects models examining the association between
#   student risk-taking, teacher support, and smoking attitudes.
#
# Author: Nick Mattox
# =============================================================================

library(readr)
library(dplyr)
library(nlme)
library(reghelper)
library(r2mlm)

# Load data
hs_data <- read_csv("smokingAttitudes.csv")

# Functions ---------------------------------------------------------------
# Calculates ICC from an nlme::lme model
calculate_icc <- function(model) {
  
  vc <- VarCorr(model)
  
  tau00 <- as.numeric(vc[1, "Variance"])
  sigma2 <- as.numeric(vc[2, "Variance"])
  
  tau00 / (tau00 + sigma2)
  
}

# Creates cluster-level means (between effects) and cluster-mean centered 
# variables (within effects) for a specified Level-1 predictor.
cluster_center <- function(data, variable, cluster) {
  
  data %>%
    group_by(.data[[cluster]]) %>%
    mutate(
      "{variable}_between" := mean(.data[[variable]], na.rm = TRUE),
      "{variable}_within" := .data[[variable]] - .data[[paste0(variable, "_between")]]
    ) %>%
    ungroup()
  
}

# Produces a descriptive statistics table including means, standard deviations, 
# and lower-triangular correlation matrix for a set of variables.
create_descriptives <- function(data, variables, digits = 2) {
  
  means <- sapply(data[variables], mean, na.rm = TRUE)
  sds   <- sapply(data[variables], sd, na.rm = TRUE)
  
  cors <- cor(data[variables], use = "pairwise.complete.obs")
  cors[upper.tri(cors, diag = TRUE)] <- NA
  
  descriptives <- data.frame(
    Mean = round(means, digits),
    SD   = round(sds, digits),
    round(cors, digits),
    check.names = FALSE
  )
  
  descriptives
  
}

# Data Prep------------------------------------------------------------------------------
# Create within- and between-school risk-taking variables.
hs_data <- cluster_center(
  hs_data,
  variable = "risk",
  cluster = "schoolID"
)

# Create between- and within-school smoking attitude variables
# for descriptive statistics.
hs_data <- cluster_center(
  hs_data,
  variable = "smokeatts",
  cluster = "schoolID"
)

# Fit Null Model w/ ICC----------------------------------------------------------
# Estimate an unconditional random-intercept model to quantify the proportion of 
# variance attributable to differences between schools.

Null_Model <- lme(smokeatts~ 1, data = hs_data, random = (~1|schoolID))

Null_Summary <- summary(Null_Model)

Null_ICC <- calculate_icc(Null_Model)

# Cluster Center, Fit Random Slope Model w/ ICC ---------------------------------------------------
# Estimate a mixed-effects model including student-level risk-taking and school-level 
# teacher support while allowing the effect of risk-taking to vary across schools.

hs_data <- cluster_center(
  hs_data,
  variable = "risk",
  cluster = "schoolID"
)

RiskSupport_Model <- lme(
  fixed = smokeatts ~ risk_within + support,
  random = ~ risk | schoolID,
  data = hs_data,
  method = "ML"
)

RiskSupport_Summary <- summary(RiskSupport_Model)

RiskSupport_ICC <- calculate_icc(RiskSupport_Model)

# R-Squared ---------------------------------------------------
# Compute multilevel R² statistics for each fitted model.
r2mlm(model = Null_Model)

r2mlm(model = RiskSupport_Model)

# Descriptives Table ---------------------------------------------------
# Generate within-school and between-school descriptive statistics and correlation matrices.

hs_data <- cluster_center(hs_data, "risk", "schoolID")
hs_data <- cluster_center(hs_data, "smokeatts", "schoolID")

between_table <- create_descriptives(
  hs_data,
  c("risk_between", "support", "smokeatts_between")
)

within_table <- create_descriptives(
  hs_data,
  c("risk_within", "support", "smokeatts_within")
)

descriptive_table <-
  bind_rows(
    Between = between_table,
    Within  = within_table,
    .id = "Level"
  )

# Export Results ---------------------------------------------------
# Export descriptive statistics
write.csv(
  descriptive_table,
  file = "descriptive_statistics.csv",
  row.names = TRUE
)

# Save fitted model objects for reproducibility
saveRDS(
  Null_Model,
  file = "null_model.rds"
)

saveRDS(
  RiskSupport_Model,
  file = "risk_support_model.rds"
)

# Save model summaries to a text file
sink("model_summaries.txt")

cat("==================================================\n")
cat("Null Model\n")
cat("==================================================\n\n")
print(summary(Null_Model))

cat("\n\n==================================================\n")
cat("Risk Support Model\n")
cat("==================================================\n\n")
print(summary(RiskSupport_Model))

sink()



